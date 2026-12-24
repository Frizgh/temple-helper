"""Главный цикл: экран -> зрение -> советчик -> оверлей."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

# Работаем в физических пикселях, как и захват экрана: любое масштабирование Qt сдвинуло бы подсказки.
os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"
for _name in ("QT_SCALE_FACTOR", "QT_SCREEN_SCALE_FACTORS", "QT_FONT_DPI"):
    os.environ.pop(_name, None)
# Считаем в один поток: лишние ядра нужны игре.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtCore import QObject, QThread, QTimer, Signal  # noqa: E402
from PySide6.QtGui import QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from . import __version__, capture, layout  # noqa: E402
from . import rooms as R  # noqa: E402
from .advisor import Advisor  # noqa: E402
from .overlay import PROBE, Mirror, Overlay, Scene, paint  # noqa: E402
from .tracker import Tracker  # noqa: E402
from .vision import PROBE_BOX, PROBE_MIN, Board, Vision, expected  # noqa: E402

cv2.setNumThreads(1)

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config.json"
VK_SHIFT, VK_F5, VK_F6, VK_F7, VK_F8, VK_F9, VK_F10 = 0x10, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79


def load_config() -> dict:
    try:
        return json.loads(CONFIG.read_text(encoding="utf8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        print(f"config.json не читается ({e}), беру настройки по умолчанию")
        return {}


class Pipeline:
    """Вся логика без окон и потоков. plan() говорит, какие куски экрана снять, feed() их разбирает.

    Пока храм закрыт, нужен один маленький кусочек у входа. Снимать и читать весь экран не приходится.
    """

    def __init__(self, config: dict | None = None):
        self.config = config if config is not None else {}
        self.vision = Vision()
        self.advisor = Advisor(self.config.get("layout_url") or layout.FINISHED_URL)
        self.tracker = Tracker()
        self.board: Board | None = None   # где поле сейчас; None — храм закрыт
        self.scene: Scene | None = None
        self._active = self._dealt = False
        self._misses = 0
        self._fit = False

    def home(self, size) -> Board:
        """Где искать поле: по размеру окна или там, где его нашли по F9."""
        saved = self.config.get("boards", {}).get(f"{size[0]}x{size[1]}")
        return Board(*saved) if saved else expected(*size)

    def plan(self, size) -> dict:
        w, h = size
        if self.board:
            return self.vision.regions(self.board, w, h)
        b, pad = self.home(size), .4
        x0, x1, y0, y1 = PROBE_BOX
        box = (max(int(b.ox + (x0 - pad) * b.u), 0), max(int(b.oy + (y0 - pad) * b.u), 0),
               min(int(b.ox + (x1 + pad) * b.u), w), min(int(b.oy + (y1 + pad) * b.u), h))
        return {"probe": box}

    def feed(self, images: dict, rects: dict, size) -> Scene | None:
        if self.board is None:
            home = self.home(size)
            if self.vision.probe(images["probe"], home, rects["probe"][:2]) >= PROBE_MIN:
                self.board = home  # следующий снимок будет уже полным
                self._misses, self._fit = 0, True
            return None
        img, corner = images["board"], rects["board"][:2]
        if self._fit:
            exact = self.vision.settle(img, self.board, corner)
            if exact is None:
                self.close()
                return None
            self.board, self._fit = exact, False
            return None  # области уточнились, прочитаем со следующего снимка
        if self.vision.probe(img, self.board, corner) < PROBE_MIN * .85:
            self._misses += 1
            if self._misses >= 3:
                self.close()
            return self.scene
        self._misses = 0
        self._fit = False
        return self._read(images, rects, size)

    def _read(self, images, rects, size):
        r = self.vision.read(images, rects, self.board, size[0])
        # Кнопка внизу красная и у запущенного храма, и сразу после постановки первой карты.
        # Если карты на руках (или были, пока экран открыт) — храм ещё не запущен, ставить можно.
        self._dealt = self._dealt or any(not c.medal for c in r.cards)
        active = r.active and not self._dealt
        if active != self._active:
            self._active = active
            self.tracker.reset()
        keys = [c.key for c in r.cards]
        advice = self.scene.advice if self.scene else None
        if self.tracker.update(r.cells, keys, r.clear):
            advice = self.advisor.advise(self.tracker.cells, self.tracker.cards, active)
        if advice and self.tracker.cells is not None:
            # координаты карт берём свежие, пока на экране та же рука, что и в совете
            cards = tuple(r.cards) if keys == self.tracker.cards or not self.scene else self.scene.cards
            scene = Scene(self.board, cards, advice, dict(self.tracker.cells), self.advisor.plan)
            if scene != self.scene:
                self.scene = scene
        return self.scene

    def close(self):
        self.board = self.scene = None
        self._active = self._dealt = False
        self.tracker.reset()
        self.vision.forget()

    def search(self, frame) -> bool:
        """Полный поиск по кадру: долго, поэтому только по просьбе человека (F9)."""
        self.close()
        size = frame.shape[1], frame.shape[0]
        found = self.vision.locate(frame)
        if found is None:
            return False
        self.config.setdefault("boards", {})[f"{size[0]}x{size[1]}"] = [
            round(float(v), 2) for v in (found.ox, found.oy, found.u)]
        return True


def cut(frame, rects) -> dict:
    return {n: frame[y0:y1, x0:x1] for n, (x0, y0, x1, y1) in rects.items()}


class Log:
    """Всё, что печатается в окно, дублируем в log.txt: его можно прислать для разбора."""

    def __init__(self, stream):
        self.stream = stream
        try:
            self.file = open(ROOT / "log.txt", "w", encoding="utf8", buffering=1)
        except OSError:
            self.file = None

    def write(self, text):
        for out in (self.stream, self.file):
            if out:
                out.write(text)

    def flush(self):
        for out in (self.stream, self.file):
            if out:
                out.flush()

    def detail(self, text):
        """Подробность только для журнала."""
        if self.file:
            self.file.write(text + "\n")


def detail(text):
    if isinstance(sys.stdout, Log):
        sys.stdout.detail(text)


def to_image(frame) -> QImage:
    return QImage(frame.data, frame.shape[1], frame.shape[0], frame.strides[0], QImage.Format_BGR888).copy()


def is_magenta(img) -> bool:
    b, g, r = np.median(img.reshape(-1, 3), 0)
    return bool(b > 180 and r > 180 and g < 90)


class Worker(QThread):
    scene = Signal(object, object)    # (Scene | None, прямоугольник окна игры)
    picture = Signal(object, object)  # (QImage, Scene) для отдельного окна
    probed = Signal(bool, bool)       # виден ли проверочный квадрат человеку и нашему захвату
    veil = Signal(int)                # номер запроса «спрячь подсказки на время снимка», 0 — «покажи»

    IDLE, OPEN = 1.0, .45  # пауза между снимками, с: храм закрыт / открыт

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.running = True
        self.rescan = self.save_shot = self.blink = self.mirror = self.push = False
        self.probe_request = threading.Event()
        self.veiled = threading.Condition()
        self.veil_id = self.veil_done = 0
        self.shown = False
        self._calm = None  # как выглядел экран вместе с подсказками, когда всё было прочитано
        self._fresh = 0    # сколько ещё чистых снимков надо сделать
        self._busy, self._ticks = 0.0, 0

    def run(self):
        try:
            grabber, pipe = capture.Grabber(), Pipeline(self.config)
        except Exception:
            traceback.print_exc()
            return
        print("Готово. Открой экран храма в игре.")
        last = advice = where = None
        while self.running:
            t = time.monotonic()
            try:
                rect = grabber.rect()
                size = rect[2], rect[3]
                if self.probe_request.is_set():
                    self.probe_request.clear()
                    spot = (rect[0] + PROBE[0] + 8, rect[1] + PROBE[1] + 8, 16, 16)
                    self.probed.emit(is_magenta(grabber.grab_layered(spot)), is_magenta(grabber.grab(spot)))
                if self.rescan or self.save_shot:
                    self._whole(grabber, pipe, rect)
                rects = pipe.plan(size)
                images = self._grab(grabber, rect, rects)
                if images is not None:
                    scene = pipe.feed(images, rects, size)
                    if (scene is not None) != self.shown:
                        self.shown = scene is not None
                        print("Храм виден, подсказки включены" if scene else "Экран храма закрыт")
                    if scene and scene.advice is not advice:
                        advice = scene.advice
                        detail(report(scene, pipe))
                    if scene is not last or rect != where:
                        self.scene.emit(scene, rect)
                    if scene and self.mirror and (self.push or scene is not last):
                        self.push = False
                        self.picture.emit(to_image(self._clean(grabber, rect, {"all": (0, 0, *size)})["all"]), scene)
                    last, where = scene, rect
            except Exception:
                traceback.print_exc()
                time.sleep(1)
            self._cost(time.monotonic() - t, pipe.board is not None)
            pause = .12 if pipe.board and not pipe.scene else self.OPEN if pipe.board else self.IDLE
            self._sleep(pause)

    def _sleep(self, pause):
        """Спим короткими кусками, чтобы сразу откликаться на клавиши и выход."""
        end = time.monotonic() + pause
        while self.running and time.monotonic() < end:
            if self.rescan or self.save_shot or self.probe_request.is_set():
                return
            time.sleep(.05)

    def _cost(self, spent, is_open):
        """Раз в минуту пишем в журнал, сколько времени съедает программа."""
        self._busy += spent
        self._ticks += 1
        if self._ticks >= (130 if is_open else 60):
            detail(f"нагрузка: {self._busy / self._ticks * 1000:.0f} мс на проверку, храм {'открыт' if is_open else 'закрыт'}")
            self._busy, self._ticks = 0.0, 0

    def _whole(self, grabber, pipe, rect):
        """Редкие дела, которым нужен весь экран: поиск поля (F9) и снимок (F7)."""
        frame = self._clean(grabber, rect, {"all": (0, 0, rect[2], rect[3])})["all"]
        if self.save_shot:
            self.save_shot = False
            self._save(frame, pipe.scene)
        if self.rescan:
            self.rescan = False
            self._fresh = 4
            if pipe.search(frame):
                print("Поле найдено")
                CONFIG.write_text(json.dumps(self.config, ensure_ascii=False, indent=2), encoding="utf8")
            else:
                print("Поля на экране нет: открой экран храма и нажми F9 ещё раз")

    @staticmethod
    def _shoot(grabber, rect, rects):
        return {n: grabber.grab((rect[0] + x0, rect[1] + y0, x1 - x0, y1 - y0))
                for n, (x0, y0, x1, y1) in rects.items()}

    def _grab(self, grabber, rect, rects):
        """Снимки областей. None — на экране ничего не изменилось, читать нечего."""
        if not (self.blink and self.shown):
            return self._shoot(grabber, rect, rects)
        # Наши подсказки попадают в снимок. Прячем их, только когда на экране что-то поменялось.
        look = {n: img[::8, ::8].astype(np.int16) for n, img in self._shoot(grabber, rect, rects).items()}
        if self._fresh <= 0:
            if self._calm is None:
                self._calm = look
                return None
            if look.keys() == self._calm.keys() and all(
                    a.shape == self._calm[n].shape and (np.abs(a - self._calm[n]).max(2) > 24).mean() < .0006
                    for n, a in look.items()):
                return None
            self._fresh = 4  # нужно несколько кадров подряд: трекер ждёт подтверждения
        self._fresh -= 1
        self._calm = None
        return self._clean(grabber, rect, rects)

    def _clean(self, grabber, rect, rects):
        """Снимок без наших подсказок."""
        if not (self.blink and self.shown):
            return self._shoot(grabber, rect, rects)
        self.veil_id += 1
        self.veil.emit(self.veil_id)
        try:
            with self.veiled:
                self.veiled.wait_for(lambda: self.veil_done == self.veil_id, .5)
            time.sleep(.06)  # Windows ещё должен перерисовать экран
            return self._shoot(grabber, rect, rects)
        finally:
            self.veil.emit(0)

    @staticmethod
    def _save(frame, scene):
        """Два файла: чистый снимок и он же с подсказками — видно, что программа думает."""
        folder = ROOT / "screenshots"
        folder.mkdir(exist_ok=True)
        path = folder / time.strftime("temple_%Y%m%d_%H%M%S.png")
        image = to_image(frame)
        image.save(str(path))
        if scene:
            p = QPainter(image)
            paint(p, scene)
            p.end()
            image.save(str(path.with_name(path.stem + "_hints.png")))
        print(f"Снимок сохранён: {path}" + ("" if scene else " (храм на нём не найден)"))


def report(scene, pipe) -> str:
    b, a = scene.board, scene.advice
    cards = [f"{c.key}({c.score:.2f})" for c in scene.cards]
    cells = " ".join(f"{x}{y}:{k}" for (x, y), k in sorted(pipe.tracker.cells.items()))
    moves = "; ".join(f"{m.card + 1}->{m.cell} {m.why}" for m in a.moves)
    return f"поле u={b.u:.1f} вход=({b.ox:.0f},{b.oy:.0f}) {b.score:.2f} | карты {cards} | {cells} | {a.title}: {moves}"


class Controller(QObject):
    def __init__(self, app: QApplication):
        super().__init__()
        self.app = app
        self.window = Overlay()
        self.mirror = Mirror()
        self.worker = Worker(load_config())
        self.worker.scene.connect(self.on_scene)
        self.worker.picture.connect(self.mirror.set_picture)
        self.worker.probed.connect(self.on_probed)
        self.worker.veil.connect(self.on_veil)
        self.rect = None
        self.pending: Scene | None = None  # последняя сцена от рабочего потока
        self.keys = {}
        self.tries = 0
        self.ready = not capture.WINDOWS  # до проверки ничего не рисуем, иначе прочитаем сами себя
        capture.be_gentle()
        self.worker.start(QThread.LowPriority)
        self.timer = QTimer(self, interval=60, timeout=self.poll_keys)
        self.timer.start()
        self.top = QTimer(self, interval=1500, timeout=self.raise_overlay)

    def raise_overlay(self):
        if self.window.isVisible():
            capture.keep_on_top(int(self.window.winId()))

    def refresh(self):
        """Окно поверх игры существует, только пока есть что показать: пустое тоже отнимало бы кадры."""
        want = self.window.probe or bool(self.ready and self.pending and self.window.enabled)
        self.window.set_scene(self.pending if self.ready else None)
        if want and not self.window.isVisible():
            self.window.setGeometry(*self.rect)
            self.window.show()
            self.raise_overlay()
            self.top.start()
        elif not want and self.window.isVisible():
            self.window.hide()
            self.top.stop()

    # Проверяем делом: рисуем квадрат и смотрим, есть ли он на экране и попадает ли в наши снимки.
    def probe(self):
        self.tries += 1
        self.window.probe = True
        self.refresh()
        self.window.repaint()
        self.raise_overlay()
        QTimer.singleShot(250, lambda: self.worker.probe_request.set())

    def on_probed(self, seen, captured):
        if self.ready:
            return
        full = capture.exclusive_fullscreen()
        detail(f"проверка {self.tries}: виден={seen} в снимке={captured} полный экран={full}; "
               f"{capture.describe(int(self.window.winId()))}")
        if not (seen or captured) and self.tries < 4:
            self.window.hide()
            QTimer.singleShot(200, self.probe)
            return
        self.window.probe = False
        self.worker.blink = captured
        self.ready = True
        self.refresh()
        self.window.repaint()
        if full:
            print("ВНИМАНИЕ: игра в режиме Fullscreen, поверх неё ничего не видно. "
                  "Включи в настройках игры Windowed Fullscreen, а пока открываю подсказки отдельным окном")
            self.show_mirror(True)
        elif seen or captured:
            print("Проверка: оверлей виден на экране")
        else:
            print("Оверлей поверх игры не показывается. Открываю подсказки в отдельном окне: поставь его рядом с игрой")
            self.show_mirror(True)

    def show_mirror(self, on):
        self.mirror.setVisible(on)
        if on:
            capture.hide_from_capture(int(self.mirror.winId()))  # чтобы не мешало, если лежит поверх игры
        self.worker.mirror = self.worker.push = on

    def on_scene(self, scene, rect):
        if rect != self.rect:
            self.rect = rect
            detail(f"окно игры: {rect}")
            if self.window.isVisible():
                self.window.setGeometry(*rect)
        self.pending = scene
        if scene and not self.ready and self.tries == 0:
            self.probe()  # проверяем окно, когда храм открыли впервые
        self.refresh()

    def on_veil(self, request):
        self.window.veiled = bool(request)
        self.window.repaint()  # сразу, а не когда дойдёт очередь
        if request:
            with self.worker.veiled:
                self.worker.veil_done = request
                self.worker.veiled.notify_all()

    def pressed(self, vk) -> bool:
        """Нажатие, а не удержание."""
        down = capture.key_down(vk)
        fresh = down and not self.keys.get(vk)
        self.keys[vk] = down
        return fresh

    def poll_keys(self):
        if self.pressed(VK_F5):
            on = not self.window.full_plan
            self.window.full_plan = self.mirror.full_plan = on
            self.window.update()
            self.mirror.update()
            print("Показываю готовый храм (F5 — вернуть подсказки)" if on else "Показываю подсказки этого шага")
        if self.pressed(VK_F6):
            self.show_mirror(not self.mirror.isVisible())
        if self.pressed(VK_F7):
            self.worker.save_shot = True
        if self.pressed(VK_F8):
            self.window.enabled = not self.window.enabled
            self.refresh()
            print("Подсказки поверх игры:", "включены" if self.window.enabled else "скрыты (F8 — вернуть)")
        if self.pressed(VK_F9):
            self.worker.rescan = True
            print("Ищу поле на экране, это займёт несколько секунд")
        if self.pressed(VK_F10) and capture.key_down(VK_SHIFT):
            self.app.quit()

    def stop(self):
        self.worker.running = False
        if not self.worker.wait(15000):
            os._exit(0)  # поток занят поиском: рушить Qt под ним нельзя


def run_overlay() -> int:
    import signal
    sys.stdout = sys.stderr = Log(sys.stdout)
    app = QApplication([])
    app.setQuitOnLastWindowClosed(False)
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    print(f"Подсказчик по храму Ваал {__version__}")
    print("F5 — показать готовый храм, F6 — подсказки отдельным окном, F7 — сохранить снимок, F8 — скрыть/показать, "
          "F9 — найти поле заново, Shift+F10 — выход")
    for s in app.screens():
        g = s.geometry()
        detail(f"экран {s.name()}: {g.x()},{g.y()} {g.width()}x{g.height()} dpr={s.devicePixelRatio()}")
    ctl = Controller(app)
    app.aboutToQuit.connect(ctl.stop)
    return app.exec()


def annotate(src: str, dst: str) -> int:
    """Разбирает готовый скриншот и сохраняет картинку с подсказками."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication

    _app = QGuiApplication.instance() or QGuiApplication([])  # нужен для шрифтов
    img = cv2.imdecode(np.fromfile(src, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        print("Не удалось открыть картинку")
        return 1
    pipe, size, scene = Pipeline(), (img.shape[1], img.shape[0]), None
    for attempt in range(2):
        for _ in range(5):
            rects = pipe.plan(size)
            scene = pipe.feed(cut(img, rects), rects, size)
        if scene or attempt or not pipe.search(img):  # обрезанный скриншот: ищем поле перебором
            break
    if scene is None:
        print("Поле храма на картинке не найдено")
        return 1
    q = QImage(img.data, img.shape[1], img.shape[0], img.strides[0], QImage.Format_BGR888).copy()
    p = QPainter(q)
    paint(p, scene)
    p.end()
    q.save(dst)
    a = scene.advice
    print(a.title)
    for n, m in enumerate(a.moves, 1):
        print(f"{n}. карта {m.card + 1} {R.NAMES[R.base(m.kind)][1]} -> {m.cell}: {m.why}")
    for m in a.skipped:
        print(f"x  карта {m.card + 1} {R.NAMES[R.base(m.kind)][1]}: {m.why}")
    return 0
