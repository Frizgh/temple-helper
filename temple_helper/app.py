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

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtCore import QObject, QThread, QTimer, Signal  # noqa: E402
from PySide6.QtGui import QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from . import __version__, capture, layout  # noqa: E402
from .advisor import Advisor  # noqa: E402
from .overlay import PROBE, Mirror, Overlay, Scene, paint  # noqa: E402
from .tracker import Tracker  # noqa: E402
from .vision import Reading, Vision  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config.json"
VK_SHIFT, VK_F6, VK_F7, VK_F8, VK_F9, VK_F10 = 0x10, 0x75, 0x76, 0x77, 0x78, 0x79


def load_config() -> dict:
    try:
        return json.loads(CONFIG.read_text(encoding="utf8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        print(f"config.json не читается ({e}), беру настройки по умолчанию")
        return {}


class Pipeline:
    """Вся логика без окон и потоков: кадр на входе, сцена на выходе. Её же гоняют тесты."""

    def __init__(self, config: dict | None = None):
        self.config = config if config is not None else {}
        self.vision = Vision()
        self.advisor = Advisor(self.config.get("layout_url") or layout.FINISHED_URL)
        self.tracker = Tracker()
        self.board = None       # где поле сейчас
        self.last = None        # где было в прошлый раз: там и проверяем в первую очередь
        self.scene: Scene | None = None
        self._misses = 0
        self._next_hint = self._next_full = 0.0
        self._thumb = self._reading = None
        self._reread = 0.0

    def rescan(self):
        self.board = self.last = self.scene = self._thumb = self._reading = None
        self._next_hint = self._next_full = 0.0
        self.tracker.reset()

    def step(self, frame: np.ndarray, now: float) -> Scene | None:
        if not self._find(frame, now):
            return self.scene
        reading = self._read(frame, now)
        kinds = [c.kind for c in reading.cards]
        advice = self.scene.advice if self.scene else None
        if self.tracker.update(reading.cells, kinds):
            advice = self.advisor.advise(self.tracker.cells, self.tracker.cards)
        if advice:
            # координаты карт берём свежие, пока на экране та же рука, что и в совете
            cards = tuple(reading.cards) if kinds == self.tracker.cards or not self.scene else self.scene.cards
            self.scene = Scene(self.board, cards, advice)
        return self.scene

    def _find(self, frame, now) -> bool:
        known = self.board or self.last
        found = self.vision.track(frame, known) if known else None
        if found is None and self.board is None:
            size = f"{frame.shape[1]}x{frame.shape[0]}"
            hint = self.config.get("scale", {}).get(size)
            if now >= self._next_full:      # полный перебор масштабов — дорого, поэтому редко
                self._next_full, self._next_hint = now + (300 if hint else 20), now + 3
                found = self.vision.locate(frame)
            elif hint and now >= self._next_hint:
                self._next_hint = now + 3
                found = self.vision.locate(frame, hint)
            if found:
                self.config.setdefault("scale", {})[size] = round(found.u, 2)
        if found is None:
            self._misses += 1
            if self._misses >= 3 and self.board:  # экран храма закрыли
                self.board = self.scene = self._thumb = self._reading = None
                self.tracker.reset()
            return False
        self._misses = 0
        same = known and abs(found.ox - known.ox) < 1.5 and abs(found.oy - known.oy) < 1.5 and found.u == known.u
        self.board = self.last = known if same else found
        if not same:
            self._thumb = None
        return True

    def _read(self, frame, now) -> Reading:
        """Если картинка не изменилась, повторно не распознаём (но раз в 3 с проверяем всё равно)."""
        b = self.board
        bottom = max([b.oy + 5 * b.u] + [c.y + 3.5 * b.u for c in (self._reading.cards if self._reading else [])])
        x1, y1 = int(b.ox + 13.5 * b.u), int(bottom)  # до дальних углов (8, 0) и (8, 8) и место под новую карту
        view = frame[:max(y1, 8), :max(x1, 8)]
        thumb = cv2.resize(view, (max(view.shape[1] // 8, 1), max(view.shape[0] // 8, 1)),
                           interpolation=cv2.INTER_AREA).astype(np.int16)
        if (self._reading is None or self._thumb is None or self._thumb.shape != thumb.shape
                or now >= self._reread or np.abs(thumb - self._thumb).max() > 10):
            self._thumb, self._reread = thumb, now + 3
            self._reading = self.vision.read(frame, self.board)
        return self._reading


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

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.running = True
        self.rescan = self.save_shot = self.blink = self.mirror = False
        self.probe_request = threading.Event()
        self.veiled = threading.Condition()
        self.veil_id = self.veil_done = 0
        self.shown = False
        self._calm = None  # как выглядел экран вместе с подсказками, когда всё было прочитано
        self._fresh = 0    # сколько ещё чистых снимков надо сделать

    def run(self):
        try:
            grabber, pipe = capture.Grabber(), Pipeline(self.config)
        except Exception:
            traceback.print_exc()
            return
        print("Готово. Открой экран храма в игре.")
        saved, last = json.dumps(self.config.get("scale")), None
        while self.running:
            t = time.monotonic()
            try:
                rect = grabber.rect()
                if self.probe_request.is_set():
                    self.probe_request.clear()
                    spot = (rect[0] + PROBE[0] + 8, rect[1] + PROBE[1] + 8, 16, 16)
                    self.probed.emit(is_magenta(grabber.grab_layered(spot)), is_magenta(grabber.grab(spot)))
                if self.rescan:
                    self.rescan = False
                    self._fresh = 4
                    pipe.rescan()
                frame = self._grab(grabber, rect)
                if frame is not None:
                    scene = pipe.step(frame, t)
                    if (scene is not None) != self.shown:
                        self.shown = scene is not None
                        print("Храм виден, подсказки включены" if scene else "Экран храма закрыт")
                    if scene and (not last or scene.advice is not last.advice):
                        detail(report(scene, pipe))
                    if scene and self.mirror and scene != last:
                        self.picture.emit(to_image(frame), scene)
                    last = scene
                    self.scene.emit(scene, rect)
                    if self.save_shot:
                        self.save_shot = False
                        self._save(frame, scene)
                if json.dumps(self.config.get("scale")) != saved:
                    saved = json.dumps(self.config.get("scale"))
                    CONFIG.write_text(json.dumps(self.config, ensure_ascii=False, indent=2), encoding="utf8")
            except Exception:
                traceback.print_exc()
                time.sleep(1)
            pause = .35 if pipe.board else .7
            time.sleep(max(.05, pause - (time.monotonic() - t)))

    def _grab(self, grabber, rect):
        """Чистый снимок. None — читать нечего: на экране ничего не изменилось."""
        if not (self.blink and self.shown):
            return grabber.grab(rect)
        # Наши подсказки попадают в снимок. Прячем их, только когда на экране что-то поменялось.
        look = grabber.grab(rect)[::8, ::8].astype(np.int16)
        if not self.save_shot and self._fresh <= 0:
            if self._calm is None:
                self._calm = look
                return None
            if look.shape == self._calm.shape and (np.abs(look - self._calm).max(2) > 24).mean() < .0004:
                return None
            self._fresh = 4  # нужно несколько кадров подряд: трекер ждёт подтверждения
        self._fresh -= 1
        self._calm = None
        self.veil_id += 1
        self.veil.emit(self.veil_id)
        try:
            with self.veiled:
                if not self.veiled.wait_for(lambda: self.veil_done == self.veil_id, .5):
                    return None  # окно не успело спрятаться: такой кадр читать нельзя
            time.sleep(.06)  # Windows ещё должен перерисовать экран
            return grabber.grab(rect)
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
    cards = [f"{c.kind}({c.score:.2f})" for c in scene.cards]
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
        self.keys = {}
        self.tries = 0
        self.ready = not capture.WINDOWS  # до проверки ничего не рисуем, иначе прочитаем сами себя
        self.window.show()
        self.worker.start(QThread.LowPriority)  # игра важнее
        self.timer = QTimer(self, interval=40, timeout=self.poll_keys)
        self.timer.start()
        self.top = QTimer(self, interval=1000, timeout=self.raise_overlay)
        self.top.start()
        if capture.WINDOWS:
            QTimer.singleShot(600, self.probe)

    def raise_overlay(self):
        if self.window.enabled:
            capture.keep_on_top(int(self.window.winId()))

    # Проверяем делом: рисуем квадрат и смотрим, есть ли он на экране и попадает ли в наши снимки.
    def probe(self):
        if self.rect is None:  # первого кадра ещё не было
            QTimer.singleShot(300, self.probe)
            return
        self.tries += 1
        self.window.probe = True
        self.window.repaint()
        self.raise_overlay()
        QTimer.singleShot(250, lambda: self.worker.probe_request.set())

    def on_probed(self, seen, captured):
        if self.ready:
            return
        detail(f"проверка {self.tries}: виден={seen} в снимке={captured}; {capture.describe(int(self.window.winId()))}")
        if not (seen or captured) and self.tries < 5:
            self.window.hide()
            self.window.show()
            self.window.setGeometry(*self.rect)
            QTimer.singleShot(300, self.probe)
            return
        self.window.probe = False
        self.window.repaint()
        self.worker.blink = captured
        self.ready = True
        if seen or captured:
            print("Проверка: оверлей виден на экране")
        else:
            print("Оверлей поверх игры не показывается. Открываю подсказки в отдельном окне: поставь его рядом с игрой")
            self.show_mirror(True)

    def show_mirror(self, on):
        self.worker.mirror = on
        self.mirror.setVisible(on)
        if on:
            capture.hide_from_capture(int(self.mirror.winId()))  # чтобы не мешало, если лежит поверх игры
            self.worker.rescan = True  # сразу прислать картинку

    def on_scene(self, scene, rect):
        if rect != self.rect:
            self.rect = rect
            self.window.setGeometry(*rect)
            detail(f"окно игры: {rect}")
        if self.ready:
            self.window.set_scene(scene)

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
        if self.pressed(VK_F6):
            self.show_mirror(not self.mirror.isVisible())
        if self.pressed(VK_F7):
            self.worker.save_shot = True
        if self.pressed(VK_F8):
            self.window.enabled = not self.window.enabled
            self.window.update()
            print("Подсказки поверх игры:", "включены" if self.window.enabled else "скрыты (F8 — вернуть)")
        if self.pressed(VK_F9):
            self.worker.rescan = True
            print("Ищу поле заново")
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
    print("F6 — подсказки отдельным окном, F7 — сохранить снимок, F8 — скрыть/показать, "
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

    from . import rooms as R
    _app = QGuiApplication.instance() or QGuiApplication([])  # нужен для шрифтов
    img = cv2.imdecode(np.fromfile(src, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        print("Не удалось открыть картинку")
        return 1
    pipe = Pipeline()
    pipe.step(img, 0.0)
    scene = pipe.step(img, 1.0)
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
