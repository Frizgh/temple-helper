"""Главный цикл: экран -> зрение -> советчик -> оверлей."""
from __future__ import annotations

import json
import os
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
from PySide6.QtWidgets import QApplication  # noqa: E402

from . import capture, layout  # noqa: E402
from .advisor import Advisor  # noqa: E402
from .overlay import Overlay, Scene  # noqa: E402
from .tracker import Tracker  # noqa: E402
from .vision import Reading, Vision  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config.json"
VK_SHIFT, VK_F7, VK_F8, VK_F9, VK_F10 = 0x10, 0x76, 0x77, 0x78, 0x79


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


class Worker(QThread):
    scene = Signal(object, object)  # (Scene | None, прямоугольник окна игры)
    veil = Signal(int)              # запасной режим: номер запроса «спрячь подсказки», 0 — «покажи»
    black = Signal()                # снимки сплошь чёрные: наше окно мешает захвату

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.running = True
        self.rescan = self.save_shot = self.blink = False
        self.probe_result: bool | None = None
        self.probe_request = threading.Event()
        self.veiled = threading.Condition()
        self.veil_id = self.veil_done = 0
        self.shown = False

    def run(self):
        try:
            grabber, pipe = capture.Grabber(), Pipeline(self.config)
        except Exception:
            traceback.print_exc()
            return
        print("Готово. Открой экран храма в игре.")
        saved, dark = json.dumps(self.config.get("scale")), 0
        while self.running:
            t = time.monotonic()
            try:
                rect = grabber.rect()
                if self.probe_request.is_set():
                    px = grabber.grab((rect[0], rect[1], 24, 24))[12, 12]
                    self.probe_result = px[0] > 200 and px[2] > 200 and px[1] < 60
                    self.probe_request.clear()
                if self.rescan:
                    self.rescan = False
                    pipe.rescan()
                frame = self._grab(grabber, rect)
                if frame is None:
                    continue
                dark = dark + 1 if frame[::16, ::16].max() < 4 else 0
                if dark == 15:
                    self.black.emit()
                if self.save_shot:
                    self.save_shot = False
                    self._save(frame)
                scene = pipe.step(frame, t)
                if (scene is not None) != self.shown:
                    self.shown = scene is not None
                    print("Храм виден, подсказки включены" if scene else "Экран храма закрыт")
                self.scene.emit(scene, rect)
                if json.dumps(self.config.get("scale")) != saved:
                    saved = json.dumps(self.config.get("scale"))
                    CONFIG.write_text(json.dumps(self.config, ensure_ascii=False, indent=2), encoding="utf8")
            except Exception:
                traceback.print_exc()
                time.sleep(1)
            pause = 1.5 if self.blink and pipe.scene else .35 if pipe.board else .7
            time.sleep(max(.05, pause - (time.monotonic() - t)))

    def _grab(self, grabber, rect):
        if not (self.blink and self.shown):
            return grabber.grab(rect)
        self.veil_id += 1
        self.veil.emit(self.veil_id)
        try:
            with self.veiled:
                if not self.veiled.wait_for(lambda: self.veil_done == self.veil_id, .5):
                    time.sleep(.1)
                    return None  # окно не успело спрятаться: такой кадр читать нельзя
            time.sleep(.1)  # Windows ещё должен перерисовать экран
            return grabber.grab(rect)
        finally:
            self.veil.emit(0)

    @staticmethod
    def _save(frame):
        folder = ROOT / "screenshots"
        folder.mkdir(exist_ok=True)
        path = folder / time.strftime("temple_%Y%m%d_%H%M%S.png")
        ok, data = cv2.imencode(".png", frame)
        if ok:
            path.write_bytes(data.tobytes())
            print(f"Снимок сохранён: {path}")


class Controller(QObject):
    def __init__(self, app: QApplication):
        super().__init__()
        self.app = app
        self.window = Overlay()
        self.worker = Worker(load_config())
        self.worker.scene.connect(self.on_scene)
        self.worker.veil.connect(self.on_veil)
        self.worker.black.connect(self.on_black)
        self.rect = None
        self.keys = {}
        self.ready = not capture.WINDOWS  # до проверки захвата ничего не рисуем, иначе прочитаем сами себя
        self.window.show()
        capture.hide_from_capture(int(self.window.winId()))
        self.worker.start(QThread.LowPriority)  # игра важнее
        self.timer = QTimer(self, interval=40, timeout=self.poll_keys)
        self.timer.start()
        if capture.WINDOWS:
            QTimer.singleShot(600, self.probe_begin)

    # Проверяем делом, а не ответом Windows: попадает ли оверлей в наш же снимок.
    def probe_begin(self):
        if self.rect is None:  # первого кадра ещё не было
            QTimer.singleShot(300, self.probe_begin)
            return
        self.window.probe = True
        self.window.repaint()
        QTimer.singleShot(150, self.worker.probe_request.set)
        QTimer.singleShot(200, self.probe_end)

    def probe_end(self):
        if self.worker.probe_request.is_set() or self.worker.probe_result is None:
            QTimer.singleShot(100, self.probe_end)
            return
        self.window.probe = False
        self.window.repaint()
        if self.worker.probe_result:
            self.worker.blink = True
            print("Windows показывает оверлей в снимках: подсказки будут мигать раз в 1,5 с на время чтения экрана")
        self.ready = True

    def on_scene(self, scene, rect):
        if rect != self.rect:
            self.rect = rect
            self.window.setGeometry(*rect)
        if self.ready:
            self.window.set_scene(scene)

    def on_veil(self, request):
        self.window.veiled = bool(request)
        self.window.repaint()  # сразу, а не когда дойдёт очередь
        if request:
            with self.worker.veiled:
                self.worker.veil_done = request
                self.worker.veiled.notify_all()

    def on_black(self):
        print("Снимки экрана чёрные. Переключаюсь на запасной режим; если не поможет, "
              "проверь, что в игре включён Windowed Fullscreen")
        capture.hide_from_capture(int(self.window.winId()), False)
        self.worker.blink = True

    def pressed(self, vk) -> bool:
        """Нажатие, а не удержание."""
        down = capture.key_down(vk)
        fresh = down and not self.keys.get(vk)
        self.keys[vk] = down
        return fresh

    def poll_keys(self):
        if self.pressed(VK_F7):
            self.worker.save_shot = True
        if self.pressed(VK_F8):
            self.window.enabled = not self.window.enabled
            self.window.update()
        if self.pressed(VK_F9):
            self.worker.rescan = True
        if self.pressed(VK_F10) and capture.key_down(VK_SHIFT):
            self.app.quit()

    def stop(self):
        self.worker.running = False
        if not self.worker.wait(15000):
            os._exit(0)  # поток занят поиском: рушить Qt под ним нельзя


def run_overlay() -> int:
    import signal
    app = QApplication([])
    app.setQuitOnLastWindowClosed(False)
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    print("Подсказчик по храму Ваал. F8 — скрыть/показать, F9 — найти поле заново, "
          "F7 — сохранить снимок, Shift+F10 — выход.")
    ctl = Controller(app)
    app.aboutToQuit.connect(ctl.stop)
    return app.exec()


def annotate(src: str, dst: str) -> int:
    """Разбирает готовый скриншот и сохраняет картинку с подсказками."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication, QImage, QPainter

    from . import rooms as R
    from .overlay import paint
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
        print(f"{n}. карта {m.card + 1} {R.NAMES[m.kind][1]} -> {m.cell}: {m.why}")
    for m in a.skipped:
        print(f"x  карта {m.card + 1} {R.NAMES[m.kind][1]}: {m.why}")
    return 0
