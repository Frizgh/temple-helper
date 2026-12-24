"""Рисование подсказок. paint() работает и в окне поверх игры, и на картинке (--image)."""
from __future__ import annotations

from dataclasses import dataclass, field

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from . import layout as L
from . import rooms as R
from .advisor import Advice
from .vision import ASSETS, Board, Card

# Цвет пары «карта — клетка» по порядку установки. Красный занят под «не ставить».
COLORS = ["#3DFF6E", "#35D6FF", "#FFE14D", "#FF6BF2", "#FF9A3D", "#A89BFF", "#FFFFFF", "#7DFFD9"]
RED, GOLD, VIOLET, ROAD, TAIL = "#FF4040", "#FFC94D", "#C77DFF", "#F2F2F2", "#FFC94D"


@dataclass(frozen=True)
class Scene:
    board: Board
    cards: tuple[Card, ...]
    advice: Advice
    cells: dict = field(default_factory=dict)  # что сейчас на поле
    plan: dict = field(default_factory=dict, compare=False)  # готовый храм целиком (F5)


def color(i: int) -> QColor:
    return QColor(COLORS[i % len(COLORS)])


def _poly(points) -> QPolygonF:
    return QPolygonF([QPointF(x, y) for x, y in points])


def _font(px: float, bold=True) -> QFont:
    f = QFont("Segoe UI")
    f.setPixelSize(max(9, round(px)))
    f.setBold(bold)
    return f


def _badge(p: QPainter, x, y, r, text, col: QColor):
    p.setPen(QPen(QColor(0, 0, 0, 230), max(1.5, r * .14)))
    p.setBrush(col)
    p.drawEllipse(QPointF(x, y), r, r)
    p.setFont(_font(r * 1.35))
    p.setPen(QColor("#101010"))
    p.drawText(QRectF(x - r, y - r, 2 * r, 2 * r), Qt.AlignCenter, text)


def _label(p: QPainter, x, y, text, col: QColor, px):
    """Подпись по центру точки на тёмной подложке."""
    f = _font(px)
    m = QFontMetricsF(f)
    w, h = m.horizontalAdvance(text) + px * .7, m.height()
    box = QRectF(x - w / 2, y - h / 2, w, h)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(0, 0, 0, 185))
    p.drawRoundedRect(box, 3, 3)
    p.setFont(f)
    p.setPen(col)
    p.drawText(box, Qt.AlignCenter, text)


def _outline(p, pts, col: QColor, width, fill=0, dash=False):
    q = _poly(pts)
    p.setBrush(QColor(col.red(), col.green(), col.blue(), fill) if fill else Qt.NoBrush)
    p.setPen(QPen(QColor(0, 0, 0, 170), width + 2.5, Qt.SolidLine, Qt.FlatCap, Qt.MiterJoin))
    if not dash:
        p.drawPolygon(q)
        p.setBrush(Qt.NoBrush)
    p.setPen(QPen(col, width, Qt.DashLine if dash else Qt.SolidLine, Qt.FlatCap, Qt.MiterJoin))
    p.drawPolygon(q)


def _cross(p, x, y, r, col: QColor, width):
    for c, w in ((QColor(0, 0, 0, 200), width + 2.5), (col, width)):
        p.setPen(QPen(c, w, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(x - r, y - r), QPointF(x + r, y + r))
        p.drawLine(QPointF(x - r, y + r), QPointF(x + r, y - r))


def paint(p: QPainter, s: Scene, full_plan: bool = False):
    p.setRenderHint(QPainter.Antialiasing)
    b, adv, u = s.board, s.advice, s.board.u
    line = max(2.0, u * .055)

    if full_plan:
        _finished(p, s, line)
        return
    _future(p, s, line)
    for c in adv.blocked:
        x, y = b.center(c)
        _cross(p, x, y + u * .02, u * .20, QColor(RED), line)
    if adv.sacrifice:
        _outline(p, b.diamond(adv.sacrifice, .84), QColor(VIOLET), line, 40, dash=True)
        x, y = b.center(adv.sacrifice)
        _label(p, x, y, "жертва", QColor(VIOLET), u * .19)
    _architect(p, b, adv, line)

    for n, m in enumerate(adv.moves):
        col = color(n)
        _outline(p, b.diamond(m.cell, .88), col, line, 70)
        x, y = b.center(m.cell)
        _badge(p, x, y - u * .20, u * .23, str(n + 1), col)
        _label(p, x, y + u * .27, R.NAMES[R.base(m.kind)][0], col, u * .19)
        if m.card < len(s.cards):
            c = s.cards[m.card]
            w, h = (u * .84, u * .72) if c.medal else (u * 1.12, u * .98)
            _outline(p, [(c.x, c.y - h), (c.x + w, c.y), (c.x, c.y + h), (c.x - w, c.y)], col, line * 1.4)
            _badge(p, c.x + w * .80, c.y - h * .55, u * (.24 if c.medal else .30), str(n + 1), col)
    for m in adv.kept:
        if m.card < len(s.cards):
            c = s.cards[m.card]
            _label(p, c.x, c.y + u * .52, "оставь", QColor(GOLD), u * .21)
    for m in adv.skipped:
        if m.card < len(s.cards):
            c = s.cards[m.card]
            _cross(p, c.x, c.y, u * .38, QColor(RED), line * 1.4)
    _panel(p, s)


_icons: dict = {}


def _icon(kind) -> QImage:
    if kind not in _icons:
        name = next((n for n, k in R.ICONS.items() if k == kind), None)
        _icons[kind] = QImage(str(ASSETS / f"icons/{name}.png")) if name else QImage()
    return _icons[kind]


def _finished(p, s: Scene, line):
    """F5: только готовый храм и сверка с ним, без подсказок текущего шага."""
    b, u = s.board, s.board.u
    good = 0
    for c, kind in s.plan.items():
        x, y = b.center(c)
        have = s.cells.get(c, R.EMPTY)
        if R.same_card(have, kind):
            good += 1
            _outline(p, b.diamond(c, .88), color(0), line * .9, 25)
            continue
        if have != R.EMPTY:  # стоит не то: показываем, что должно быть
            _outline(p, b.diamond(c, .88), QColor(RED), line * .7)
        p.save()
        p.setOpacity(.85)
        r = u * (.27 if have == R.EMPTY else .22)
        spot = QRectF(x - r, y - r, 2 * r, 2 * r) if have == R.EMPTY else QRectF(x - r, y + u * .12, 2 * r, 2 * r)
        if kind == R.PATH:
            _outline(p, b.diamond(c, .35), QColor("#C8B070"), line * .6)
        else:
            p.drawImage(spot, _icon(kind))
        p.restore()
    _table(p, s, [("Готовый храм", QColor("#FFFFFF"), 1.12, True),
                  (f"Уже на месте: {good} из {len(s.plan)}", color(0), 1, True),
                  ("Зелёная рамка — стоит верно. Красная — стоит не то, маленькая иконка внизу показывает, "
                   "что должно быть", QColor("#D8D8D8"), .95, False),
                  ("F5 — вернуться к подсказкам", QColor(GOLD), 1, True)])


def _future(p, s: Scene, line):
    """Бледно: что ещё впереди. Линия — дорога, маленькие иконки — будущие комнаты."""
    b, adv, u = s.board, s.advice, s.board.u
    now = {m.cell for m in adv.moves}
    ghost = adv.ghost
    p.save()
    p.setOpacity(.42)
    for c, kind in ghost.items():
        if c in now or kind == R.ARCHITECT:
            continue
        x, y = b.center(c)
        if kind == R.PATH:
            _outline(p, b.diamond(c, .35), QColor("#C8B070"), line * .6)
        else:
            r = u * .27
            p.drawImage(QRectF(x - r, y - r, 2 * r, 2 * r), _icon(kind))
    p.restore()
    # Линия идёт по порядку: от уже лежащей дороги, дальше от клетки к клетке маршрута.
    laid = {c for c, k in s.cells.items() if k == R.PATH} | {L.ENTRY}
    drawn: list = []
    for c in adv.route:
        near = R.neighbours(c)
        prev = next((d for d in reversed(drawn) if d in near), None) or next((n for n in near if n in laid), None)
        tail = c in L.LURE_BRANCHES
        col = QColor(TAIL if tail else ROAD)
        if prev:
            for q, w in ((QColor(0, 0, 0, 150), line * 1.9), (col, line * (.7 if tail else 1.15))):
                p.setPen(QPen(q, w, Qt.DashLine if tail else Qt.SolidLine, Qt.RoundCap))
                p.drawLine(QPointF(*b.center(prev)), QPointF(*b.center(c)))
        drawn.append(c)
    p.setPen(Qt.NoPen)
    for c in adv.route:
        if c not in now:
            p.setBrush(QColor(TAIL if c in L.LURE_BRANCHES else ROAD))
            p.drawEllipse(QPointF(*b.center(c)), u * .08, u * .08)


def _architect(p, b: Board, adv: Advice, line):
    u = b.u
    x, y = b.center(L.ARCHITECT_SPOT)
    if adv.architect_ok:
        _outline(p, b.diamond(L.ARCHITECT_SPOT, .93), QColor(COLORS[0]), line * .8)
        return
    _outline(p, b.diamond(L.ARCHITECT_SPOT, .90), QColor(GOLD), line, 45, dash=True)
    _label(p, x, y, "архитектор сюда", QColor(GOLD), u * .19)
    if adv.architect:
        _outline(p, b.diamond(adv.architect, .90), QColor(RED), line)
        ax, ay = b.center(adv.architect)
        _label(p, ax, ay + u * .42, "не здесь", QColor(RED), u * .19)


def _panel(p, s: Scene):
    adv, u = s.advice, s.board.u
    px = max(12.0, u * .235)
    rows = [(adv.title, QColor("#FFFFFF"), px * 1.12, True)]
    if adv.architect_ok:
        rows.append(("Архитектор на месте", color(0), px, True))
    elif adv.architect:
        rows.append(("Архитектор не на месте", QColor(RED), px, True))
    if s.plan and adv.step == 1:
        rows.append(("Белая линия — основная дорога, вдоль неё по краю потом встанет змейка. "
                     "Готовый храм: F5", QColor(ROAD), px * .95, False))
        rows.append(("Жёлтые хвосты — только чтобы архитектор встал в жёлтую клетку", QColor(TAIL), px * .95, False))
    if adv.step > 1:
        rows.append((f"Край змеи: {adv.progress[0]} из {adv.progress[1]}", QColor("#D8D8D8"), px, False))
    for n, m in enumerate(adv.moves):
        name = "Медальон " + R.NAMES[m.kind][0] if m.medal else R.NAMES[R.base(m.kind)][1]
        rows.append((f"{n + 1}. {name}: {m.why}", color(n), px, True))
    for m in adv.skipped:
        rows.append((f"✕ {R.NAMES[R.base(m.kind)][1]}: {m.why}", QColor(RED), px, False))
    if adv.kept:
        saved = [m for m in adv.kept if m.why != "пригодится"]
        if saved:
            keep = ", ".join(R.NAMES[m.kind][0] for m in saved)
            rows.append((f"Береги медальоны {saved[0].why}: {keep}", QColor(GOLD), px * .95, False))
    for t in adv.notes:
        done = t.startswith("Ставить больше нечего")
        rows.append((t, color(0) if done else QColor(GOLD), px * (1.05 if done else .95), done))

    _draw_table(p, s, rows, px)


def _table(p, s: Scene, rows):
    px = max(12.0, s.board.u * .235)
    _draw_table(p, s, [(text, col, px * k, bold) for text, col, k, bold in rows], px)


def _draw_table(p, s: Scene, rows, px):
    b, u = s.board, s.board.u
    pad, width = px * .7, u * 5.6
    hand = [c for c in s.cards if not c.medal]
    if hand:
        x0, y0 = hand[0].x + u * 1.65, hand[0].y - u * 1.7
    else:
        x0, y0 = max(b.ox - u * 11, 8), b.oy - u * 10.2
    y0 = max(y0, 8)
    flags = Qt.TextWordWrap | Qt.AlignLeft
    boxes, y = [], y0 + pad
    for text, col, size, bold in rows:
        f = _font(size, bold)
        h = QFontMetricsF(f).boundingRect(QRectF(0, 0, width - 2 * pad, 9999), flags, text).height()
        boxes.append((QRectF(x0 + pad, y, width - 2 * pad, h + 2), text, col, f))
        y += h + px * .32
    p.setPen(QPen(QColor(255, 201, 77, 90), 1))
    p.setBrush(QColor(8, 8, 10, 215))
    p.drawRoundedRect(QRectF(x0, y0, width, y - y0 + pad * .6), 6, 6)
    for box, text, col, f in boxes:
        p.setFont(f)
        p.setPen(col)
        p.drawText(box, flags, text)


PROBE = (40, 40, 32, 32)  # проверочный квадрат внутри окна игры


class Mirror(QWidget):
    """Обычное окно с той же картинкой: запасной вариант, если оверлей поверх игры не виден."""

    def __init__(self):
        super().__init__(None, Qt.Window)
        self.setWindowTitle("Храм: подсказки")
        self.resize(1000, 560)
        self.image, self.scene = None, None
        self.full_plan = False

    def set_picture(self, image, scene):
        self.image, self.scene = image, scene
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#101010"))
        if not self.scene or self.image is None:
            p.setPen(QColor("#D8D8D8"))
            p.setFont(_font(18))
            p.drawText(self.rect(), Qt.AlignCenter, "Открой экран храма в игре")
        else:
            b = self.scene.board
            xs = [c.x for c in self.scene.cards]
            left, right = min(xs + [b.ox - 5.4 * b.u]) - 1.6 * b.u, max(xs + [b.ox + 11.8 * b.u]) + 1.2 * b.u
            top, bottom = b.oy - 11.5 * b.u, b.oy + 5 * b.u
            k = min(self.width() / (right - left), self.height() / (bottom - top))
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.scale(k, k)
            p.translate(-left, -top)
            p.drawImage(0, 0, self.image)
            paint(p, self.scene, self.full_plan)
        p.end()


class Overlay(QWidget):
    """Прозрачное окно поверх игры: клики проходят насквозь, фокус не забирает."""

    def __init__(self):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
                         | Qt.WindowTransparentForInput | Qt.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.scene: Scene | None = None
        self.enabled = True
        self.veiled = False  # на время снимка в запасном режиме не рисуем ничего
        self.full_plan = False  # F5: показать готовый храм
        self.probe = False  # проверочный квадрат: видит ли захват экрана наше окно

    def set_scene(self, scene):
        if scene != self.scene:
            self.scene = scene
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        if self.probe:
            p.fillRect(*PROBE, QColor(255, 0, 255))
        elif self.enabled and self.scene and not self.veiled:
            paint(p, self.scene, self.full_plan)
        p.end()
