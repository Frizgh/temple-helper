"""Компьютерное зрение: где на кадре поле и карты, что стоит в клетках.

Экран храма — строгая аксонометрия, поэтому хватает трёх чисел: центр клетки входа и шаг u.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import rooms as R

ASSETS = Path(__file__).with_name("assets")
RATIO = 0.857          # вертикальный шаг / горизонтальный
ICON_SCALE = 0.01305   # масштаб иконки 60 px на единицу шага u
CELL_U = 30            # шаг, к которому приводим картинку для распознавания
WALL_U = 32            # шаг шаблона стен
WALL_BOX = (-6.9, 3.6, -5.2, 5.2)   # границы шаблона стен в долях u от клетки входа
PROBE_BOX = (-3.2, 1.6, -1.8, 2.8)  # кусочек стен у входа: по нему дёшево видно, открыт ли храм
U_RANGE = (28.0, 130.0)

# Интерфейс игры привязан к высоте окна: по ней сразу известно, где поле.
U_PER_H, CENTER_Y = 0.04798, 0.4820
# Карты: столбец от левого края, медальоны: два столбца от правого. Всё в долях u.
CARD_X, CARD_Y, SLOT = 5.35, -8.60, 2.087
MEDAL_X, MEDAL_Y = (3.22, 1.144), 0.534 - 4 * RATIO

LOCATE_MIN = 0.50      # порог «поле найдено»
PROBE_MIN = 0.55
ICON_MIN = 0.60        # ниже — «не распознано»
MEDAL_MIN = 0.72       # у медальонов строже: стрелки усиления отдалённо похожи на броню
FRAME_MIN = 0.62
EMPTY_MIN = 0.38       # сходство с пустой клеткой: у пустых от 0,52, у занятых и закрытых до 0,16
RED_MIN = 0.015        # у карты Sacrifice Room ярко-красного ~3 %, у прочих до 0,1 %
CLEAR = "clear"        # клетка точно пуста
CHANGED = 14           # насколько должна измениться картинка клетки, чтобы читать её заново


@dataclass(frozen=True)
class Board:
    """Поле на экране: центр клетки входа (4, 8) и горизонтальный шаг."""
    ox: float
    oy: float
    u: float
    score: float = 1.0

    def center(self, cell) -> tuple[float, float]:
        a, b = cell[0] - 4, 8 - cell[1]
        return self.ox + (a + b) * self.u, self.oy + (a - b) * self.u * RATIO

    def diamond(self, cell, k=1.0):
        x, y = self.center(cell)
        w, h = self.u * k, self.u * RATIO * k
        return [(x, y - h), (x + w, y), (x, y + h), (x - w, y)]


def expected(w: int, h: int) -> Board:
    """Где поле должно быть в окне такого размера."""
    u = U_PER_H * h
    return Board(w / 2 - 4 * u, CENTER_Y * h + 4 * u * RATIO, u)


@dataclass(frozen=True)
class Card:
    """Карта слева или медальон справа."""
    kind: str
    x: float
    y: float
    score: float
    medal: bool = False

    @property
    def key(self) -> str:
        return ("m:" if self.medal else "") + self.kind


@dataclass
class Reading:
    board: Board
    cells: R.Grid = field(default_factory=dict)
    cards: list[Card] = field(default_factory=list)
    active: bool = False  # храм уже запущен: ставить ничего нельзя
    clear: frozenset = frozenset()  # клетки, которые точно пусты (а не закрыты чем-то)


def _load(name, flag=cv2.IMREAD_COLOR):
    # np.fromfile: cv2.imread не открывает пути с кириллицей на Windows
    img = cv2.imdecode(np.fromfile(ASSETS / name, np.uint8), flag)
    if img is None:
        raise FileNotFoundError(ASSETS / name)
    return img


def _ncc(img, tpl, mask=None):
    if img.shape[0] < tpl.shape[0] or img.shape[1] < tpl.shape[1]:
        return None
    q = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED, mask=mask)
    q[~np.isfinite(q) | (q > 1.001)] = -1
    return q


def _resize(img, k):
    if abs(k - 1) < 1e-3:
        return img
    return cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)


class Icons:
    """Сверяет клетку сразу со всеми иконками: нормированная корреляция с маской в три умножения матриц."""

    def __init__(self):
        n = round(60 * ICON_SCALE * CELL_U)
        self.n, self.kinds, tpl, masks = n, [], [], []
        for name, kind in R.ICONS.items():
            rgba = cv2.resize(_load(f"icons/{name}.png", cv2.IMREAD_UNCHANGED), (n, n), interpolation=cv2.INTER_AREA)
            m = (rgba[..., 3] > 128).astype(np.float32)
            c = rgba[..., :3].astype(np.float32)
            c = (c - (c * m[..., None]).sum((0, 1)) / m.sum()) * m[..., None]
            self.kinds.append(kind)
            tpl.append(c.ravel() / np.sqrt((c ** 2).sum()))
            masks.append(m.ravel())
        self.tpl, self.masks = np.stack(tpl).T, np.stack(masks).T
        self.area = self.masks.sum(0)

    def match(self, patch, reach=3):
        """Лучшая иконка возле центра квадрата: (тип, отклик)."""
        n, c = self.n, patch.shape[0] // 2
        a = max(c - n // 2 - reach, 0)
        img = patch[a:a + n + 2 * reach, a:a + n + 2 * reach].astype(np.float32)
        if img.shape[0] < n or img.shape[1] < n:
            return R.UNKNOWN, -1.0
        win = np.lib.stride_tricks.sliding_window_view(img, (n, n), (0, 1)).reshape(-1, 3, n * n)
        top = win.transpose(0, 2, 1).reshape(len(win), -1) @ self.tpl
        sums = win @ self.masks                              # окно × канал × иконка
        energy = (win ** 2).sum(1) @ self.masks - (sums ** 2).sum(1) / self.area
        q = top / np.sqrt(np.maximum(energy, 1e-3))
        k = int(q.max(0).argmax())
        return self.kinds[k], float(q[:, k].max())


class Vision:
    def __init__(self):
        walls = _load("walls.png", cv2.IMREAD_GRAYSCALE)
        mask = _load("walls_mask.png", cv2.IMREAD_GRAYSCALE)
        x0, _, y0, _ = WALL_BOX
        a, b, c, d = (round((v - o) * WALL_U) for v, o in zip(PROBE_BOX, (x0, x0, y0, y0)))
        self.walls, self.walls_mask = walls, (mask > 127).astype(np.uint8)
        self.coarse = _resize(walls, .5), (_resize(mask, .5) > 127).astype(np.uint8)
        self.nook = _resize(walls[c:d, a:b], .5), (_resize(mask[c:d, a:b], .5) > 127).astype(np.uint8)
        self.frame = _load("card_frame.png")
        self.frame_mask = (_load("card_mask.png", cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        self.empty = cv2.cvtColor(_load("empty.png"), cv2.COLOR_BGR2GRAY)
        self.empty_mask = (_load("empty_mask.png", cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        self.icons = Icons()
        self.column = CARD_X  # столбец карт в долях u; уточняется, если карт на обычном месте нет
        self.forget()

    def forget(self):
        """Забыть прочитанное (храм закрыли)."""
        self._cache: dict = {}

    # ---------- поле ----------
    def probe(self, img, board: Board, origin) -> float:
        """Насколько кусочек экрана (с углом origin) похож на стены у входа."""
        k = WALL_U / 2 / board.u
        small = _resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), k)
        x = round((board.ox + PROBE_BOX[0] * board.u - origin[0]) * k)
        y = round((board.oy + PROBE_BOX[2] * board.u - origin[1]) * k)
        h, w = self.nook[0].shape
        q = _ncc(small[max(y - 3, 0):y + h + 3, max(x - 3, 0):x + w + 3], *self.nook)
        return -1.0 if q is None else float(q.max())

    def settle(self, img, board: Board, origin=(0, 0)) -> Board | None:
        """Уточняет место поля по всем стенам вокруг ожидаемого положения."""
        b = Board(board.ox - origin[0], board.oy - origin[1], board.u)
        b = self._refine(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), b, .012, 5, .25)
        if not b or b.score < LOCATE_MIN:
            return None
        return Board(b.ox + origin[0], b.oy + origin[1], b.u, b.score)

    def locate(self, img) -> Board | None:
        """Ищет поле на кадре при любом масштабе. Долго: только по F9 и для готовых картинок."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        tpl, mask = self.coarse
        cu = WALL_U / 2
        pad = round(cu * 1.5)  # поле может быть чуть обрезано краем кадра
        found = []
        for u in np.geomspace(*U_RANGE, 52):
            small = cv2.copyMakeBorder(_resize(gray, cu / u), pad, pad, pad, pad, cv2.BORDER_CONSTANT)
            q = _ncc(small, tpl, mask)
            if q is not None:
                _, v, _, p = cv2.minMaxLoc(q)
                found.append((v, u, (p[0] - pad) * u / cu, (p[1] - pad) * u / cu))
        best = None
        for v, u, x, y in sorted(found, reverse=True)[:3]:
            if v < LOCATE_MIN * .7:
                continue
            b = self._refine(gray, Board(x - WALL_BOX[0] * u, y - WALL_BOX[2] * u, u), .035, 9, .35)
            if b and (best is None or b.score > best.score):
                best = b
        if best:
            best = self._refine(gray, best, .006, 7, .12) or best
        return best if best and best.score >= LOCATE_MIN else None

    def _refine(self, gray, b: Board, spread, steps, pad):
        x0, x1, y0, y1 = WALL_BOX
        ax, ay = int(b.ox + (x0 - pad) * b.u), int(b.oy + (y0 - pad) * b.u)
        bx, by = int(b.ox + (x1 + pad) * b.u), int(b.oy + (y1 + pad) * b.u)
        h, w = gray.shape
        crop = gray[max(ay, 0):min(by, h), max(ax, 0):min(bx, w)]
        if crop.size == 0:
            return None
        crop = cv2.copyMakeBorder(crop, max(-ay, 0), max(by - h, 0), max(-ax, 0), max(bx - w, 0),
                                  cv2.BORDER_CONSTANT)
        best = None
        for u in b.u * np.linspace(1 - spread, 1 + spread, steps):
            k = WALL_U / u
            q = _ncc(_resize(crop, k), self.walls, self.walls_mask)
            if q is None:
                continue
            _, v, _, (px, py) = cv2.minMaxLoc(q)
            if best is None or v > best.score:
                dx, dy = _subpixel(q[py], px), _subpixel(q[:, px], py)
                best = Board(float(ax + (px + dx) / k - x0 * u), float(ay + (py + dy) / k - y0 * u), float(u), float(v))
        return best

    # ---------- чтение ----------
    @staticmethod
    def regions(b: Board, w: int, h: int) -> dict:
        """Какие прямоугольники экрана нужны, чтобы прочитать храм."""
        def box(x0, y0, x1, y1):
            x0, y0, x1, y1 = max(int(x0), 0), max(int(y0), 0), min(int(x1), w), min(int(y1), h)
            return (x0, y0, x1, y1) if x1 - x0 > b.u and y1 - y0 > b.u / 3 else None

        u, cy = b.u, b.oy - 4 * b.u * RATIO
        out = {
            "board": box(b.ox - 5.2 * u, b.oy - 11.4 * u, b.ox + 13.2 * u, b.oy + 4.6 * u),
            "cards": box(0, b.oy + (CARD_Y - 1.2) * u, (CARD_X + 3.4) * u,
                         b.oy + (CARD_Y + 7 * SLOT + 1.2) * u),
            "medals": box(w - 4.3 * u, b.oy + (MEDAL_Y - 1) * u, w, b.oy + (MEDAL_Y + 2 * SLOT + 1) * u),
            "button": box(b.ox + 1.7 * u, cy + 8.8 * u, b.ox + 6.3 * u, cy + 9.3 * u),
        }
        return {k: v for k, v in out.items() if v}

    def read(self, images: dict, rects: dict, board: Board, w: int) -> Reading:
        """images — снимки прямоугольников rects. Клетки без изменений берутся из памяти."""
        k = CELL_U / board.u
        small = {n: (_resize(img, k), rects[n][0], rects[n][1]) for n, img in images.items()}

        def patch(name, x, y, half):
            if name not in small:
                return None
            img, ox, oy = small[name]
            px, py = round((x - ox) * k), round((y - oy) * k)
            if not (0 <= px < img.shape[1] and 0 <= py < img.shape[0]):
                return None
            part = img[max(py - half, 0):py + half + 1, max(px - half, 0):px + half + 1]
            if part.shape[:2] != (2 * half + 1, 2 * half + 1):  # у края кадра
                part = cv2.copyMakeBorder(part, max(half - py, 0), max(py + half + 1 - img.shape[0], 0),
                                          max(half - px, 0), max(px + half + 1 - img.shape[1], 0),
                                          cv2.BORDER_REPLICATE)
            return part

        cells, clear = {}, set()
        for y in range(9):
            for x in range(9):
                p = patch("board", *board.center((x, y)), 18)
                if p is not None:
                    kind = self._cached((x, y), p, self._classify_cell)[0]
                    if kind == CLEAR:
                        clear.add((x, y))
                    elif kind != R.EMPTY:
                        cells[(x, y)] = kind
        def hand():
            for i in range(8):
                x, y = self.column * board.u, board.oy + (CARD_Y + i * SLOT) * board.u
                p = patch("cards", x, y, 56)
                got = self._cached(("card", i), p, self._classify_slot) if p is not None else None
                if got:
                    yield Card(got[0], x + got[2] / k, y + got[3] / k, got[1])

        cards = list(hand())
        if not cards and "cards" in small:
            strip, ox, _ = small["cards"]
            x = self._cached("column", strip, self._find_column)
            if x is not None and abs((ox + x / k) / board.u - self.column) > .1:
                self.column = (ox + x / k) / board.u
                cards = list(hand())
        for i in range(6):
            x, y = w - MEDAL_X[i % 2] * board.u, board.oy + (MEDAL_Y + i // 2 * SLOT) * board.u
            p = patch("medals", x, y, 20)
            got = self._cached(("medal", i), p, self._classify_medal) if p is not None else None
            if got:
                cards.append(Card(got[0], x, y, got[1], medal=True))
        b, _, r = np.median(images["button"].reshape(-1, 3), 0) if "button" in images else (1, 1, 1)
        return Reading(board, cells, cards, bool(r > 1.8 * b and r > 40), frozenset(clear))

    def _cached(self, key, patch, classify):
        old = self._cache.get(key)
        now = patch.astype(np.int16)
        if old is not None and old[0].shape == now.shape and np.abs(now - old[0]).max() <= CHANGED:
            return old[1]
        got = classify(patch)
        self._cache[key] = (now, got)
        return got

    def _classify_cell(self, patch):
        q = _ncc(cv2.copyMakeBorder(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), 1, 1, 1, 1, cv2.BORDER_REPLICATE),
                 self.empty, self.empty_mask)
        if q.max() > EMPTY_MIN:
            return CLEAR, float(q.max())
        floor, blob = floor_score(patch), blob_score(patch)
        if floor < FLOOR_MIN and blob < EMPTY_BLOB:
            return R.EMPTY, floor  # чем-то закрыта: ни рисунка пустой клетки, ни пола
        kind, score = self.icons.match(patch)
        if score >= ICON_MIN:
            return kind, score
        if floor < FLOOR_MIN:
            return R.EMPTY, floor
        return (R.UNKNOWN, score) if blob > BLOB_MIN else (R.PATH, floor)

    def _find_column(self, strip):
        """Где в полосе слева стоят карты: x самой похожей рамки или None."""
        q = _ncc(strip, self.frame, self.frame_mask)
        if q is None:
            return None
        _, v, _, (px, _) = cv2.minMaxLoc(q)
        return px + self.frame.shape[1] // 2 if v >= FRAME_MIN else None

    def _classify_slot(self, patch):
        """Место под карту: (тип, отклик, сдвиг x, сдвиг y) или None, если карты нет."""
        q = _ncc(patch, self.frame, self.frame_mask)
        if q is None:
            return None
        _, v, _, (px, py) = cv2.minMaxLoc(q)
        if v < FRAME_MIN:
            return None
        cx, cy, half = px + self.frame.shape[1] // 2, py + self.frame.shape[0] // 2, 20
        kind, score = self._classify_card(patch[max(cy - half, 0):cy + half + 1, max(cx - half, 0):cx + half + 1])
        return kind, score, cx - patch.shape[1] // 2, cy - patch.shape[0] // 2

    def _classify_card(self, patch):
        kind, score = self.icons.match(patch)
        if score >= ICON_MIN:
            return kind, score
        exits = path_exits(patch)
        if exits:
            return R.path_kind(exits), 1.0
        px = patch.astype(np.float32)
        red = float(((px[..., 2] > 90) & (px[..., 2] > 3 * px[..., 0] + 10)).mean())
        if red > RED_MIN:   # ярко-красный рисунок — «Sacrifice Room»
            return R.SACRIFICE, red
        return R.UNKNOWN, score

    def _classify_medal(self, patch):
        kind, score = self.icons.match(patch)
        if score >= MEDAL_MIN:
            return kind, score
        # не комната: усиление, замок и прочее; пустое место тёмное и ровное
        return (R.UNKNOWN, score) if blob_score(patch) > BLOB_MIN else None


def _subpixel(line, i):
    """Вершина параболы по трём точкам: точность лучше пикселя."""
    if not 0 < i < len(line) - 1:
        return 0.0
    l, c, r = (float(line[j]) for j in (i - 1, i, i + 1))
    d = l - 2 * c + r
    return 0.0 if d >= -1e-9 else max(-.5, min(.5, .5 * (l - r) / d))


# Пол комнат и дорог коричневый, пустая клетка — почти чёрная с сизой сеткой.
FLOOR_MIN = 9.0
BLOB_MIN = 22.0
EMPTY_BLOB = 12.0
CARD_FLOOR = 4.0
CARD_FLAT = 9.0
ARMS = {"UL": (-9, -8), "UR": (9, -8), "LR": (9, 8), "LL": (-9, 8)}  # рукава дороги на карте при шаге 30
_yy, _xx = np.mgrid[-18:19, -18:19].astype(np.float32)
_D = abs(_xx) / 30 + abs(_yy) / 25.7
_FLOOR = (_D > .40) & (_D < .55)
_BLOB = _xx ** 2 + _yy ** 2 < 81


def _middle(patch):
    c = patch.shape[0] // 2
    return patch[c - 18:c + 19, c - 18:c + 19]


def floor_score(patch) -> float:
    px = _middle(patch)[_FLOOR].astype(np.float32)
    return float(np.median(px[:, 2] - px[:, 0]))


def path_exits(patch) -> list[str]:
    """Куда открыта дорога на карте. Пусто — это не дорога."""
    cy, cx = patch.shape[0] // 2, patch.shape[1] // 2

    def brown(x, y, r=1):
        px = patch[cy + y - r:cy + y + r + 1, cx + x - r:cx + x + r + 1].astype(np.float32)
        return float(np.median(px[..., 2] - px[..., 0]))

    core = cv2.cvtColor(patch[cy - 3:cy + 4, cx - 3:cx + 4], cv2.COLOR_BGR2GRAY)
    if brown(0, 0, 3) < CARD_FLOOR or core.std() > CARD_FLAT:
        return []  # в середине дороги ровный пол, у комнаты там иконка
    return [side for side, (dx, dy) in ARMS.items() if brown(dx, dy) >= CARD_FLOOR]


def blob_score(patch) -> float:
    return float(cv2.cvtColor(_middle(patch), cv2.COLOR_BGR2GRAY)[_BLOB].std())
