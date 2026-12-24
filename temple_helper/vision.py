"""Компьютерное зрение: где на кадре поле и карты, что стоит в клетках.

Экран храма — строгая аксонометрия, поэтому хватает трёх чисел: центр клетки входа и шаг u.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import rooms as R

ASSETS = Path(__file__).with_name("assets")
RATIO = 0.857          # вертикальный шаг / горизонтальный
ICON_SCALE = 0.01305   # масштаб иконки 60 px на единицу шага u
CELL_U = 60            # шаг, к которому приводим картинку для распознавания
WALL_U = 32            # шаг шаблона стен
WALL_BOX = (-6.9, 3.6, -5.2, 5.2)  # границы шаблона стен в долях u от клетки входа
CARD_HALF = (86, 62)
PATH_HALF = 34
U_RANGE = (28.0, 130.0)

LOCATE_MIN = 0.50      # порог «поле найдено»
TRACK_MIN = 0.45
ICON_MIN = 0.60        # ниже — «не распознано»
FRAME_MIN = 0.62
PATH_MIN = 0.70
RED_MIN = 0.015         # у карты Sacrifice Room ярко-красного ~3 %, у прочих до 0,1 %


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


@dataclass(frozen=True)
class Card:
    kind: str
    x: float
    y: float
    score: float


@dataclass
class Reading:
    board: Board
    cells: R.Grid = field(default_factory=dict)
    cards: list[Card] = field(default_factory=list)
    scores: dict = field(default_factory=dict)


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


class Vision:
    def __init__(self, threads: int = 4):
        self.pool = ThreadPoolExecutor(threads)
        self.walls = _load("walls.png", cv2.IMREAD_GRAYSCALE)
        self.walls_mask = _load("walls_mask.png", cv2.IMREAD_GRAYSCALE)
        self.coarse = (_resize(self.walls, .5), (_resize(self.walls_mask, .5) > 127).astype(np.uint8))
        self.walls_mask = (self.walls_mask > 127).astype(np.uint8)
        self.frame = _load("card_frame.png")
        self.frame_mask = (_load("card_mask.png", cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        self.path_card = _load("card_path.png")
        self.icons = {}
        for name, kind in R.ICONS.items():
            rgba = _load(f"icons/{name}.png", cv2.IMREAD_UNCHANGED)
            t = _resize(rgba, ICON_SCALE * CELL_U)
            self.icons[kind] = (t[..., :3].copy(), (t[..., 3] > 128).astype(np.uint8))

    # ---------- поле ----------
    def locate(self, img, hint: float | None = None) -> Board | None:
        """Ищет поле на кадре при любом масштабе. hint — шаг u с прошлого раза."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        scales = np.geomspace(*U_RANGE, 52)
        if hint:
            scales = hint * np.array([.98, 1, 1.02])
        tpl, mask = self.coarse
        cu = WALL_U / 2

        pad = round(cu * 1.5)  # поле может быть чуть обрезано краем кадра

        def probe(u):
            small = cv2.copyMakeBorder(_resize(gray, cu / u), pad, pad, pad, pad, cv2.BORDER_CONSTANT)
            q = _ncc(small, tpl, mask)
            if q is None:
                return -1, u, 0, 0
            _, v, _, p = cv2.minMaxLoc(q)
            return v, u, (p[0] - pad) * u / cu, (p[1] - pad) * u / cu

        top = sorted(self.pool.map(probe, scales), reverse=True)[:3]
        best = None
        for v, u, x, y in top:
            if v < LOCATE_MIN * .7:
                continue
            b = self._refine(gray, Board(x - WALL_BOX[0] * u, y - WALL_BOX[2] * u, u), .035, 9, .35)
            if b and (best is None or b.score > best.score):
                best = b
        if best:
            best = self._refine(gray, best, .006, 7, .12) or best
        return best if best and best.score >= LOCATE_MIN else None

    def track(self, img, board: Board) -> Board | None:
        """Быстрая проверка, что поле на прежнем месте (или чуть сдвинулось)."""
        b = self._refine(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), board, 0, 1, .25)
        return b if b and b.score >= TRACK_MIN else None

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

        def probe(u):
            k = WALL_U / u
            q = _ncc(_resize(crop, k), self.walls, self.walls_mask)
            if q is None:
                return None
            _, v, _, (px, py) = cv2.minMaxLoc(q)
            dx = _subpixel(q[py], px)
            dy = _subpixel(q[:, px], py)
            return Board(float(ax + (px + dx) / k - x0 * u), float(ay + (py + dy) / k - y0 * u), float(u), float(v))

        us = b.u * np.linspace(1 - spread, 1 + spread, steps) if steps > 1 else [b.u]
        found = [r for r in self.pool.map(probe, us) if r]
        return max(found, key=lambda r: r.score) if found else None

    # ---------- клетки ----------
    def read_cells(self, img, board: Board):
        k = CELL_U / board.u
        jobs = []
        for y in range(9):
            for x in range(9):
                patch = self._patch(img, board.center((x, y)), k, 36)
                if patch is not None:
                    jobs.append(((x, y), patch))
        cells, scores = {}, {}
        for cell, kind, score in self.pool.map(lambda j: (j[0], *self._classify_cell(j[1])), jobs):
            scores[cell] = score
            if kind != R.EMPTY:
                cells[cell] = kind
        return cells, scores

    @staticmethod
    def _patch(img, center, k, half):
        """Квадрат вокруг точки, приведённый к шагу CELL_U; None, если клетка за краем кадра."""
        cx, cy = center
        if not (0 <= cx < img.shape[1] and 0 <= cy < img.shape[0]):
            return None
        r = half / k + 2
        x0, y0 = int(np.floor(cx - r)), int(np.floor(cy - r))
        x1, y1 = int(np.ceil(cx + r)), int(np.ceil(cy + r))
        h, w = img.shape[:2]
        crop = img[max(y0, 0):min(y1, h), max(x0, 0):min(x1, w)]
        crop = cv2.copyMakeBorder(crop, max(-y0, 0), max(y1 - h, 0), max(-x0, 0), max(x1 - w, 0),
                                  cv2.BORDER_REPLICATE)
        small = _resize(crop, k)
        mx, my = round((cx - x0) * k), round((cy - y0) * k)
        return small[max(my - half, 0):my + half + 1, max(mx - half, 0):mx + half + 1]

    def _classify_cell(self, patch):
        floor = floor_score(patch)
        if floor < FLOOR_MIN and blob_score(patch) < EMPTY_BLOB:
            return R.EMPTY, floor  # пустых клеток большинство, иконки на них не примеряем
        kind, score = self._icon(patch)
        if score >= ICON_MIN:
            return kind, score
        if floor < FLOOR_MIN:
            return R.EMPTY, floor
        return (R.UNKNOWN, score) if blob_score(patch) > BLOB_MIN else (R.PATH, floor)

    def _icon(self, patch):
        best = (R.UNKNOWN, -1.0)
        for kind, (tpl, mask) in self.icons.items():
            q = _ncc(patch, tpl, mask)
            if q is not None:
                v = float(q.max())
                if v > best[1]:
                    best = (kind, v)
        return best

    # ---------- карты ----------
    def read_cards(self, img, board: Board, column: float | None = None) -> list[Card]:
        k = CELL_U / board.u
        x0, x1 = 0, max(int(board.ox - 6.6 * board.u), 0)
        if column is not None:
            x0, x1 = max(int(column - 1.6 * board.u), 0), int(column + 1.6 * board.u)
        strip = _resize(img[:, x0:x1], k) if x1 > x0 else None
        q = _ncc(strip, self.frame, self.frame_mask) if strip is not None and strip.size else None
        if q is None:
            return []
        hw, hh = CARD_HALF
        cards, q = [], q.copy()
        while len(cards) < 12:
            _, v, _, (px, py) = cv2.minMaxLoc(q)
            if v < FRAME_MIN:
                break
            if not cards or abs(px - cards[0][0]) <= 5:  # карты всегда в одном столбце
                cards.append((px, py, v))
            q[max(py - 95, 0):py + 96, max(px - 90, 0):px + 91] = -1
        out = []
        for px, py, v in sorted(cards, key=lambda c: c[1]):
            cx, cy = px + hw, py + hh
            kind, score = self._classify_card(strip[max(cy - 40, 0):cy + 41, max(cx - 40, 0):cx + 41])
            out.append(Card(kind, x0 + cx / k, cy / k, score))
        return out

    def _classify_card(self, patch):
        kind, score = self._icon(patch)
        if score >= ICON_MIN:
            q = _ncc(patch, self.path_card)
            return (R.PATH, float(q.max())) if q is not None and q.max() > max(score, PATH_MIN) else (kind, score)
        exits = path_exits(patch)
        if exits:
            return R.path_kind(exits), 1.0
        px = patch.astype(np.float32)
        red = float(((px[..., 2] > 90) & (px[..., 2] > 3 * px[..., 0] + 10)).mean())
        if red > RED_MIN:   # ярко-красный рисунок — «Sacrifice Room»
            return R.SACRIFICE, red
        return R.UNKNOWN, score

    # ---------- всё вместе ----------
    def read(self, img, board: Board, column: float | None = None) -> Reading:
        cells, scores = self.read_cells(img, board)
        return Reading(board, cells, self.read_cards(img, board, column), scores)


def _subpixel(line, i):
    """Вершина параболы по трём точкам: точность лучше пикселя."""
    if not 0 < i < len(line) - 1:
        return 0.0
    l, c, r = (float(line[j]) for j in (i - 1, i, i + 1))
    d = l - 2 * c + r
    return 0.0 if d >= -1e-9 else max(-.5, min(.5, .5 * (l - r) / d))


# Пол комнат и дорог коричневый, пустая клетка — почти чёрная с сизой сеткой.
FLOOR_MIN = 9.0
BLOB_MIN = 26.0
CARD_FLOOR = 4.0
CARD_FLAT = 9.0
ARMS = {"UL": (-18, -15), "UR": (18, -15), "LR": (18, 15), "LL": (-18, 15)}  # рукава дороги на карте при шаге 60
EMPTY_BLOB = 14.0
_yy, _xx = np.mgrid[-36:37, -36:37].astype(np.float32)
_FLOOR = ((abs(_xx) / 60 + abs(_yy) / 51.4 > .40) & (abs(_xx) / 60 + abs(_yy) / 51.4 < .55)).astype(np.uint8)
_BLOB = ((_xx / 18) ** 2 + (_yy / 18) ** 2 < 1).astype(np.uint8)


def floor_score(patch) -> float:
    if patch.shape[:2] != _FLOOR.shape:
        patch = cv2.resize(patch, _FLOOR.shape[::-1])
    px = patch[_FLOOR > 0].astype(np.float32)
    return float(np.median(px[:, 2] - px[:, 0]))


def path_exits(patch) -> list[str]:
    """Куда открыта дорога на карте. Пусто — это не дорога."""
    cy, cx = patch.shape[0] // 2, patch.shape[1] // 2

    def brown(x, y, r=3):
        px = patch[cy + y - r:cy + y + r + 1, cx + x - r:cx + x + r + 1].astype(np.float32)
        return float(np.median(px[..., 2] - px[..., 0]))

    core = cv2.cvtColor(patch[cy - 6:cy + 7, cx - 6:cx + 7], cv2.COLOR_BGR2GRAY)
    if brown(0, 0, 6) < CARD_FLOOR or core.std() > CARD_FLAT:
        return []  # в середине дороги ровный пол, у комнаты там иконка
    return [side for side, (dx, dy) in ARMS.items() if brown(dx, dy) >= CARD_FLOOR]


def blob_score(patch) -> float:
    if patch.shape[:2] != _BLOB.shape:
        patch = cv2.resize(patch, _BLOB.shape[::-1])
    return float(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)[_BLOB > 0].std())
