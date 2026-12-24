"""Синтетические кадры: настоящие куски игры, собранные в нужную доску и любой масштаб."""
from pathlib import Path

import cv2
import numpy as np

from temple_helper import rooms as R
from temple_helper import vision as V

DATA = Path(__file__).with_name("data")
USER = cv2.imread(str(DATA / "user_1.png"))
GUIDE = cv2.imread(str(DATA / "guide_ingame.png"))
USER_BOARD = V.Board(1395.8, 757.96, 65.72)
GUIDE_BOARD = V.Board(334.14, 599.0, 51.95)


def _tile(img, board, cell, u):
    """Ромб клетки с эталонного кадра, приведённый к шагу u."""
    k = u / board.u
    w, h = int(u) + 1, int(u * V.RATIO) + 1
    cx, cy = board.center(cell)
    m = np.float32([[k, 0, w - cx * k], [0, k, h - cy * k]])
    tile = cv2.warpAffine(img, m, (2 * w + 1, 2 * h + 1), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    yy, xx = np.mgrid[-h:h + 1, -w:w + 1]
    return tile, abs(xx) / u + abs(yy) / (u * V.RATIO) <= .97


def full_screen(cells: dict, cards: list, size=(1920, 1080), u=None, medals=()) -> np.ndarray:
    """Кадр экрана храма целиком: поле по центру, карты слева."""
    w, h = size
    u = u or V.U_PER_H * h
    k = u / GUIDE_BOARD.u
    ox, oy = w / 2 - 4 * u, h * V.CENTER_Y + 4 * u * V.RATIO
    m = np.float32([[k, 0, ox - GUIDE_BOARD.ox * k], [0, k, oy - GUIDE_BOARD.oy * k]])
    img = cv2.warpAffine(GUIDE, m, (w, h), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    board = V.Board(ox, oy, u)
    empty = _tile(GUIDE, GUIDE_BOARD, (4, 4), u)
    floor = _tile(GUIDE, GUIDE_BOARD, (4, 8), u)
    room = _tile(GUIDE, GUIDE_BOARD, (7, 8), u)
    icons = {}
    for name, kind in R.ICONS.items():
        rgba = cv2.imread(str(V.ASSETS / f"icons/{name}.png"), cv2.IMREAD_UNCHANGED)
        icons[kind] = cv2.resize(rgba, None, fx=u * V.ICON_SCALE, fy=u * V.ICON_SCALE, interpolation=cv2.INTER_AREA)

    def put(center, tile, alpha):
        th, tw = tile.shape[:2]
        x, y = round(center[0] - tw / 2), round(center[1] - th / 2)
        part = img[y:y + th, x:x + tw]
        a = alpha[..., None].astype(np.float32)
        part[:] = part * (1 - a) + tile * a

    for y in range(9):
        for x in range(9):
            kind = cells.get((x, y), R.EMPTY)
            c = board.center((x, y))
            put(c, *(empty if kind == R.EMPTY else floor))
            if kind not in (R.EMPTY, R.PATH):
                put(c, *_plain(room, floor))
                put((c[0], c[1] + u * .03), icons[kind][..., :3], icons[kind][..., 3] / 255)
    cu = u / USER_BOARD.u
    for i, kind in enumerate(cards):
        src = (376, 193) if kind == R.PATH else (376, 330)
        hw, hh = int(95 * cu), int(66 * cu)
        mm = np.float32([[cu, 0, hw - src[0] * cu], [0, cu, hh - src[1] * cu]])
        tile = cv2.warpAffine(USER, mm, (2 * hw + 1, 2 * hh + 1), flags=cv2.INTER_AREA if cu < 1 else cv2.INTER_LINEAR)
        c = (V.CARD_X * u, oy + (193 - USER_BOARD.oy) * cu + i * 137.1 * cu)
        if kind != R.PATH:
            yy, xx = np.mgrid[-hh:hh + 1, -hw:hw + 1]
            tile[abs(xx) + abs(yy) * 1.15 < 40 * cu] = (22, 32, 40)
        put(c, tile, np.ones(tile.shape[:2]))
        if kind != R.PATH:
            put(c, icons[kind][..., :3], icons[kind][..., 3] / 255)
    for i, kind in enumerate(medals):
        c = (w - V.MEDAL_X[i % 2] * u, oy + (V.MEDAL_Y + i // 2 * V.SLOT) * u)
        put(c, *_plain(room, floor))
        put(c, icons[kind][..., :3], icons[kind][..., 3] / 255)
    return img


def read(vision, img, board):
    """Прочитать кадр так же, как это делает программа: по кускам."""
    vision.forget()
    vision.column = V.CARD_X
    rects = vision.regions(board, img.shape[1], img.shape[0])
    return vision.read({n: img[b:d, a:c] for n, (a, b, c, d) in rects.items()}, rects, board, img.shape[1])


def _plain(room, floor):
    """Пол комнаты без чужой иконки: берём рамку комнаты, середину — от дороги."""
    tile, mask = room[0].copy(), room[1]
    h, w = mask.shape
    yy, xx = np.mgrid[0:h, 0:w]
    inner = abs(xx - w // 2) / (w / 2) + abs(yy - h // 2) / (h / 2) < .62
    tile[inner] = floor[0][inner]
    return tile, mask
