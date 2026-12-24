"""Собирает шаблоны (стены поля, рамка карты) из эталонного скриншота. Нужен только разработчику."""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from temple_helper import vision as V  # noqa: E402

img = cv2.imread(str(ROOT / "tests/data/user_1.png"))
board = V.Board(1396.3, 758.5, 65.684)
out = ROOT / "temple_helper/assets"

# Стены: участок от левого угла до нижнего, вместе с нишей входа.
k = V.WALL_U / board.u
x0, x1, y0, y1 = V.WALL_BOX
m = np.float32([[k, 0, -(board.ox + x0 * board.u) * k], [0, k, -(board.oy + y0 * board.u) * k]])
size = (round((x1 - x0) * V.WALL_U), round((y1 - y0) * V.WALL_U))
small = cv2.GaussianBlur(img, (0, 0), 0.45 / k)
walls = cv2.cvtColor(cv2.warpAffine(small, m, size, flags=cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY)
yy, xx = np.mgrid[0:size[1], 0:size[0]].astype(np.float32)
px, py = xx / V.WALL_U + x0, (yy / V.WALL_U + y0) / V.RATIO
a, b = (px + py) / 2, (px - py) / 2
mask = ((b > -1.5) & (b < -.55) & (a > -5.5) & (a < 4)) | ((a > -5.5) & (a < -4.55) & (b > -1.5) & (b < 4)) \
    | ((b > -2.5) & (b < -.55) & (abs(a) < 1.5))
cv2.imwrite(str(out / "walls.png"), walls)
cv2.imwrite(str(out / "walls_mask.png"), mask.astype(np.uint8) * 255)

# Рамка карты: медиана по шести картам, середина вырезана маской.
k = V.CELL_U / board.u
hw, hh = V.CARD_HALF
frames, inner = [], []
for i in range(6):
    cx, cy = 375.5, 193 + 137.1 * i
    m = np.float32([[k, 0, hw - cx * k], [0, k, hh - cy * k]])
    frames.append(cv2.warpAffine(img, m, (2 * hw + 1, 2 * hh + 1), flags=cv2.INTER_AREA))
med = np.median(np.stack(frames), 0).astype(np.uint8)
yy, xx = np.mgrid[-hh:hh + 1, -hw:hw + 1]
d = abs(xx) / (1.10 * V.CELL_U) + abs(yy) / (.955 * V.CELL_U)
cv2.imwrite(str(out / "card_frame.png"), med)
cv2.imwrite(str(out / "card_mask.png"), ((d > .93) & (d < 1.22)).astype(np.uint8) * 255)
r = V.PATH_HALF
path = np.median(np.stack([frames[i] for i in (0, 3, 5)]), 0).astype(np.uint8)
cv2.imwrite(str(out / "card_path.png"), path[hh - r:hh + r + 1, hw - r:hw + r + 1])
