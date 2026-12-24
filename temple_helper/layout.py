"""Раскладки из гайда: дорога-приманка, дорога под «змею» и готовый храм.

Координаты (x, y): вход = (4, 8), Атзири — за клеткой (4, 0), x растёт к нижнему углу экрана.
"""
from __future__ import annotations

from urllib.parse import parse_qs

from . import rooms as R

ENTRY = (4, 8)
ARCHITECT_SPOT = (5, 3)

# Ссылка «Finished temple layout» из гайда. Можно заменить своей через config.json -> "layout_url".
FINISHED_URL = ("https://sulozor.github.io/#/atziri-temple?t=AjlhOmE6YTphOjIAEioSKhIqYWgAKWlweQASOjEi"
                "EjEAmAAqYQBIInGAAAASOgAAMWl6cGkpYAAAAAAAADESOQAAAAAIQXAAYAAAAAAIAGkyOv75AwYMGAAAAIAA")

# Шаг 2 гайда: дорога вход -> правый край -> дальний левый угол.
SNAKE_ROAD = ([(4, 8), (4, 7), (5, 7), (6, 7), (7, 7)] + [(7, y) for y in range(6, 0, -1)]
              + [(x, 1) for x in range(6, 0, -1)])
# Если начало змеи (Generator у входа) уже стоит на своём месте, дорога обходит его сверху:
# так клетки за Generator остаются свободны и змею можно растить сразу с двух концов.
BYPASS_ROAD = [(4, 8), (4, 7), (4, 6), (5, 6), (6, 6)] + SNAKE_ROAD[5:]
# Шаг 1: та же дорога плюс два отростка, которые заставляют архитектора встать в (5, 3).
LURE_BRANCHES = [(3, 2), (3, 3), (3, 4), (1, 2), (1, 3), (1, 4)]
LURE_ROAD = SNAKE_ROAD + LURE_BRANCHES
# Дороги-приманки слева от входа (фиолетовые на картинке шага 3). Дальше этого угла лишнее не кладём:
# в середине поля оно мешает и архитектору, и будущей змее.
BAIT_ROAD = [(3, 8), (2, 8), (2, 7), (1, 7)]
FODDER_ZONE = [(x, y) for y in (8, 7, 6) for x in (3, 2, 1, 0)] + [(1, 5), (0, 5)]
_ORDER = [R.EMPTY, R.PATH, R.GARRISON, R.TRANSCENDENT, R.LEGION, R.COMMANDER, R.ARMOURY, R.SMITHY,
          R.GENERATOR, R.SPYMASTER, R.SYNTHFLESH, R.SURGEON, R.GOLEM, R.ALCHEMY, R.THAUMATURGE,
          R.CORRUPTION, R.ALTAR, R.REWARD, R.VAULT, R.ARCHITECT, R.SACRIFICE]
_B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"


def decode(url: str) -> R.Grid:
    """Разбирает ссылку планировщика sulozor.github.io в сетку."""
    code = parse_qs(url.split("?", 1)[1])["t"][0] if "?" in url else url
    out, acc, n = [], 0, 0
    for ch in code:
        acc, n = (acc << 6 | _B64.index(ch)) & 0xFFFFFF, n + 6
        if n >= 8:
            n -= 8
            out.append(acc >> n & 255)
    if len(out) < 82:
        raise ValueError("ссылка на раскладку обрезана")
    grid = {}
    for i, b in enumerate(out[1:82]):
        kind = _ORDER[b >> 3 & 31] if (b >> 3 & 31) < len(_ORDER) else R.EMPTY
        if kind != R.EMPTY:
            grid[(i % 9, i // 9)] = kind
    return grid


def chain(plan: R.Grid) -> list:
    """Порядок комнат «змеи» от входа к архитектору."""
    order, seen, cur = [ENTRY], {ENTRY}, ENTRY
    while True:
        nxt = [n for n in R.neighbours(cur) if n not in seen and plan.get(n, R.EMPTY) != R.EMPTY
               and R.connects(plan[cur], plan[n])]
        rooms = [n for n in nxt if plan[n] != R.ARCHITECT]
        if len(rooms) > 1:
            raise ValueError(f"раскладка ветвится в {cur}: нужна одна цепочка")
        if not rooms:
            return order
        cur = rooms[0]
        seen.add(cur)
        order.append(cur)
