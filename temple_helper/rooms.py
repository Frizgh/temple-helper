"""Типы комнат, их названия и правила соединения/размещения.

Правила соединения перенесены из планировщика sulozor.github.io (на него ссылается гайд).
"""
from __future__ import annotations

EMPTY, PATH, UNKNOWN = "empty", "path", "unknown"
ARCHITECT = "architect"
SACRIFICE = "sacrifice_room"

GARRISON = "guardhouse"
TRANSCENDENT = "transcendent_barrack"
LEGION = "legion_barrack"
COMMANDER = "commanders_chamber"
ARMOURY = "armoury"
SMITHY = "bronzeworks"
GENERATOR = "dynamo"
SPYMASTER = "spymasters_study"
SYNTHFLESH = "synthflesh_lab"
SURGEON = "surgeons_ward"
GOLEM = "workshop"
ALCHEMY = "chamber_of_souls"
THAUMATURGE = "thaumaturges_laboratory"
CORRUPTION = "crimson_hall"
ALTAR = "altar_of_sacrifice"
REWARD = "reward_room"
VAULT = "sealed_vault"

# файл иконки -> тип
ICONS = {
    "Garrison": GARRISON, "TranscendentBarracks": TRANSCENDENT, "ViperLegionBarracks": LEGION,
    "Commander": COMMANDER, "Armoury": ARMOURY, "Smithy": SMITHY, "Generator": GENERATOR,
    "ViperSpymaster": SPYMASTER, "Synthflesh": SYNTHFLESH, "FleshSurgeon": SURGEON,
    "GolemWorks": GOLEM, "AlchemyLab": ALCHEMY, "Thaumaturge": THAUMATURGE,
    "Corruption": CORRUPTION, "SacrificialChamber": ALTAR, "RewardCurrency": REWARD,
    "Vault": VAULT, "Architect": ARCHITECT,
}

# тип -> (короткое имя, название карты I тира в игре)
NAMES = {
    PATH: ("Path", "Path"), GARRISON: ("Garrison", "Guardhouse"),
    TRANSCENDENT: ("Transcendent", "Steelflesh Quarters"), LEGION: ("Legion", "Viper's Loyals"),
    COMMANDER: ("Commander", "Commander's Chamber"), ARMOURY: ("Armoury", "Depot"),
    SMITHY: ("Smithy", "Bronzeworks"), GENERATOR: ("Generator", "Dynamo"),
    SPYMASTER: ("Spymaster", "Spymaster's Study"), SYNTHFLESH: ("Synthflesh", "Prosthetic Research"),
    SURGEON: ("Flesh Surgeon", "Surgeon's Ward"), GOLEM: ("Golem Works", "Workshop"),
    ALCHEMY: ("Alchemy Lab", "Chamber of Souls"),
    THAUMATURGE: ("Thaumaturge", "Thaumaturge's Laboratory"),
    CORRUPTION: ("Corruption", "Crimson Hall"), ALTAR: ("Sacrificial Ch.", "Altar of Sacrifice"),
    REWARD: ("Reward", "Reward Room"), VAULT: ("Sealed Vault", "Sealed Vault"),
    ARCHITECT: ("Architect", "Architect's Chamber"), SACRIFICE: ("Sacrifice", "Sacrifice Room"),
    UNKNOWN: ("?", "не распознано"), EMPTY: ("", ""),
}

GARRISONS = frozenset({GARRISON, TRANSCENDENT, LEGION})

_LINKS = {
    GARRISON: {COMMANDER, ARMOURY, SPYMASTER, SYNTHFLESH},
    LEGION: {COMMANDER, ARMOURY, SPYMASTER},
    TRANSCENDENT: {COMMANDER, ARMOURY, SYNTHFLESH},
    COMMANDER: {GARRISON, TRANSCENDENT, LEGION},
    SPYMASTER: {GARRISON, LEGION},
    ARMOURY: {GARRISON, LEGION, TRANSCENDENT, SMITHY, ALCHEMY},
    SMITHY: {ARMOURY, GOLEM},
    GOLEM: {SMITHY},
    GENERATOR: {THAUMATURGE, ALTAR},
    SYNTHFLESH: {GARRISON, TRANSCENDENT, SURGEON},
    SURGEON: {SYNTHFLESH},
    ALCHEMY: {ARMOURY, THAUMATURGE},
    THAUMATURGE: {ALCHEMY, ALTAR, CORRUPTION, GENERATOR},
    CORRUPTION: {THAUMATURGE, ALTAR},
    ALTAR: {THAUMATURGE, CORRUPTION, GENERATOR},
    VAULT: set(),
}


def connects(a: str, b: str) -> bool:
    """Соединятся ли две соседние комнаты."""
    if EMPTY in (a, b):
        return False
    if PATH in (a, b) or ARCHITECT in (a, b) or UNKNOWN in (a, b):
        return True  # неизвестную комнату считаем соединяющейся: так осторожнее
    return b in _LINKS.get(a, ()) or a in _LINKS.get(b, ())


def same_card(card: str, room: str) -> bool:
    """Подходит ли карта для клетки плана (Garrison сам превращается в Legion/Transcendent)."""
    return card == room or (card in GARRISONS and room in GARRISONS)


Grid = dict  # {(x, y): тип}; отсутствие ключа = пусто
SIZE = 9


def neighbours(c):
    x, y = c
    return [(i, j) for i, j in ((x, y - 1), (x + 1, y), (x, y + 1), (x - 1, y))
            if 0 <= i < SIZE and 0 <= j < SIZE]


def reachable(grid: Grid, start, without=None) -> set:
    """Клетки, до которых можно дойти от start. without — представить, что этой клетки нет."""
    seen, todo = {start}, [start]
    while todo:
        c = todo.pop()
        for n in neighbours(c):
            if (n != without and n not in seen and grid.get(n, EMPTY) not in (EMPTY, ARCHITECT)
                    and connects(grid[c], grid[n])):
                seen.add(n)
                todo.append(n)
    return seen


def can_place(grid: Grid, cell, room: str) -> bool:
    """Разрешит ли игра поставить карту в клетку."""
    if not (0 <= cell[0] < SIZE and 0 <= cell[1] < SIZE) or grid.get(cell, EMPTY) != EMPTY:
        return False
    if room in (REWARD, UNKNOWN, ARCHITECT, EMPTY, SACRIFICE):
        return False
    near = [(n, grid.get(n, EMPTY)) for n in neighbours(cell)]
    kinds = {k for _, k in near}
    if PATH in kinds:
        return not (room == ALTAR and ALTAR in grid.values())
    if room in (PATH, GENERATOR, VAULT):
        return False
    if room == ALTAR and ALTAR in grid.values():
        return False
    links = [(n, k) for n, k in near if k not in (EMPTY, UNKNOWN, ARCHITECT) and connects(room, k)]
    if not links:
        return False

    def has_other(n, wanted):
        return any(m != cell and grid.get(m) in wanted for m in neighbours(n))

    # Запрет цепочек A→B→A без дороги рядом: у соседа B уже есть такая же комната A.
    fam = GARRISONS if room in GARRISONS else {room}
    chained = {(GOLEM, SMITHY), (SMITHY, ARMOURY), (ARMOURY, GARRISON), (GARRISON, SYNTHFLESH),
               (SYNTHFLESH, GARRISON), (ALCHEMY, ARMOURY), (THAUMATURGE, CORRUPTION),
               (SPYMASTER, LEGION), (LEGION, SPYMASTER)}
    key = GARRISON if room in (GARRISON, TRANSCENDENT) else room
    for n, k in links:
        nk = GARRISON if k in GARRISONS and (key, GARRISON) in chained else k
        if (key, nk) in chained and has_other(n, fam):
            continue
        return True
    return False
