"""Советчик: по доске и картам решает, что, куда и в каком порядке ставить.

Шаг 1 — дорога-приманка, пока архитектор не встанет в (5, 3).
Шаг 2 — «змея» Smithy/Golem Works по внешнему краю, от дальнего угла к входу.
Шаг 3 — край готов, достраиваем внутреннюю часть до архитектора.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field

from . import layout as L
from . import rooms as R

LOOKAHEAD = 3   # на сколько клеток можно забежать вперёд, если нужной по порядку карты нет
AHEAD = True    # лишние Smithy/Golem ставить заготовкой дальше по краю, а не в приманку
CORNER = 7      # с этой комнаты края начинается угол (8, 0): здесь тратим сбережённые медальоны
STARTED = 4     # столько комнат змеи — уже не возвращаемся к шагу 1, даже если архитектор ушёл
AROUND_ARCHITECT = frozenset(R.neighbours(L.ARCHITECT_SPOT))


@dataclass(frozen=True)
class Move:
    card: int            # индекс карты на экране (сверху вниз)
    kind: str
    cell: tuple | None   # None — не ставить
    why: str
    fodder: bool = False
    medal: bool = False  # это медальон справа, а не карта


@dataclass
class Advice:
    step: int
    title: str
    architect: tuple | None
    architect_ok: bool
    moves: list[Move] = field(default_factory=list)   # в порядке установки
    skipped: list[Move] = field(default_factory=list)
    kept: list[Move] = field(default_factory=list)    # медальоны, которые лучше придержать
    blocked: list[tuple] = field(default_factory=list)      # на пути плана стоит не то
    sacrifice: tuple | None = None                          # какую дорогу снести следующей
    notes: list[str] = field(default_factory=list)
    progress: tuple[int, int] = (0, 0)
    route: list[tuple] = field(default_factory=list)        # вся дорога, которую осталось выложить, по порядку
    ghost: dict = field(default_factory=dict)               # какие комнаты этого шага ещё впереди


class Advisor:
    def __init__(self, layout_url: str = L.FINISHED_URL):
        self.plan = L.decode(layout_url)
        if self.plan.get(L.ENTRY) != R.PATH:
            raise ValueError("в раскладке клетка входа (4, 8) должна быть Path")
        order = L.chain(self.plan)
        self.chain_pos = {c: i for i, c in enumerate(order)}
        far = (0, 0)
        if far not in self.chain_pos:
            raise ValueError("раскладка не проходит через угол (0, 0)")
        cut = self.chain_pos[far]
        rooms = [c for c in order if self.plan[c] != R.PATH]
        outer = [c for c in rooms if self.chain_pos[c] <= cut]
        # Первые комнаты у входа стоят на месте дороги: их ставят в самом конце.
        self.outer = [c for c in reversed(outer) if c not in L.SNAKE_ROAD]
        self.start = [c for c in outer if c in L.SNAKE_ROAD]
        self.inner = [c for c in rooms if self.chain_pos[c] > cut]
        self.inner_set = set(self.inner)
        # Змея от входа вперёд: Generator, Thaumaturge, Alchemy Lab, Armoury, Smithy...
        self.head = self.start + self.outer[::-1]
        self._choose_road({})

    def _choose_road(self, grid):
        """Временная дорога зависит от того, стоит ли уже начало змеи."""
        self.bypass = any(self._built(grid, c) for c in self.start)
        self.road = L.BYPASS_ROAD if self.bypass else L.SNAKE_ROAD
        self.lure = self.road + L.LURE_BRANCHES
        self.road_pos = {c: i for i, c in enumerate(self.road)}
        self.reserved = set(self.lure) | set(self.plan)
        # Дорога у входа остаётся навсегда: к ней лишнее приставлять можно, автор гайда так и делает.
        self.gate = {c for c, k in self.plan.items() if k == R.PATH} | ({(4, 6)} if self.bypass else set())

    # ---------- общее ----------
    def advise(self, cells: R.Grid, cards: list[str], active: bool = False) -> Advice:
        """cards — что можно поставить; медальоны помечены приставкой "m:". active — храм уже запущен."""
        grid = dict(cells)
        grid.setdefault(L.ENTRY, R.PATH)
        self._choose_road(grid)
        arch = next((c for c, k in grid.items() if k == R.ARCHITECT), None)
        ok = arch == L.ARCHITECT_SPOT
        built = sum(self._built(grid, c) for c in self.outer)
        if not ok and self._front(grid) < STARTED:
            step, title = 1, "Шаг 1 из 3: дорога и архитектор"
        elif built < len(self.outer):
            step, title = 2, "Шаг 2 из 3: змея Smithy / Golem Works"
        else:
            step, title = 3, "Шаг 3 из 3: достраиваем до архитектора"
        adv = Advice(step, title, arch, ok, progress=(built, len(self.outer)))

        left, medals = [], []
        for i, kind in enumerate(cards):
            if kind.startswith("m:"):
                medals.append((i, kind[2:]))
            elif kind in (R.UNKNOWN, R.REWARD):
                adv.skipped.append(Move(i, kind, None, "не ставить: награда архитектора или не распознано"))
            elif kind == R.SACRIFICE:
                pass  # это не комната, а жертва: клетку покажет adv.sacrifice
            else:
                left.append((i, kind))
        if active:
            adv.notes.append("Храм запущен. Карты и медальоны ставятся перед следующим запуском")
            adv.route = self._route_ahead(grid, step)
            return adv
        spend = self._usable_medals(grid, step, medals, adv)
        worth = {i: n for n, (i, _) in enumerate(spend)}  # чем меньше, тем не жальче
        left += spend
        is_medal = {i for i, _ in medals}
        # Жадно: каждый раз лучший ход из оставшихся, дальше считаем его уже сделанным.
        while left:
            best = None
            linked = R.reachable(grid, L.ENTRY)
            for i, kind in left:
                for prio, cell, why, fodder in self._options(grid, kind, step):
                    if i in is_medal and not self._worth_medal(kind, prio, fodder, len(medals), step):
                        continue
                    if not any(n in linked and R.connects(R.base(kind), grid[n]) and R.faces(kind, cell, n)
                               for n in R.neighbours(cell)):
                        continue  # опора оторвана от входа: сначала чиним дорогу
                    # перекрёсток встанет куда угодно, поэтому сначала тратим дороги с меньшим числом выходов
                    key = (prio[0], i in is_medal, worth.get(i, 0), prio, len(R.exits(kind)) if R.base(kind) == R.PATH else 0, i)
                    if best is None or key < best[0]:
                        best = (key, Move(i, kind, cell, why, fodder, i in is_medal))
            if best is None:
                break
            move = best[1]
            adv.moves.append(move)
            grid[move.cell] = R.base(move.kind)
            left = [(i, k) for i, k in left if i != move.card]
            if move.medal and move.fodder:  # ради свободного места хватит одного
                adv.kept += [Move(i, k, None, "пригодится", medal=True) for i, k in left if i in is_medal]
                left = [(i, k) for i, k in left if i not in is_medal]
        adv.kept += [Move(i, k, None, "пригодится", medal=True) for i, k in left if i in is_medal]
        adv.kept.sort(key=lambda m: m.card)
        left = [(i, k) for i, k in left if i not in is_medal]
        adv.skipped += [Move(i, k, None, "эта форма дороги сейчас никуда не подходит" if R.base(k) == R.PATH
                             else "не нужна сейчас, слева места нет") for i, k in left]
        adv.skipped.sort(key=lambda m: m.card)
        if not adv.moves:
            adv.notes.append("Ставить больше нечего — запускай храм")

        adv.route = self._route_ahead(dict(cells) | {L.ENTRY: R.PATH}, step)
        ahead = {1: self.outer, 2: self.outer, 3: self.inner + self.start}[step]
        adv.ghost = {c: self.plan[c] for c in ahead if not self._built(cells, c)}
        self._diagnose(adv, dict(cells) | {L.ENTRY: R.PATH}, cards)
        return adv

    # ---------- медальоны ----------
    def _usable_medals(self, grid, step, medals, adv):
        """Какие медальоны можно тратить сейчас. По одному Smithy и Golem Works гайд велит беречь для угла."""
        near_corner = self._front(grid) >= CORNER
        out, saved = [], set()
        for i, kind in medals:
            if kind not in R.NAMES or kind in (R.UNKNOWN, R.REWARD, R.ARCHITECT):
                continue  # усиление, замок и прочее советчик не трогает
            if kind in (R.SMITHY, R.GOLEM):
                if step == 1:
                    adv.kept.append(Move(i, kind, None, "для змеи", medal=True))
                    continue
                if not near_corner and kind not in saved:
                    saved.add(kind)
                    adv.kept.append(Move(i, kind, None, "для угла", medal=True))
                    continue
            out.append((i, kind))
        # когда придётся чем-то жертвовать, первым идёт то, что реже нужно в готовом храме
        need = list(self.plan.values())
        return sorted(out, key=lambda m: sum(R.same_card(m[1], k) for k in need))

    @staticmethod
    def _worth_medal(kind, prio, fodder, count, step) -> bool:
        """Медальон ценнее карты: тратим на змею, а в приманку — только если все шесть мест заняты."""
        if fodder:
            return step > 1 and count >= 6 and kind not in (R.SMITHY, R.GOLEM)
        return prio[0] != 4  # заготовки впереди медальонов не стоят

    def _built(self, grid, cell) -> bool:
        return R.same_card(grid.get(cell, R.EMPTY), self.plan[cell])

    def _right(self, grid, cell) -> bool:
        """Комната стоит там же, где в готовом храме."""
        return cell in self.plan and self._built(grid, cell)

    def _options(self, grid, kind, step):
        """Варианты (приоритет, клетка, пояснение, приманка?) для одной карты; меньше — важнее."""
        road = R.base(kind) == R.PATH
        if step == 1:
            if road:
                c = self._next_road(grid, self.lure, kind)
                if c:
                    yield (1, 0), c, ("хвост для архитектора" if c in L.LURE_BRANCHES else "основная дорога")\
                        if c in self.lure else self._around(grid), False
            else:
                yield from self._from_entry(grid, kind)
        else:
            if road:
                c = self._next_road(grid, self._needed_road(grid), kind)
                if c:
                    yield (1, 0), c, "основная дорога" if c in self.road_pos else self._around(grid), False
            else:
                yield from self._from_entry(grid, kind)
                yield from self._snake(grid, kind)
        yield from self._fodder(grid, kind)

    # ---------- змея ----------
    def _front(self, grid) -> int:
        """Сколько клеток края от дальнего угла уже освоено (мелкие дырки не считаются концом)."""
        front = 0
        for i, c in enumerate(self.outer):
            if i > front + LOOKAHEAD:
                break
            if self._built(grid, c):
                front = i + 1
        return front

    def _gap(self, grid) -> int:
        """Первая дырка, за которой к дальнему углу есть построенный кусок (ему нужна дорога)."""
        done = [self._built(grid, c) for c in self.outer]
        if all(done):
            return len(done)
        front = self._front(grid)  # куски, растущие от входа, сюда не относятся
        return next((i for i in range(1, front + 1) if done[i - 1] and not done[i]), 0)

    def _from_entry(self, grid, kind):
        """Продолжить змею от входа, если её начало уже стоит правильно."""
        if not self.bypass:
            return
        run = next((i for i, c in enumerate(self.head) if not self._built(grid, c)), len(self.head))
        if run < len(self.head):
            c = self.head[run]
            if (R.same_card(kind, self.plan[c]) and R.can_place(grid, c, kind)
                    and self._clean(grid, c, kind, True)):
                yield (0, 50), c, "змея от входа, на своё место", False

    def _snake(self, grid, kind):
        gap, front = self._gap(grid), self._front(grid)
        for i, c in enumerate(self.outer[:front + LOOKAHEAD]):
            if self._built(grid, c):
                continue
            if R.same_card(kind, self.plan[c]) and R.can_place(grid, c, kind) and self._clean(grid, c, kind, True):
                yield (0, i), c, f"змея, комната {i + 1} из {len(self.outer)}", False
                break
        if AHEAD:
            for i, c in enumerate(self.outer[front + LOOKAHEAD:], front + LOOKAHEAD):
                if (R.same_card(kind, self.plan[c]) and R.can_place(grid, c, kind)
                        and self._clean(grid, c, kind, True)):
                    yield (4, i), c, "змея, заготовка впереди", False
                    break
        # Внутренняя часть растёт от дальнего угла, у входа — навстречу от края; только впритык к готовой.
        if gap > 1:
            for i, c in enumerate(self.inner):
                if self._built(grid, c):
                    continue
                if (R.same_card(kind, self.plan[c]) and R.can_place(grid, c, kind)
                        and self._clean(grid, c, kind, False)):
                    yield (2, i), c, "внутренняя часть змеи", False
                break
        if gap == len(self.outer):
            for i, c in enumerate(reversed(self.start)):
                if self._built(grid, c):
                    continue
                if (R.same_card(kind, self.plan[c]) and R.can_place(grid, c, kind)
                        and self._clean(grid, c, kind, True)):
                    yield (3, i), c, "начало змеи у входа", False
                break

    def _clean(self, grid, cell, kind, road_ok) -> bool:
        """Новая комната должна соединиться только с соседями по цепочке (и с дорогой, где это нужно)."""
        pos = self.chain_pos[cell]
        for n in R.neighbours(cell):
            k = grid.get(n, R.EMPTY)
            if not R.connects(kind, k):
                continue
            if abs(self.chain_pos.get(n, -9) - pos) == 1 and (k == R.PATH or self._built(grid, n)):
                continue
            if road_ok and k == R.PATH and n in self.road_pos:
                continue
            if k == R.ARCHITECT and pos == len(self.chain_pos) - 1:
                continue
            return False
        return True

    # ---------- дорога ----------
    def _needed_road(self, grid) -> list:
        """Часть дороги, без которой построенный кусок змеи останется без связи со входом."""
        gap = self._gap(grid)
        if gap == len(self.outer):
            # Концовка: держим связь со входом, пока на её место не встали первые комнаты.
            return [] if self.bypass else self.road[:4]
        if gap == 0:
            return self.road
        for c in self.outer[gap - 1:]:
            touch = [self.road_pos[n] for n in R.neighbours(c) if n in self.road_pos]
            if touch:
                return self.road[:max(touch) + 1]
        return []

    def _spare_road(self, grid):
        """Самая дальняя ненужная дорога, после удаления которой ничего не повиснет."""
        need = len(self._needed_road(grid))
        linked = R.reachable(grid, L.ENTRY)
        for c in reversed(self.road[need:]):
            if grid.get(c) != R.PATH or self.plan.get(c) == R.PATH or c not in linked:
                continue
            if len(R.reachable(grid, L.ENTRY, without=c)) == len(linked) - 1:
                return c
        return None

    @staticmethod
    def _network(grid) -> set:
        """Дороги, связанные со входом через дороги."""
        seen, todo = {L.ENTRY}, [L.ENTRY]
        while todo:
            for n in R.neighbours(todo.pop()):
                if n not in seen and grid.get(n) == R.PATH:
                    seen.add(n)
                    todo.append(n)
        return seen

    def _around(self, grid) -> str:
        block = next((grid[c] for c in self.road if grid.get(c, R.PATH) not in (R.PATH, R.ARCHITECT)), None)
        return f"дорога в обход {R.NAMES[block][0]}" if block else "дорога в обход"

    def _route_ahead(self, grid, step) -> list:
        """Вся оставшаяся дорога шага, как если бы карт-перекрёстков было сколько угодно."""
        grid, out = dict(grid), []
        while len(out) < 40:
            c = self._next_road(grid, self.lure if step == 1 else self._needed_road(grid), R.PATH)
            if c is None:
                break
            grid[c] = R.PATH
            out.append(c)
        return out

    def _next_road(self, grid, wanted, kind):
        """Клетка, куда положить эту дорогу, чтобы приблизиться к плану; занятые клетки обходим."""
        net, first = self._network(grid), True
        for goal in wanted:
            if goal in net or grid.get(goal, R.EMPTY) not in (R.EMPTY, R.PATH):
                continue  # уже есть или занята комнатой — идём к следующей
            step, cost = self._route(grid, net, goal, kind)
            # Обход оправдан только ради ближайшей недостающей клетки и только если иначе не пройти.
            # К дальним клеткам напрямик не срезаем: дорога должна идти по плану.
            if step and (step in wanted if not first else cost <= self._route(grid, net, goal, R.PATH)[1]):
                return step
            first = first and not self._route(grid, net, goal, R.PATH)[0]
        return None

    def _route(self, grid, net, goal, kind):
        """Дешёвый путь от сети дорог к goal: первая пустая клетка (под форму kind) и цена."""
        heap = [(0, c, None) for c in sorted(net)]
        done = set()
        while heap:
            cost, c, first = heapq.heappop(heap)
            if c in done:
                continue
            done.add(c)
            if c == goal:
                return first, cost
            for n in R.neighbours(c):
                k = grid.get(n, R.EMPTY)
                if n in done or k not in (R.EMPTY, R.PATH) or n == L.ARCHITECT_SPOT:
                    continue
                if k == R.EMPTY and n in AROUND_ARCHITECT:
                    continue  # рядом с архитектором должно быть пусто
                if k == R.EMPTY and first is None and not R.faces(kind, n, c):
                    continue  # первая дорога обязана смотреть выходом назад, на уже стоящую
                # обход лучше вести понизу у входа: эти клетки змее понадобятся последними
                price = (0 if k == R.PATH else 1 if n in self.road_pos else 2 if n[1] == 8 and not self.bypass
                         else 6 if n[0] == 8 or n[1] == 0 else 5)
                heapq.heappush(heap, (cost + price, n, first or (n if k == R.EMPTY else None)))
        return None, 0

    # ---------- приманка ----------
    def _fodder(self, grid, kind):
        """Слева от входа, не соединяясь со змеёй и её дорогой."""
        shape, kind = kind, R.base(kind)
        best = None
        for i, c in enumerate(L.FODDER_ZONE):
            if not R.can_place(grid, c, shape):
                continue
            links, bad = 0, int(c in self.inner_set)
            for n in R.neighbours(c):
                k = grid.get(n, R.EMPTY)
                if n not in self.gate and n in self.reserved:
                    if n in self.inner_set and k != R.EMPTY and not self._attached(grid, n):
                        pass  # сосед — такая же временная приманка
                    elif R.connects(kind, k if k != R.EMPTY else self.plan.get(n, R.PATH)):
                        # с пустой клеткой внутренней части можно соседствовать временно: до неё далеко
                        bad = max(bad, 1 if k == R.EMPTY and n in self.inner_set else 2)
                links += R.connects(kind, k)
            if bad == 2:
                continue
            if kind == R.PATH:
                opens = sum(grid.get(n, R.EMPTY) == R.EMPTY and n in L.FODDER_ZONE
                            and not any(grid.get(m) == R.PATH for m in R.neighbours(n))
                            for n in R.neighbours(c))
                # дорога, открывающая новые места, — раньше комнат; тупиковая — после них
                rank = (bad, 0 if opens else 2, L.BAIT_ROAD.index(c) if c in L.BAIT_ROAD else 9, i)
            else:
                rank = (bad, 1, (c in L.BAIT_ROAD) * 2 + (links != 1), i)
            if best is None or rank < best[0]:
                best = (rank, c)
        if best:
            why = "лишнее, влево от входа"
            yield (8, *map(int, best[0])), best[1], why, True

    def _attached(self, grid, cell) -> bool:
        """Клетка внутренней части уже настоящая: цепочка до неё от дальнего угла собрана."""
        return all(self._built(grid, c) for c in self.inner[:self.inner.index(cell) + 1])

    # ---------- пояснения ----------
    def _diagnose(self, adv: Advice, grid, cards):
        if adv.step == 1:
            for c in self.lure:
                if grid.get(c, R.EMPTY) not in (R.EMPTY, R.PATH, R.ARCHITECT) and not self._right(grid, c):
                    adv.blocked.append(c)
            adv.blocked += sorted(c for c in AROUND_ARCHITECT if c in grid and grid[c] != R.ARCHITECT
                                  and not self._right(grid, c))
            if all(grid.get(c) in (R.PATH, R.ARCHITECT) for c in self.lure):
                adv.notes.append("Дорога готова: проходи храм, пока архитектор не встанет в отмеченную клетку")
            if adv.architect is None:
                adv.notes.append("Архитектора на поле не видно")
            if adv.route:
                adv.notes.append(f"Осталось дороги: {len(adv.route)}")
        else:
            gap, front = self._gap(grid), self._front(grid)
            if not adv.architect_ok:
                adv.notes.append("Архитектор не в клетке (5, 3), но змея уже начата — продолжаем её")
            for c in self.outer + (self.inner if adv.step == 3 else []):
                k = grid.get(c, R.EMPTY)
                if k in (R.EMPTY, R.ARCHITECT) or self._built(grid, c):
                    continue
                if k == R.PATH and c in self.road_pos:
                    continue  # дорога шага 2 ещё нужна или исчезнет сама
                adv.blocked.append(c)
            if gap:
                adv.sacrifice = self._spare_road(grid)
            missing = [i for i, c in enumerate(self.outer) if not self._built(grid, c)]
            if missing:
                nxt = self.outer[next((i for i in missing if i >= min(gap, front)), missing[0])]
                adv.notes.append(f"Дальше по порядку нужна {R.NAMES[self.plan[nxt]][1]}")
                if nxt in ((7, 0), (8, 0), (8, 1)):
                    adv.notes.append("Угол — самое трудное место: ставь Smithy и Golem Works вместе, для этого и берегли медальоны")
            else:
                adv.notes.append("Край готов. Концовку сверяй с видео из гайда, чтобы не сломать храм")
        if R.SACRIFICE in cards or R.ALTAR in grid.values():
            if adv.sacrifice:
                adv.notes.append("Sacrificial Chamber: жертвуй отмеченную дорогу")
        if adv.blocked:
            adv.notes.append("Клетки с крестом заняты не тем: их должна снести дестабилизация")
