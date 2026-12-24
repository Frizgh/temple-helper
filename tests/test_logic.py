import random
import unittest

from temple_helper import layout as L
from temple_helper import rooms as R
from temple_helper.advisor import Advisor
from temple_helper.tracker import Tracker

P, S, G = R.PATH, R.SMITHY, R.GOLEM
ROAD = {c: P for c in L.SNAKE_ROAD}
ARCH = {L.ARCHITECT_SPOT: R.ARCHITECT}


def cells_of(adv):
    return {m.card: m.cell for m in adv.moves}


class LayoutTest(unittest.TestCase):
    def test_finished_temple_is_one_chain(self):
        plan = L.decode(L.FINISHED_URL)
        order = L.chain(plan)
        self.assertEqual(plan[L.ARCHITECT_SPOT], R.ARCHITECT)
        self.assertEqual(set(order), set(plan) - {L.ARCHITECT_SPOT})
        self.assertIn(L.ARCHITECT_SPOT, R.neighbours(order[-1]))


class AdvisorTest(unittest.TestCase):
    def setUp(self):
        self.a = Advisor()

    def test_step1_builds_lure_road_in_order(self):
        adv = self.a.advise({L.ENTRY: P, (2, 2): R.ARCHITECT}, [P, P, P])
        self.assertEqual(adv.step, 1)
        self.assertEqual([m.cell for m in adv.moves], [(4, 7), (5, 7), (6, 7)])

    def test_route_preview_leads_through_whole_lure_road(self):
        """Доска пользователя: Generator на дороге, архитектор стоит прямо на маршруте."""
        grid = {c: P for c in [(3, 4), (4, 4), (4, 5), (4, 6), (4, 7), (4, 8)]} | {
            (3, 8): R.SURGEON, (2, 4): R.ALCHEMY, (4, 2): R.SPYMASTER, (4, 3): R.LEGION, (5, 7): R.GENERATOR,
            (7, 1): R.ARCHITECT}
        adv = self.a.advise(grid, [P, R.VAULT, R.ARMOURY, G, S, R.VAULT])
        # Generator стоит как в готовом храме: его не трогаем, а клетки змеи за ним дорогой не занимаем
        self.assertNotIn((5, 7), adv.blocked)
        self.assertEqual(adv.route[:3], [(5, 6), (6, 6), (7, 6)])
        self.assertFalse(set(adv.route) & {(5, 8), (6, 7), (6, 8), (7, 8), (8, 8)})
        self.assertEqual(adv.moves[0].cell, adv.route[0])
        self.assertTrue({c for c in L.BYPASS_ROAD + L.LURE_BRANCHES if c not in grid} <= set(adv.route))
        self.assertTrue(all(m.cell[0] <= 3 and m.cell[1] >= 5 for m in adv.moves[1:]))

    def test_snake_grows_from_generator_at_entry(self):
        grid = {L.ENTRY: P, (4, 7): P, (5, 7): R.GENERATOR}
        for kind, cell in ((R.THAUMATURGE, (6, 7)), (R.ALCHEMY, (6, 8)), (R.ARMOURY, (7, 8)), (S, (8, 8)), (G, (8, 7))):
            move = self.a.advise(grid, [R.VAULT, kind]).moves[0]
            self.assertEqual((move.kind, move.cell, move.fodder), (kind, cell, False))
            grid[cell] = kind
        self.assertEqual(self.a.advise(grid, [P]).step, 1)  # край у входа не считается собранной змеёй

    def test_fresh_temple_uses_road_from_guide(self):
        route = self.a.advise({L.ENTRY: P}, [P]).route
        self.assertEqual([L.ENTRY] + route[:len(L.SNAKE_ROAD) - 1], L.SNAKE_ROAD)

    def test_step1_goes_around_blocked_cell(self):
        grid = {L.ENTRY: P, (4, 7): P, (5, 7): P, (6, 7): R.GARRISON}
        adv = self.a.advise(grid, [P, P, P, P])
        self.assertEqual([m.cell for m in adv.moves], [(5, 8), (6, 8), (7, 8), (7, 7)])
        self.assertIn((6, 7), adv.blocked)

    def test_step1_never_blocks_architect_spot(self):
        grid, near = {L.ENTRY: P}, set(R.neighbours(L.ARCHITECT_SPOT)) | {L.ARCHITECT_SPOT}
        for _ in range(12):
            for m in self.a.advise(grid, [P, P, R.ARMOURY, G, S, R.ALCHEMY]).moves:
                self.assertNotIn(m.cell, near)
                grid[m.cell] = m.kind

    def test_step2_starts_from_far_corner(self):
        adv = self.a.advise(ROAD | ARCH, [S, G, S])
        self.assertEqual(adv.step, 2)
        self.assertEqual([m.cell for m in adv.moves], [(1, 0), (0, 0), (2, 0)])

    def test_step2_repairs_road_first_when_snake_is_cut(self):
        grid = ROAD | ARCH | {(0, 0): S, (1, 0): G, (2, 0): S}
        del grid[(7, 4)]
        adv = self.a.advise(grid, [R.SPYMASTER, P])
        self.assertEqual(adv.moves[0].cell, (7, 4))

    def test_step2_does_not_rebuild_used_road(self):
        grid = ROAD | ARCH | {(0, 0): S, (1, 0): G, (2, 0): S, (3, 0): G, (4, 0): S}
        for c in [(1, 1), (2, 1)]:
            del grid[c]
        adv = self.a.advise(grid, [P, P])
        self.assertTrue(all(m.fodder for m in adv.moves))
        self.assertEqual(adv.sacrifice, (3, 1))

    def test_sacrifice_never_cuts_temple_from_entry(self):
        plan = self.a.plan
        grid = {c: k for c, k in plan.items() if c in self.a.outer or c in self.a.start or k == P} | ARCH
        self.assertIsNone(self.a.advise(grid, [P]).sacrifice)
        # без (3, 1) повиснет (2, 1), поэтому жертвовать надо не её
        grid = ROAD | ARCH | {(x, 0): S if x % 2 == 0 else G for x in range(6)}
        self.assertEqual(self.a.advise(grid, []).sacrifice, (1, 1))

    def test_no_building_on_road_torn_from_entry(self):
        adv = self.a.advise(ARCH | {L.ENTRY: P, (1, 1): P}, [G])
        self.assertNotIn((1, 0), [m.cell for m in adv.moves])

    def test_cells_outside_board_are_illegal(self):
        self.assertFalse(R.can_place({L.ENTRY: P}, (4, 9), S))

    def test_road_must_face_existing_road(self):
        grid = {L.ENTRY: P}
        self.assertTrue(R.can_place(grid, (4, 7), "path:LL+UR"))    # выход вниз-влево смотрит на вход
        self.assertFalse(R.can_place(grid, (4, 7), "path:UL+UR"))
        self.assertTrue(R.can_place(grid | {(4, 7): P}, (5, 7), S))  # комнате стена не мешает

    def test_road_card_is_chosen_by_shape(self):
        # из (4, 8) вверх нужен выход LL, дальше вправо — UL
        adv = self.a.advise({L.ENTRY: P}, ["path:UL+LR", "path:UR+LL", P])
        self.assertEqual([(m.card, m.cell) for m in adv.moves], [(1, (4, 7)), (0, (5, 7)), (2, (6, 7))])

    def test_useless_corner_is_not_forced(self):
        adv = self.a.advise({L.ENTRY: P}, ["path:UL+UR"])
        self.assertTrue(all(R.can_place({L.ENTRY: P}, m.cell, m.kind) for m in adv.moves))
        self.assertNotIn((4, 7), [m.cell for m in adv.moves])

    def test_snake_continues_if_architect_leaves(self):
        grid = ROAD | {(2, 2): R.ARCHITECT} | {(x, 0): S if x % 2 == 0 else G for x in range(5)}
        self.assertEqual(self.a.advise(grid, [G]).step, 2)

    def test_unknown_and_reward_cards_are_not_placed(self):
        adv = self.a.advise(ROAD | ARCH, [R.UNKNOWN, R.REWARD, P])
        self.assertEqual([m.card for m in adv.skipped], [0, 1])

    def test_random_games_only_legal_moves(self):
        """200 случайных ходов: ходы легальны, карты не повторяются, приманка не касается змеи."""
        rnd = random.Random(7)
        shapes = [P, "path:UL+LR", "path:UR+LL", "path:UL+UR", "path:LR+LL", "path:UL+UR+LL"]
        kinds = [k for k in R.NAMES if k not in (P, R.EMPTY, R.UNKNOWN, R.ARCHITECT, R.SACRIFICE)]
        for game in range(4):
            grid = {L.ENTRY: P} | (ROAD | ARCH if game % 2 else {(3, 2): R.ARCHITECT})
            if game > 1:
                grid |= {(4, 7): P, (5, 7): R.GENERATOR}
            for _ in range(50):
                adv = self.a.advise(grid, [rnd.choice(shapes if rnd.random() < .5 else kinds)
                                             for _ in range(6)])
                self.assertEqual(sorted([m.card for m in adv.moves] + [m.card for m in adv.skipped]), list(range(6)))
                for m in adv.moves:
                    self.assertTrue(R.can_place(grid, m.cell, m.kind), m)
                    if m.fodder:
                        self.assertLessEqual(m.cell[0], 3, "лишнее — только слева от входа")
                        self.assertGreaterEqual(m.cell[1], 5)
                        for n in R.neighbours(m.cell):
                            if n in self.a.outer or (n in self.a.road and n not in self.a.gate):
                                self.assertFalse(R.connects(R.base(m.kind), grid.get(n, R.EMPTY)), m)
                    grid[m.cell] = R.base(m.kind)
                for c in rnd.sample(sorted(set(grid) - {L.ENTRY, *ARCH}), k=min(5, len(grid) - 2)):
                    grid.pop(c)
                    if rnd.random() < .3:
                        grid[c] = P


class MedalTest(unittest.TestCase):
    HAND = ["m:" + k for k in (R.GENERATOR, R.UNKNOWN, R.UNKNOWN, R.GARRISON, S, G)]

    def setUp(self):
        self.a = Advisor()
        self.road = ROAD | ARCH

    def test_smithy_and_golem_are_saved_for_corner(self):
        adv = self.a.advise(self.road, self.HAND)
        self.assertEqual({m.kind for m in adv.kept if m.why == "для угла"}, {S, G})
        self.assertFalse([m for m in adv.moves if m.kind in (S, G)])

    def test_saved_pair_is_spent_at_corner(self):
        grid = self.road | {c: self.a.plan[c] for c in self.a.outer[:7]}
        adv = self.a.advise(grid, self.HAND)
        self.assertEqual([(m.kind, m.cell, m.medal) for m in adv.moves[:2]], [(G, (7, 0), True), (S, (8, 0), True)])

    def test_spare_smithy_extends_snake_but_card_goes_first(self):
        grid = self.road | {(0, 0): S, (1, 0): G}
        adv = self.a.advise(grid, [S, "m:" + S, "m:" + S])
        self.assertEqual((adv.moves[0].cell, adv.moves[0].medal), ((2, 0), False))

    def test_only_full_panel_spends_one_useless_medal(self):
        grid = self.road
        spent = [m.kind for m in self.a.advise(grid, self.HAND).moves]
        self.assertEqual(len(spent), 1)
        self.assertNotIn(spent[0], (S, G))
        self.assertEqual(self.a.advise(grid, self.HAND[:5]).moves, [])

    def test_spends_what_the_plan_never_needs(self):
        hand = ["m:" + k for k in (R.GENERATOR, S, G, R.GARRISON, R.VAULT, R.ARMOURY)]
        self.assertEqual([m.kind for m in self.a.advise(self.road, hand).moves], [R.VAULT])

    def test_first_step_keeps_all_medals(self):
        self.assertEqual(self.a.advise({L.ENTRY: P, (4, 7): P}, self.HAND).moves, [])

    def test_nothing_is_placed_while_temple_runs(self):
        self.assertEqual(self.a.advise(self.road, [P, S] + self.HAND, active=True).moves, [])


class TrackerTest(unittest.TestCase):
    def setUp(self):
        self.t = Tracker()
        self.cells = {L.ENTRY: P, (4, 7): P, (3, 7): S}
        self.feed(self.cells, [P, S, G])

    def feed(self, cells, cards):
        return any([self.t.update(cells, cards) for _ in range(2)])

    def test_dragging_card_keeps_advice(self):
        self.assertFalse(self.feed(self.cells, [P, G]))
        self.assertEqual(self.t.cards, [P, S, G])

    def test_tooltip_over_board_keeps_advice(self):
        self.assertFalse(self.feed({L.ENTRY: P, (4, 7): P}, [P, S, G]))
        self.assertIn((3, 7), self.t.cells)

    def test_placed_card_updates(self):
        self.assertTrue(self.feed(self.cells | {(5, 7): P}, [S, G]))
        self.assertEqual(self.t.cards, [S, G])

    def test_new_hand_updates(self):
        self.assertTrue(self.feed(self.cells, [P, P, R.ARMOURY]))

    def test_card_hovering_over_cell_is_forgotten(self):
        self.feed(self.cells | {(0, 0): S}, [P, G])       # карта зависла над чужой клеткой
        self.assertTrue(self.feed(self.cells, [P, S, G]))  # вернулась в руку
        self.assertEqual((self.t.cells, self.t.cards), (self.cells, [P, S, G]))

    def test_card_moved_between_cells_leaves_no_trail(self):
        self.feed(self.cells | {(0, 0): S}, [P, G])
        self.assertTrue(self.feed(self.cells | {(1, 0): S}, [P, G]))
        self.assertNotIn((0, 0), self.t.cells)

    def test_new_hand_after_missed_close_trusts_screen(self):
        self.assertTrue(self.feed({L.ENTRY: P, (4, 7): P}, [P, P, R.ARMOURY, R.VAULT, P, S]))
        self.assertNotIn((3, 7), self.t.cells)

    def test_sacrifice_removes_cell(self):
        self.feed(self.cells, [P, S, G, R.SACRIFICE])
        self.assertTrue(self.feed({L.ENTRY: P, (4, 7): P}, [P, S, G]))
        self.assertNotIn((3, 7), self.t.cells)

    def test_long_stable_screen_wins_over_memory(self):
        gone = {L.ENTRY: P, (4, 7): P}
        self.assertFalse(self.feed(gone, [P, S, G]))
        self.assertTrue(any([self.t.update(gone, [P, S, G]) for _ in range(30)]))
        self.assertEqual(self.t.cells, gone)

    def test_ghost_road_is_forgotten_at_once(self):
        """Ложная дорога у Атзири: клетка точно пуста, значит, память ошиблась."""
        t = Tracker()
        for _ in range(2):
            t.update(self.cells | {(4, 0): P}, [P, S])
        self.assertIn((4, 0), t.cells)
        self.assertTrue(any([t.update(self.cells, [P, S], {(4, 0), (5, 0)}) for _ in range(2)]))
        self.assertEqual(t.cells, self.cells)

    def test_reordered_hand_updates(self):
        self.assertTrue(self.feed(self.cells, [G, P, S]))
        self.assertEqual(self.t.cards, [G, P, S])

    def test_single_glitch_frame_ignored(self):
        self.assertFalse(self.t.update(self.cells | {(0, 0): S}, [P, S, G]))
        self.assertNotIn((0, 0), self.t.cells)


if __name__ == "__main__":
    unittest.main()
