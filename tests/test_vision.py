import random
import unittest

import cv2
import numpy as np

from temple_helper import rooms as R
from temple_helper import vision as V
from tests import scenes as S

P = R.PATH
USER_CELLS = {(4, 8): P, (3, 8): P, (5, 8): P, (4, 7): P, (5, 7): P, (4, 6): P, (4, 5): P, (4, 4): P,
              (3, 7): R.CORRUPTION, (6, 7): R.GARRISON, (4, 3): R.GARRISON}
S_, G = R.SMITHY, R.GOLEM
GUIDE_CELLS = {
    **{(x, 0): S_ if x % 2 == 0 else G for x in range(1, 9)}, **{(8, y): S_ if y % 2 == 0 else G for y in range(1, 6)},
    (0, 1): R.ARMOURY, (1, 1): S_, (4, 1): R.ARMOURY, (1, 2): R.ARMOURY, (1, 3): R.LEGION, (5, 3): R.ARCHITECT,
    (1, 4): R.SPYMASTER, (2, 4): R.LEGION, (2, 5): R.ARMOURY, (2, 6): R.COMMANDER, (5, 6): R.SYNTHFLESH,
    (3, 7): R.VAULT, (7, 8): R.ARMOURY,
    **{c: P for c in [(7, 5), (1, 6), (4, 6), (7, 6), (0, 7), (1, 7), (4, 7), (5, 7), (6, 7), (7, 7),
                      (0, 8), (1, 8), (2, 8), (3, 8), (4, 8)]}}


class RealScreens(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v = V.Vision()

    def test_user_screen(self):
        b = self.v.locate(S.USER)
        self.assertIsNotNone(b)
        r = S.read(self.v, S.USER, b)
        self.assertEqual(r.cells, USER_CELLS)
        self.assertEqual([c.kind for c in r.cards if not c.medal], [P, R.ARMOURY, R.SYNTHFLESH, P, R.SMITHY, P])

    def test_guide_screen(self):
        b = self.v.locate(S.GUIDE)
        self.assertIsNotNone(b)
        self.assertEqual(S.read(self.v, S.GUIDE, b).cells, GUIDE_CELLS)

    def test_user_screen_with_path_corners(self):
        """Живой экран: дороги-углы, архитектор не на месте, линия питания поверх дороги."""
        img = cv2.imread(str(S.DATA / "user_2.png"))
        b = self.v.locate(img)
        r = S.read(self.v, img, b)
        self.assertEqual(r.cells, {
            **{c: P for c in [(3, 4), (4, 4), (4, 5), (4, 6), (4, 7), (4, 8)]}, (3, 8): R.SURGEON, (5, 7): R.GENERATOR,
            (4, 1): R.LEGION, (4, 2): R.SPYMASTER, (4, 3): R.LEGION, (5, 4): R.ALCHEMY, (7, 1): R.ARCHITECT})
        self.assertEqual([c.kind for c in r.cards if not c.medal], [R.VAULT, R.ALCHEMY, "path:UL+LL", "path:UL+UR", R.VAULT, P])

    def test_full_screen_with_medallions(self):
        """Настоящий экран 3440x1440: поле найдено без перебора, медальоны прочитаны, храм запущен."""
        img = cv2.imread(str(S.DATA / "user_3.png"))
        guess = V.expected(img.shape[1], img.shape[0])
        self.assertGreater(self.v.probe(img, guess, (0, 0)), .8)
        b = self.v.settle(img, guess)
        self.assertLess(abs(b.ox - guess.ox) + abs(b.oy - guess.oy), 3)
        r = S.read(self.v, img, b)
        self.assertTrue(r.active)
        self.assertEqual([c.key for c in r.cards], ["m:" + k for k in (
            R.GENERATOR, R.UNKNOWN, R.UNKNOWN, R.GARRISON, R.SMITHY, R.GOLEM)])
        self.assertEqual(r.cells[(2, 4)], R.ALCHEMY)
        self.assertEqual({r.cells[(3, y)] for y in (5, 6, 7)}, {R.VAULT})

    def test_empty_cells_are_recognised_for_sure(self):
        for img in (S.USER, S.GUIDE, cv2.imread(str(S.DATA / "user_2.png")), cv2.imread(str(S.DATA / "user_3.png"))):
            r = S.read(self.v, img, self.v.locate(img))
            self.assertFalse(r.clear & set(r.cells))
            seen = {c for c in ((x, y) for x in range(8) for y in range(3, 9)) if c not in r.cells}
            self.assertGreater(len(r.clear & seen), .85 * len(seen))

    def test_probe_ignores_other_screens(self):
        guess = V.expected(1920, 1080)
        noise = np.random.default_rng(2).integers(0, 255, (1080, 1920, 3), dtype=np.uint8)
        user = cv2.resize(S.USER, (1920, 1080))
        for img in (noise, np.zeros_like(noise), user):
            self.assertLess(self.v.probe(img, guess, (0, 0)), V.PROBE_MIN * .8)

    def test_no_board_no_detection(self):
        noise = np.random.default_rng(1).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
        for img in (S.USER[:, :900], noise, np.zeros((720, 1280, 3), np.uint8)):
            self.assertIsNone(self.v.locate(img))


    def test_sacrifice_card(self):
        card = cv2.imread(str(S.DATA / "sacrifice_card.png"))
        self.assertEqual(self.v._classify_card(cv2.resize(card, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))[0],
                         R.SACRIFICE)


class AnyResolution(unittest.TestCase):
    """Все 18 иконок на поле и на картах при разных разрешениях, яркости и шуме."""

    @classmethod
    def setUpClass(cls):
        cls.v = V.Vision()

    def check(self, size, u, gain=1.0, noise=0, seed=0):
        rnd = random.Random(seed)
        kinds = list(R.ICONS.values())
        free = [(x, y) for x in range(9) for y in range(9) if (x, y) != (4, 8)]
        rnd.shuffle(free)
        cells = {(4, 8): P, **{c: k for c, k in zip(free, kinds + [P] * 12)}}
        cards = [P] + rnd.sample([k for k in kinds if k != R.ARCHITECT], 5)
        medals = rnd.sample([k for k in kinds if k not in (R.ARCHITECT, R.REWARD)], 5)
        img = S.full_screen(cells, cards, size, u, medals).astype(np.float32) * gain
        img += np.random.default_rng(seed).normal(0, noise, img.shape)
        img = np.clip(img, 0, 255).astype(np.uint8)
        b = self.v.locate(img)
        self.assertIsNotNone(b, f"{size} u={u}: поле не найдено")
        self.assertAlmostEqual(b.u, u, delta=u * .01)
        r = S.read(self.v, img, b)
        self.assertEqual(r.cells, cells)
        self.assertEqual([c.kind for c in r.cards if not c.medal], cards)
        self.assertEqual([c.kind for c in r.cards if c.medal], medals)
        guess = V.expected(*size)
        if abs(guess.u - u) < .5:  # обычный экран: перебор не нужен, поле там, где ждём
            self.assertGreater(self.v.probe(img, guess, (0, 0)), V.PROBE_MIN)
            exact = self.v.settle(img, guess)
            self.assertLess(abs(exact.ox - b.ox) + abs(exact.oy - b.oy), 2)

    def test_720p(self):
        self.check((1280, 720), 34.55)

    def test_1080p(self):
        self.check((1920, 1080), 51.8, seed=1)

    def test_1440p_bright_noisy(self):
        self.check((2560, 1440), 69.1, gain=1.25, noise=3, seed=2)

    def test_ultrawide_dark(self):
        self.check((3440, 1440), 66, gain=.75, seed=3)

    def test_4k(self):
        self.check((3840, 2160), 103.6, seed=4)


if __name__ == "__main__":
    unittest.main()
