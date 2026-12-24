"""Живой цикл целиком с подставным экраном: поток, сигналы, рисование, закрытие храма."""
import os
import time
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from temple_helper import app as A
from temple_helper import layout as L
from temple_helper import rooms as R
from temple_helper import vision as V
from tests import scenes as S


class FakeGrabber:
    frame = np.zeros((1080, 1920, 3), np.uint8)

    def rect(self):
        h, w = self.frame.shape[:2]
        return 0, 0, w, h

    def grab(self, rect):
        x, y, w, h = rect
        return self.frame[y:y + h, x:x + w]


class PipelineTest(unittest.TestCase):
    def test_change_in_far_corner_is_noticed(self):
        """Клетка (8, 0) — самая правая: раньше она выпадала из области слежения."""
        grid = {c: R.PATH for c in L.SNAKE_ROAD} | {L.ARCHITECT_SPOT: R.ARCHITECT, (7, 0): R.GOLEM}
        pipe, size = A.Pipeline(), (1920, 1080)
        for cells, hand in ((grid, [R.SMITHY, R.PATH]), (grid | {(8, 0): R.SMITHY}, [R.SMITHY, R.PATH])):
            frame = S.full_screen(cells, hand)
            for _ in range(5):
                rects = pipe.plan(size)
                pipe.feed(A.cut(frame, rects), rects, size)
        self.assertEqual(pipe.tracker.cells.get((8, 0)), R.SMITHY)


    def test_hints_survive_placing_whole_hand(self):
        """Карту тащат, ставят, кнопка внизу краснеет, колода сдвигается: подсказки не пропадают."""
        size = (1920, 1080)
        board = {c: R.PATH for c in L.SNAKE_ROAD[:3]} | {(7, 1): R.ARCHITECT}
        hand, medals = [R.PATH, R.VAULT, R.GOLEM, R.ARMOURY], [R.SMITHY, R.GOLEM]
        pipe = A.Pipeline()

        def show(cells, cards, red, shift=0, times=3):
            img = S.full_screen(cells, cards, size, None, medals)
            b = V.expected(*size)
            if red:
                x0, y0, x1, y1 = V.Vision.regions(b, *size)["button"]
                img[y0:y1, x0:x1] = (17, 17, 69)
            if shift:
                w, y0, y1 = int(9 * b.u), int(b.oy - 10 * b.u), int(b.oy + 6 * b.u)
                deck = img[y0:y1 - shift, :w].copy()
                img[y0:y1, :w] = 0
                img[y0 + shift:y1, :w] = deck
            for _ in range(times):
                rects = pipe.plan(size)
                scene = pipe.feed(A.cut(img, rects), rects, size)
            return scene

        scene, placed = show(board, hand, False, times=5), 0
        while any(not m.medal for m in scene.advice.moves):
            move = next(m for m in scene.advice.moves if not m.medal)
            rest = hand[:move.card] + hand[move.card + 1:]
            dragging = show(board, rest, placed > 0)          # карта под курсором, на поле пока ничего
            self.assertEqual(dragging.advice.moves, scene.advice.moves)
            board = board | {move.cell: R.base(move.kind)}
            hand, placed = rest, placed + 1
            scene = show(board, hand, True, shift=20 * placed)
            self.assertIsNotNone(scene)
            self.assertFalse(any("запущен" in n for n in scene.advice.notes), scene.advice.notes)
            self.assertEqual(sum(not m.medal for m in scene.advice.moves + scene.advice.skipped), len(hand))
        self.assertGreaterEqual(placed, 3)
        self.assertTrue(any("запускай храм" in n for n in scene.advice.notes))

    def test_running_temple_shows_no_moves(self):
        """Храм запущен: кнопка красная, карт на руках не было."""
        size, pipe = (1920, 1080), A.Pipeline()
        img = S.full_screen({c: R.PATH for c in L.SNAKE_ROAD}, [], size, None, [R.SMITHY])
        x0, y0, x1, y1 = V.Vision.regions(V.expected(*size), *size)["button"]
        img[y0:y1, x0:x1] = (17, 17, 69)
        for _ in range(8):
            rects = pipe.plan(size)
            scene = pipe.feed(A.cut(img, rects), rects, size)
        self.assertEqual(scene.advice.moves, [])
        self.assertTrue(any("запущен" in n for n in scene.advice.notes))


class AppTest(unittest.TestCase):
    def wait(self, cond, sec=12):
        end = time.time() + sec
        while time.time() < end:
            self.qt.processEvents()
            if cond():
                return True
            time.sleep(.01)
        return False

    def test_full_cycle(self):
        self.qt = A.QApplication.instance() or A.QApplication([])
        grid = {c: R.PATH for c in L.SNAKE_ROAD} | {L.ARCHITECT_SPOT: R.ARCHITECT}
        FakeGrabber.frame = S.full_screen(grid, [R.GOLEM, R.PATH, R.SMITHY])
        with mock.patch.object(A.capture, "Grabber", FakeGrabber), mock.patch.object(A, "load_config", dict), \
                mock.patch.object(A.CONFIG.__class__, "write_text"):
            ctl = A.Controller(self.qt)
            try:
                self.assertTrue(self.wait(lambda: ctl.window.scene), "подсказка не появилась")
                moves = ctl.window.scene.advice.moves
                self.assertEqual([m.cell for m in moves[:2]], [(1, 0), (0, 0)])
                img = ctl.window.grab().toImage()
                x, y = ctl.window.scene.board.diamond((1, 0), .88)[1]
                near = {img.pixelColor(int(x) + dx, int(y)).name() for dx in range(-6, 3)}
                self.assertIn("#3dff6e", near, "клетка первого хода не зелёная")
                # поставили Golem Works — совет пересчитан
                FakeGrabber.frame = S.full_screen(grid | {(1, 0): R.GOLEM}, [R.PATH, R.SMITHY])
                self.assertTrue(self.wait(lambda: ctl.window.scene and ctl.window.scene.advice.progress[0] == 1))
                self.assertEqual(ctl.window.scene.advice.moves[0].cell, (0, 0))
                # закрыли экран храма — подсказки исчезли
                FakeGrabber.frame = np.zeros((1080, 1920, 3), np.uint8)
                self.assertTrue(self.wait(lambda: ctl.window.scene is None), "подсказка не исчезла")
                # запасной режим: подсказки попадают в снимок, поэтому читать можно только спрятанное окно
                ctl.worker.blink = True
                real = FakeGrabber.grab

                def grab(me, rect):
                    img = real(me, rect)
                    if ctl.window.isVisible() and not ctl.window.veiled and rect[0] < 420:
                        img = img.copy()
                        img[:, :420] = 90  # «подсказки» закрыли карты
                    return img

                with mock.patch.object(FakeGrabber, "grab", grab):
                    FakeGrabber.frame = S.full_screen(grid, [R.GOLEM, R.PATH, R.SMITHY])
                    self.assertTrue(self.wait(lambda: ctl.window.scene and len(ctl.window.scene.advice.moves) == 3))
                    self.assertFalse(self.wait(lambda: len(ctl.window.scene.advice.moves) != 3, 3), "подсказка скачет")
                    FakeGrabber.frame = S.full_screen(grid | {(1, 0): R.GOLEM}, [R.PATH, R.SMITHY])
                    self.assertTrue(self.wait(lambda: ctl.window.scene.advice.progress[0] == 1))
                    self.assertEqual(len(ctl.window.scene.advice.moves), 2)
                # отдельное окно показывает ту же сцену
                ctl.show_mirror(True)
                self.assertTrue(self.wait(lambda: ctl.mirror.scene is not None), "отдельное окно пустое")
                self.assertGreater(ctl.mirror.grab().toImage().pixelColor(700, 200).value(), 0)
            finally:
                ctl.stop()
            self.assertTrue(ctl.worker.isFinished())


if __name__ == "__main__":
    unittest.main()
