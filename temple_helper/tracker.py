"""Сглаживание: подсказка не прыгает, пока тащишь карту или поле закрыто всплывающим окном."""
from __future__ import annotations

from collections import Counter

from . import rooms as R


class Tracker:
    def __init__(self, confirm: int = 2, resync: int = 24):
        self.confirm = confirm
        self.resync = resync  # столько одинаковых кадров подряд (~8 с) — верим экрану, а не памяти
        self.reset()

    def reset(self):
        self.cells: R.Grid | None = None
        self.cards: list[str] = []
        self.base: set = set()  # что стояло на поле, когда выдали карты
        self._pending, self._seen = None, 0

    def update(self, cells: R.Grid, cards: list[str], clear=frozenset()) -> bool:
        """Принимает новый кадр. True — если надо пересчитать совет.

        clear — клетки, про которые точно видно, что они пусты: в отличие от закрытых окном, их забываем сразу.
        """
        ghosts = frozenset(clear) & set(self.cells or ())
        snap = (tuple(sorted(cells.items())), tuple(cards), ghosts)
        if snap == self._pending:
            self._seen += 1
        else:
            self._pending, self._seen = snap, 1
        if self._seen == self.resync and self.cells is not None and snap[:2] != (
                tuple(sorted(self.cells.items())), tuple(self.cards)):
            self._accept(cells, cards)
            return True
        if self._seen != self.confirm:
            return False
        if self.cells is None:
            self._accept(cells, cards)
            return True
        return self._merge(cells, cards, ghosts)

    def _merge(self, cells, cards, ghosts) -> bool:
        new_cards = Counter(cards) - Counter(self.cards)
        used_cards = Counter(self.cards) - Counter(cards)
        if new_cards.total() >= 3:  # новая раздача: верим кадру целиком
            self._accept(cells, cards)
            return True
        gained = {c: k for c, k in cells.items() if self.cells.get(c) != k
                  and (k != R.UNKNOWN or (used_cards and c not in self.cells))}
        lost = {c for c in self.cells if c not in cells}
        # Поставленное за эту раздачу может оказаться картой, зависшей под курсором: такое не держим.
        # А то, что стояло с самого начала, просто так не исчезает — значит, его что-то закрыло.
        gone = (lost - self.base) | (lost & ghosts)
        if used_cards[R.SACRIFICE] and len(lost) == 1:
            gone = lost
        reordered = not used_cards and not new_cards and list(cards) != self.cards
        if not gained and not new_cards and not gone and not reordered:
            return False  # карту тащат или открыта подсказка игры
        merged = {c: k for c, k in self.cells.items() if c not in gone} | gained
        changed = merged != self.cells or list(cards) != self.cards
        self.cells, self.cards = merged, list(cards)
        self.base -= gone
        return changed

    def _accept(self, cells, cards):
        self.cells, self.cards, self.base = dict(cells), list(cards), set(cells)
