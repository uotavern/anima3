"""Offline duel movement diagnostics. Observe executed simulator steps only."""

from collections import Counter

Point = tuple[int, int]
Positions = tuple[Point, Point]  # observer, opponent
DIRECTIONS = ("approach", "retreat")


def distance(pair: Positions) -> int:
    (x, y), (u, v) = pair
    return max(abs(x - u), abs(y - v))


class MovementTrace:
    """Count overlapping returns to the exact starting tile, including short pauses.

    Each pair starts with a successful movement. Only idle holds may intervene,
    and the opponent must stay still throughout. At 0.25 s/tick a four-step
    window includes the outward step, up to two holds and the return step.
    """

    def __init__(self):
        self.counts: Counter[str] = Counter()
        self._last: str | None = None
        self._origin: Positions | None = None
        self._end: Positions | None = None
        self._holds = 0

    def observe(self, action: str, before: Positions, after: Positions) -> None:
        contiguous = before == self._end
        if action == "hold" and contiguous and before == after and self._holds < 2:
            self._holds += 1
            return

        moving = action in DIRECTIONS
        stationary_foe = before[1] == after[1]
        succeeded = moving and stationary_foe and before[0] != after[0]
        if moving:
            self.counts["moves"] += 1
            if contiguous and self._last in DIRECTIONS and self._last != action:
                if not self._holds:
                    self.counts["reversals"] += 1
                if succeeded and after == self._origin:
                    self.counts["returns_within_four_steps"] += 1
                    if not self._holds:
                        self.counts["returns"] += 1
                        self.counts["return_after_" + self._last] += 1
                        gap = distance(before)
                        band = "near" if gap < 4 else "far" if gap > 11 else "mid"
                        self.counts["returns_" + band] += 1

        self._last = action
        self._origin = before if succeeded else None
        self._end = after
        self._holds = 0
