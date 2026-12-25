"""Regression cases for the offline simulator movement trace."""

import pytest

from anima3.neural.movement import MovementTrace

START = ((1, 1), (6, 6))
BACK = ((0, 0), (6, 6))


@pytest.mark.parametrize("holds", [0, 1, 2, 3, 4])
def test_four_tick_window_includes_both_moves(holds):
    trace = MovementTrace()
    trace.observe("retreat", START, BACK)
    for _ in range(holds):
        trace.observe("hold", BACK, BACK)
    trace.observe("approach", BACK, START)
    assert trace.counts["moves"] == 2
    assert trace.counts["returns_within_four_steps"] == int(holds <= 2)
    assert trace.counts["reversals"] == int(holds == 0)
    assert trace.counts["return_after_retreat"] == int(holds == 0)


@pytest.mark.parametrize("gap,band", [(3, "near"), (4, "mid"), (11, "mid"), (12, "far")])
def test_distance_band_at_reversal(gap, band):
    trace = MovementTrace()
    start = ((1, 1), (gap, 2))
    back = ((0, 0), (gap, 2))
    trace.observe("retreat", start, back)
    trace.observe("approach", back, start)
    trace.observe("retreat", start, back)
    assert trace.counts["returns"] == 2
    assert trace.counts["return_after_approach"] == 1
    assert trace.counts["returns_" + band] >= 1


@pytest.mark.parametrize("action", ["magic_arrow", "strafe_left", "meditate"])
def test_intervening_action_breaks_pair(action):
    trace = MovementTrace()
    trace.observe("retreat", START, BACK)
    trace.observe(action, BACK, BACK)
    trace.observe("approach", BACK, START)
    assert trace.counts["returns_within_four_steps"] == 0


def test_reversal_requires_same_tile_and_stationary_opponent_to_count_as_return():
    trace = MovementTrace()
    trace.observe("retreat", START, BACK)
    trace.observe("approach", BACK, ((1, 0), (6, 6)))
    moved = ((0, 0), (7, 7))
    trace.observe("retreat", START, moved)
    trace.observe("approach", moved, START)
    trace.observe("retreat", START, START)
    trace.observe("approach", START, START)
    assert trace.counts["reversals"] == 4
    assert trace.counts["returns_within_four_steps"] == 0


def test_gap_in_positions_cannot_bridge_two_steps():
    trace = MovementTrace()
    trace.observe("retreat", START, BACK)
    trace.observe("approach", ((0, 1), (6, 6)), START)
    assert trace.counts["returns"] == 0
