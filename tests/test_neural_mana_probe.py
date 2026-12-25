from dataclasses import replace

import pytest

from anima3.neural.mana_probe import MeteredDuel, probe_action
from anima3.neural.schema import CombatView, encode
from anima3.neural.sim import SHAPING_GAMMA

VIEW = CombatView(
    hands_free=True,
    distance=6,
    opponent_hp=80,
    opponent_health_known=True,
    opponent_visible=True,
    line_of_sight=True,
    reagent_counts=(10,) * 8,
)
CAST = replace(VIEW, opponent_cast="energy_bolt", opponent_spell_age=0.25)
LOW = replace(VIEW, mana=24)


def choose(view, chosen="hold", conserve=True, interrupt=True):
    return probe_action(view, encode(view), chosen, conserve=conserve, interrupt=interrupt)


def test_mana_threshold_and_switches():
    assert choose(LOW, "harm") == "meditate"
    assert choose(LOW, "harm", conserve=False) == "harm"
    assert choose(replace(LOW, mana=25)) == "hold"
    assert choose(replace(LOW, showdown=True)) == "hold"
    assert choose(replace(LOW, meditation_cooldown=1)) == "hold"
    assert choose(CAST) == "weaken"
    assert choose(CAST, interrupt=False) == "hold"
    assert choose(replace(CAST, mana=24)) == "hold"
    assert choose(replace(CAST, opponent_spell_age=1.2)) == "hold"
    assert choose(replace(CAST, reagent_counts=(0,) * 8)) == "hold"


@pytest.mark.parametrize("view", [LOW, CAST])
@pytest.mark.parametrize(
    "change",
    [
        {"poisoned": True},
        {"hp": 64},
        {"distance": 3},
        {"opponent_health_known": False},
        {"opponent_hp": 20},
        {"incoming_explosion_seconds": 0.2},
        {"busy_remaining": 0.1},
        {"fresh": False},
        {"recovery_remaining": 0.2},
    ],
)
def test_no_intervention_when_unsafe_or_blocked(view, change):
    assert choose(replace(view, **change)) == "hold"


def test_meter_is_per_side_and_round_and_excludes_failed_casts():
    sim = MeteredDuel(42, 1200, shaping_gamma=SHAPING_GAMMA)
    assert sim._consume_spell(0, "explosion")
    assert sim._consume_spell(0, "energy_bolt")
    sim.fighters[1].mana = 0
    assert not sim._consume_spell(1, "magic_arrow")
    assert sim.spent == [40, 0]
    sim.reset()
    assert sim.spent == [0, 0]


@pytest.mark.parametrize("mana,expected", [(14, "magic_arrow"), (15, "weaken"), (25, "weaken")])
def test_counter_cast_reserves_greater_heal_mana(mana, expected):
    view = replace(CAST, mana=mana)
    for action in ("magic_arrow", "heal", "cure", "heal_potion"):
        choice = probe_action(
            view, encode(view), action, conserve=False, interrupt=True, counter_cast=True
        )
        assert choice == (expected if action == "magic_arrow" else action)
        assert choose(view, action) == action
