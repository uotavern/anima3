from dataclasses import replace

import pytest

from anima3.neural.schema import CombatView, encode
from anima3.neural.tempo_probe import TempoProbe

SAFE = CombatView(
    hands_free=True,
    distance=6,
    opponent_hp=80,
    opponent_health_known=True,
    opponent_visible=True,
    line_of_sight=True,
    reagent_counts=(10,) * 8,
)
BOLT = replace(SAFE, opponent_cast="energy_bolt", opponent_spell_age=0.25)
LOW = replace(SAFE, mana=12)


def pick(strategy, view, action="hold"):
    return strategy.choose(view, encode(view), action)


def test_only_bolt_words_trigger_counter():
    assert pick(TempoProbe("baseline"), BOLT) == "hold"
    assert pick(TempoProbe("linked"), replace(BOLT, opponent_cast="explosion")) == "hold"
    assert pick(TempoProbe("linked"), replace(BOLT, opponent_spell_age=1.5)) == "hold"
    assert pick(TempoProbe("linked"), BOLT, "heal_potion") == "heal_potion"
    probe = TempoProbe("reactive")
    assert pick(probe, BOLT) == "weaken"
    assert pick(probe, replace(SAFE, elapsed=2)) == "hold"


def test_link_waits_for_legal_frame_and_fires_only_once():
    probe = TempoProbe("linked")
    assert pick(probe, BOLT) == "weaken"
    assert pick(probe, replace(SAFE, elapsed=0.5, recovery_remaining=0.5)) == "hold"
    assert pick(probe, replace(SAFE, elapsed=1, mana=14)) == "hold"
    assert pick(probe, replace(SAFE, elapsed=2.5, mana=15)) == "magic_arrow"
    assert pick(probe, replace(SAFE, elapsed=2.5)) == "hold"


@pytest.mark.parametrize(
    "change",
    [
        {"poisoned": True},
        {"incoming_explosion_seconds": 0.1},
        {"fresh": False},
        {"hp": 40},
        {"distance": 2},
        {"opponent_visible": False},
        {"opponent_health_known": False},
    ],
)
def test_danger_cancels_link_and_recovery(change):
    for initial in (BOLT, LOW):
        probe = TempoProbe("reserve15")
        pick(probe, initial)
        assert pick(probe, replace(LOW, elapsed=1, **change)) == "hold"
        assert (
            pick(probe, replace(LOW, elapsed=2, meditation_cooldown=2), "magic_arrow")
            == "magic_arrow"
        )
        assert pick(probe, replace(SAFE, elapsed=2)) == "hold"


def test_expired_link_does_not_fire():
    probe = TempoProbe("linked")
    pick(probe, BOLT)
    assert pick(probe, replace(SAFE, elapsed=2.75)) == "hold"


@pytest.mark.parametrize("target", [15, 31])
def test_recovery_releases_at_reserve(target):
    probe = TempoProbe("reserve" + str(target))
    assert pick(probe, LOW) == "meditate"
    assert (
        pick(probe, replace(LOW, elapsed=1, mana=target - 1, meditation_cooldown=9), "harm")
        == "hold"
    )
    assert pick(probe, replace(LOW, elapsed=2, mana=target), "harm") == "harm"


@pytest.mark.parametrize(
    "change",
    [
        {"recent_damage_received": 2},
        {"showdown": True},
        {"opponent_spell_age": 1},
        {"elapsed": 4.25},
    ],
)
def test_recovery_breaks_on_threat_or_timeout(change):
    probe = TempoProbe("reserve31")
    pick(probe, LOW)
    assert (
        pick(probe, replace(LOW, meditation_cooldown=5, **change), "magic_arrow") == "magic_arrow"
    )


@pytest.mark.parametrize("arm", ["preserve", "adaptive"])
def test_preserve_attacks_and_link_existing_weaken(arm):
    probe = TempoProbe(arm)
    for action in ("harm", "magic_arrow", "energy_bolt", "explosion", "retreat"):
        assert pick(probe, BOLT, action) == action
    assert pick(probe, BOLT, "weaken") == "weaken"
    assert pick(probe, replace(SAFE, elapsed=2)) == "magic_arrow"
    assert pick(TempoProbe(arm), BOLT) == "weaken"


def test_adaptive_recovery_requires_policy_meditation():
    probe = TempoProbe("adaptive")
    assert pick(probe, LOW, "magic_arrow") == "magic_arrow"
    assert pick(probe, LOW, "meditate") == "meditate"
    assert pick(probe, replace(LOW, elapsed=1), "magic_arrow") == "hold"
    assert pick(probe, replace(LOW, elapsed=2, mana=15), "magic_arrow") == "magic_arrow"
    assert pick(probe, replace(LOW, elapsed=3), "magic_arrow") == "magic_arrow"
