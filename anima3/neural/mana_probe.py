"""Offline interventions on a frozen policy. Never used for live execution or PPO."""

from .schema import ACTION_INDEX, MANA_COST, CombatView, Frame
from .sim import DuelSim, cast_seconds


def probe_action(
    view: CombatView,
    frame: Frame,
    chosen: str,
    *,
    conserve: bool,
    interrupt: bool,
    counter_cast: bool = False,
) -> str:
    """Use only observable spell words, not the opponent's internal casting state."""
    if (
        view.poisoned
        or view.hp < 0.65 * view.hp_max
        or not view.opponent_health_known
        or view.opponent_hp <= 0.20 * view.opponent_hp_max
        or view.incoming_explosion_seconds >= 0
    ):
        return chosen
    if (
        interrupt
        and (
            chosen in ("approach", "hold", "retreat")
            or (
                counter_cast
                and chosen in ("magic_arrow", "harm", "energy_bolt", "explosion", "flamestrike")
            )
        )
        and 4 <= view.distance <= 11
        and view.mana >= (15 if counter_cast else 25)
        and view.opponent_cast in ("energy_bolt", "explosion", "flamestrike", "greater_heal")
        and 0
        <= view.opponent_spell_age
        < cast_seconds(view.opponent_cast) - cast_seconds("weaken") - 0.15
        and frame.mask[ACTION_INDEX["weaken"]]
    ):
        return "weaken"
    if (
        conserve
        and not view.showdown
        and view.distance >= 4
        and view.mana < 25
        and chosen in ("approach", "hold", "harm", "magic_arrow")
        and view.opponent_spell_age >= 2
        and frame.mask[ACTION_INDEX["meditate"]]
    ):
        return "meditate"
    return chosen


class MeteredDuel(DuelSim):
    """Measure mana charged after sequencing, including both parts of a combo."""

    def reset(self, seed: int | None = None) -> tuple[Frame, Frame]:
        self.spent = [0, 0]
        return super().reset(seed)

    def _consume_spell(self, side: int, spell: str) -> bool:
        success = super()._consume_spell(side, spell)
        if success:
            self.spent[side] += MANA_COST[spell]
        return success
