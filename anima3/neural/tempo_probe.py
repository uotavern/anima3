"""Per-round simulator experiments using only public combat observations."""

from .mana_probe import probe_action
from .schema import ACTION_INDEX, CombatView, Frame

ARMS = ("baseline", "reactive", "linked", "reserve15", "reserve31")
RECHECK = ("baseline", "linked", "preserve", "adaptive")
PASSIVE = ("hold", "approach", "retreat")
CHIP = ("magic_arrow", "harm", "weaken", "clumsy")


class TempoProbe:
    """Instantiate once per fighter per round. Never consult hidden interrupt results."""

    def __init__(self, arm: str):
        if arm not in ARMS + RECHECK:
            raise ValueError("unknown tempo arm")
        self.arm = arm
        self.reserve = {"reserve15": 15, "reserve31": 31}.get(arm, 0)
        self.follow_until = self.recover_until = -1.0

    def choose(self, v: CombatView, frame: Frame, chosen: str) -> str:
        if self.arm == "baseline":
            return chosen
        now = v.elapsed
        if (
            not v.ready
            or not v.fresh
            or v.poisoned
            or v.hp < 0.65 * v.hp_max
            or not v.opponent_visible
            or not v.opponent_health_known
            or v.opponent_hp <= 0.2 * v.opponent_hp_max
            or v.incoming_explosion_seconds >= 0
            or v.distance < 4
        ):
            self.follow_until = self.recover_until = -1.0
            return chosen
        if self.recover_until >= now:
            if (
                v.showdown
                or v.mana >= self.reserve
                or v.opponent_spell_age < 2
                or v.recent_damage_received > 0
            ):
                self.recover_until = -1.0
            elif chosen in CHIP or chosen == "approach":
                return "hold"
            elif chosen != "hold":
                self.recover_until = -1.0
        if self.follow_until >= now:
            if chosen not in PASSIVE:
                self.follow_until = -1.0
            elif v.mana >= 15 and frame.mask[ACTION_INDEX["magic_arrow"]]:
                self.follow_until = -1.0
                return "magic_arrow"
        if self.arm in ("preserve", "adaptive"):
            # Never trade an attack for a debuff. React only during idle ticks,
            # or link an existing Weaken cast chosen by the policy.
            if chosen == "weaken" and v.opponent_cast == "energy_bolt" and v.opponent_spell_age < 1:
                self.follow_until = now + 2.5
            if (
                self.arm == "adaptive"
                and chosen == "meditate"
                and not v.showdown
                and v.mana < 15
                and v.opponent_spell_age >= 2
                and not v.recent_damage_received
            ):
                self.reserve = 15
                self.recover_until = now + 4
            if chosen != "hold":
                return chosen
        if v.opponent_cast == "energy_bolt" and chosen != "weaken":
            action = probe_action(
                v, frame, chosen, conserve=False, interrupt=True, counter_cast=True
            )
            if action == "weaken":
                if self.arm != "reactive":
                    self.follow_until = now + 2.5
                return action
        if (
            self.arm in ("reserve15", "reserve31")
            and not v.showdown
            and v.mana < self.reserve
            and v.recent_damage_received == 0
            and v.opponent_spell_age >= 2
        ):
            action = probe_action(v, frame, chosen, conserve=True, interrupt=False)
            if action == "meditate":
                self.recover_until = now + 4
                self.follow_until = -1.0
                return action
        return chosen
