#!/usr/bin/env python3
"""
Fight-pressure fine-tune on top of the sword champion.

Live losses were look-away stalls while the other player ate, missed melee swings,
and smashes that landed while the shield was down. This stage keeps the learner
unscripted: drills only start the situation, and the policy still presses every key.

Practised situations:
  - golden-apple punish: a hurt opponent eats, then often shields
  - spear jab / charge spacing, including jab then charge on the jab cooldown
  - spear stun slam: extra spear reach, axe disable, then mace smash
  - shield against a density dive
  - a light melee pitch / swing-off tax so a still or eating target can be hit

    ./venv/bin/python3 examples/train_pressure.py --model pvprl_arsenal_pressure.zip \
        --league pvprl_arsenal_before_pressure.zip
"""
import os

import torch

import train_arsenal as T
import train_sword as SW
from arsenal_sim import (APPLE, AXE, BREACH, DENSITY, IDLE, PEARL, PITCH_BINS, SHIELD, SPEAR,
                         SWORD, USE_APPLE, USE_SHIELD, WIND, YAW_BINS, aim_error, melee_in_reach,
                         spear_in_reach, view_vector)

# Distinct from recover 32, dummy 33, catch 34
EAT, CHARGE, STUN, DIVE = 35, 36, 37, 38

BASE_PRESSURE_DRILLS = {
    **{k: v * 0.68 for k, v in SW.BASE_SWORD_DRILLS.items()},
    EAT: 0.080,
    CHARGE: 0.055,
    STUN: 0.055,
    DIVE: 0.040,
}

scale = SW.GM.PT.G.DRILL_SCALE
total = sum(BASE_PRESSURE_DRILLS.values())
cap = min(0.55, total) * scale
SHARES = {k: v * (cap / total) for k, v in BASE_PRESSURE_DRILLS.items()}
T.DRILL_SHARES = SHARES

prev_prop, prev_set_up = SW.prop, SW.set_up_drills
PITCH = float(os.environ.get("PITCH", "0.0"))
SWING_OFF = float(os.environ.get("SWING_OFF", "0.0"))


def _eat_prop(sim, rows):
    """Eats when hurt, then usually raises the shield. Cannot swing while eating."""
    keys = torch.tensor(IDLE).repeat(len(rows), 1)
    T.look_at(sim, rows, keys, most=25.0)
    hurt = (sim.health[rows] + sim.absorption[rows]) < 16.0
    eating = sim.use_kind[rows] == USE_APPLE
    want_eat = (sim.apples[rows] > 0) & (hurt | eating)
    shield_ok = sim.shield_cd[rows] <= 0
    after = ~want_eat & shield_ok
    keys[:, 4] = torch.where(want_eat, APPLE, torch.where(after, SHIELD, SWORD)) + 1
    keys[:, 7] = (want_eat | after).long()
    rel = sim.pos[sim.other][rows] - sim.pos[rows]
    flat = torch.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2)
    age = sim.age[rows % sim.n]
    keys[:, 0] = torch.where(want_eat, 0, torch.where(flat > 3.0, 2, 1))
    keys[:, 1] = torch.where(~want_eat & (flat < 5.0),
                             torch.where(((age // 12) + rows) % 2 == 0, 0, 2), 1)
    return keys


def _charge_prop(sim, rows):
    """Sprints in so a spear charge can connect, then sword-trades in close."""
    keys = torch.tensor(IDLE).repeat(len(rows), 1)
    T.look_at(sim, rows, keys, most=30.0)
    rel = sim.pos[sim.other][rows] - sim.pos[rows]
    flat = torch.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2)
    keys[:, 0] = torch.where(flat > 2.4, 2, 1)
    keys[:, 3] = (flat > 2.4).long()
    keys[:, 4] = SWORD + 1
    ready = sim.ticker[rows] >= 13.0
    keys[:, 6] = (ready & (flat < 3.1)).long()
    return keys


def _stun_prop(sim, rows):
    keys = torch.tensor(IDLE).repeat(len(rows), 1)
    T.look_at(sim, rows, keys, most=20.0)
    shield_ok = sim.shield_cd[rows] <= 0
    keys[:, 4] = torch.where(shield_ok, SHIELD, SWORD) + 1
    keys[:, 7] = shield_ok.long()
    return keys


def _dive_prop(sim, rows):
    keys = torch.tensor(IDLE).repeat(len(rows), 1)
    T.look_at(sim, rows, keys, most=90.0)
    keys[:, 4] = DENSITY + 1
    rel = sim.pos[sim.other][rows] - sim.pos[rows]
    flat = torch.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2)
    keys[:, 0] = torch.where(flat > 0.8, 2, 1)
    reach = melee_in_reach(rel, view_vector(sim.yaw[rows], sim.pitch[rows]))
    keys[:, 6] = (reach & (sim.fall[rows] > 1.5)).long()
    return keys


def prop(kind, sim, rows):
    if kind == EAT:
        return _eat_prop(sim, rows)
    if kind == CHARGE:
        return _charge_prop(sim, rows)
    if kind == STUN:
        return _stun_prop(sim, rows)
    if kind == DIVE:
        return _dive_prop(sim, rows)
    return prev_prop(kind, sim, rows)


def _place(sim, a, n, lo, hi):
    return SW._place_close(sim, a, n, lo, hi)


def set_up_drills(sim, kinds, arenas):
    prev_set_up(sim, kinds, arenas)
    T.DRILL_SHARES = SHARES
    n = sim.n
    of = lambda kind: torch.nonzero(arenas & (kinds == kind)).flatten()

    a = of(EAT)
    if len(a):
        b, way = _place(sim, a, n, 2.0, 4.2)
        facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
        # Mix of nearly-on and look-away starts, matching the live apple stall.
        wide = torch.rand(len(a)) < 0.40
        offset = torch.where(wide, 55.0 + torch.rand(len(a)) * 80.0,
                             (torch.rand(len(a)) - 0.5) * 40.0)
        sign = torch.where(torch.rand(len(a)) < 0.5, -1.0, 1.0)
        sim.yaw[a] = facing + sign * offset.abs()
        sim.pitch[a] = (torch.rand(len(a)) - 0.5) * 35.0
        sim.health[b] = 6.0 + torch.rand(len(a)) * 6.0
        sim.food[b] = 8.0 + torch.rand(len(a)) * 6.0
        sim.apples[b] = 8.0
        sim.hold(a, torch.where(torch.rand(len(a)) < 0.55, SWORD, SPEAR))
        sim.hold(b, APPLE)
        sim.use_kind[b], sim.use_ticks[b] = USE_APPLE, torch.rand(len(a)) * 8.0
        sim.history[:, a], sim.history[:, b] = sim.pos[a], sim.pos[b]

    a = of(CHARGE)
    if len(a):
        b, way = _place(sim, a, n, 3.4, 5.4)
        sim.hold(a, SPEAR)
        sim.hold(b, SWORD)
        sim.sprinting[b] = True
        sim.vel[b, 0] = -way[:, 0] * 0.22
        sim.vel[b, 2] = -way[:, 2] * 0.22
        sim.history[:, a], sim.history[:, b] = sim.pos[a], sim.pos[b]

    a = of(STUN)
    if len(a):
        b, way = _place(sim, a, n, 1.6, 3.6)
        air = torch.rand(len(a)) < 0.7
        sim.pos[a, 1] = torch.where(air, 3.0 + torch.rand(len(a)) * 6.0, 0.0)
        sim.on_ground[a] = ~air
        sim.impulse_y[a] = torch.where(air, 0.0, sim.impulse_y[a])
        sim.hold(a, torch.where(torch.rand(len(a)) < 0.6, SPEAR, AXE))
        sim.hold(b, SHIELD)
        sim.use_kind[b], sim.use_ticks[b] = USE_SHIELD, 6.0
        sim.history[:, a], sim.history[:, b] = sim.pos[a], sim.pos[b]

    a = of(DIVE)
    if len(a):
        b = a + n
        heading = torch.rand(len(a)) * 2 * torch.pi
        way = torch.stack([torch.cos(heading), torch.zeros(len(a)), torch.sin(heading)], 1)
        sim.pos[a] = 0.0
        sim.pos[b] = way * (0.4 + torch.rand(len(a)) * 1.6)[:, None]
        sim.pos[b, 1] = 6.0 + torch.rand(len(a)) * 10.0
        sim.vel[a], sim.vel[b] = 0.0, 0.0
        sim.on_ground[a], sim.on_ground[b] = True, False
        sim.pitch[b] = 80.0
        facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
        sim.yaw[a] = facing + (torch.rand(len(a)) - 0.5) * 40.0
        sim.yaw[b] = facing + 180.0
        sim.winds[a] = 0.0
        sim.pearls[a] = 0.0
        sim.hold(a, SHIELD)
        sim.hold(b, DENSITY)
        sim.history[:, a], sim.history[:, b] = sim.pos[a], sim.pos[b]


class SelfPlay(SW.SelfPlay):
    def __init__(self, arenas, bonus=0.0, league=()):
        super().__init__(arenas, bonus, league)
        zero = lambda: torch.zeros(arenas)
        self.pr_eat = zero()
        self.pr_charge = zero()
        self.pr_stun = zero()
        self.pr_block = zero()
        self.pr_axe = zero()
        sim, prev_step = self.sim, self.sim.step

        def watched(action):
            n = arenas
            hits = sim.stats["melee_hits"][:n].clone()
            jabs = sim.stats["spear_jabs"][:n].clone()
            charges = sim.stats["charge_hits"][:n].clone()
            stuns = sim.stats["stun_slams"][:n].clone()
            blocks = sim.stats["shield_blocks"][:n].clone()
            reach = sim.stats["reach_swaps"][:n].clone()
            lunges = sim.stats["lunge_swaps"][:n].clone()
            opp_eat = sim.use_kind[n:] == USE_APPLE
            opp_cd = sim.shield_cd[n:].clone()
            rel = sim.pos[n:] - sim.pos[:n]
            yaw_err, pitch_err = aim_error(rel, sim.yaw[:n], sim.pitch[:n])
            flat = torch.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2)
            melee = flat < 3.4
            same_level = rel[:, 1].abs() < 1.6
            looking_item = (sim.slot[:n] == PEARL) | (sim.slot[:n] == WIND)
            turn_p = torch.tensor(PITCH_BINS)[action[:n, 9]]
            turn_y = torch.tensor(YAW_BINS)[action[:n, 8]]
            yaw_after = sim.yaw[:n] + turn_y
            pitch_after = (sim.pitch[:n] + turn_p).clamp(-90.0, 90.0)
            on_box_swing = melee_in_reach(rel, view_vector(yaw_after, pitch_after))
            swinging = action[:n, 6] == 1
            slam = (turn_p.abs() >= 45.0) & (pitch_err.abs() < 35.0) & same_level & ~looking_item
            swing_off = swinging & melee & ~on_box_swing
            pitch_off = melee & same_level & (pitch_err.abs() > 22.0) & ~looking_item
            result = prev_step(action)

            first = sim.age <= 1
            for name in ("pr_eat", "pr_charge", "pr_stun", "pr_block", "pr_axe"):
                setattr(self, name, torch.where(first, 0.0, getattr(self, name)))

            landed = sim.stats["melee_hits"][:n] > hits
            jabbed = sim.stats["spear_jabs"][:n] > jabs
            charged = sim.stats["charge_hits"][:n] > charges
            stunned = sim.stats["stun_slams"][:n] > stuns
            blocked = sim.stats["shield_blocks"][:n] > blocks
            reached = sim.stats["reach_swaps"][:n] > reach
            lunged = sim.stats["lunge_swaps"][:n] > lunges
            axe_disable = (sim.shield_cd[n:] > opp_cd) & (sim.shield_cd[n:] >= 90.0)

            eat_hit = landed & opp_eat & (self.pr_eat < 4.0)
            charge_ok = (charged | jabbed) & (self.pr_charge < 5.0)
            stun_ok = (stunned | reached) & (self.pr_stun < 3.0)
            block_ok = blocked & (self.pr_block < 3.0)
            axe_ok = axe_disable & (self.pr_axe < 3.0)

            self.pr_eat += eat_hit.float()
            self.pr_charge += charge_ok.float()
            self.pr_stun += stun_ok.float()
            self.pr_block += block_ok.float()
            self.pr_axe += axe_ok.float()

            self.extra = self.extra + (
                1.8 * eat_hit.float()
                + 0.9 * charged.float()
                + 0.55 * jabbed.float()
                + 1.6 * stunned.float()
                + 1.1 * reached.float()
                + 0.7 * lunged.float()
                + 1.2 * block_ok.float()
                + 0.8 * axe_ok.float()
            )
            # Optional melee look tax. Default is off: a dummy-style hold-aim tax lost fights.
            if PITCH or SWING_OFF:
                self.healed = (self.healed
                               - PITCH * pitch_off.float()
                               - PITCH * slam.float()
                               - SWING_OFF * swing_off.float())
            return result

        sim.step = watched


T.prop, T.set_up_drills, T.SelfPlay = prop, set_up_drills, SelfPlay

if __name__ == "__main__":
    T.main()
