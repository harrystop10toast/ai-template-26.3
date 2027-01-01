#!/usr/bin/env python3
"""
Sword-technique fine-tune on top of gm5.

Practises the advanced 1.9+ sword game that still decides spear / mace fights:
  - jump crits: leave the ground, wait until falling, drop sprint, then swing
  - sword -> breach swaps on that same falling tick
  - charged hits only (cooldown above 90%)
  - W-tap / sprint-reset so the next grounded hit is a sprint-knockback hit
  - S-tap spacing and circle strafes against a sword master
  - punish crits after taking knockback

The learner still presses every key. Drills only set up the situation and, while
--bonus is above 0, pay a small extra when the technique actually lands.

    ./venv/bin/python3 examples/train_sword.py --model pvprl_arsenal_ppo.zip \
        --league pvprl_arsenal_before_sword.zip
"""
import os

import torch

import train_arsenal as T
import train_gm5 as GM
from archetypes import sword_master
from arsenal_sim import IDLE, SHIELD, SWORD

# Distinct from gm5 ids 20..26
CRIT, COMBO, PUNISH, SPACING, SWORD_DUEL = 27, 28, 29, 30, 31
T.FULL_KINDS |= {SWORD_DUEL}

BASE_SWORD_DRILLS = {
    **{k: v * 0.55 for k, v in GM.BASE_GM5_DRILLS.items()},
    CRIT: 0.070,
    COMBO: 0.050,
    PUNISH: 0.045,
    SPACING: 0.040,
    SWORD_DUEL: 0.060,
}

scale = GM.PT.G.DRILL_SCALE
total = sum(BASE_SWORD_DRILLS.values())
cap = min(0.55, total) * scale
SHARES = {k: v * (cap / total) for k, v in BASE_SWORD_DRILLS.items()}
T.DRILL_SHARES = SHARES

prev_prop, prev_set_up = GM.prop, GM.set_up_drills


def _strafe_prop(sim, rows, shield_every=0):
    keys = torch.tensor(IDLE).repeat(len(rows), 1)
    T.look_at(sim, rows, keys, most=25.0)
    rel = sim.pos[sim.other][rows] - sim.pos[rows]
    flat = torch.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2)
    age = sim.age[rows % sim.n]
    keys[:, 0] = torch.where(flat > 2.8, 2, 1)
    keys[:, 1] = torch.where(((age // 10) + rows) % 2 == 0, 0, 2)
    keys[:, 3] = (flat > 3.0).long()
    keys[:, 4] = SWORD + 1
    if shield_every:
        guard = (sim.shield_cd[rows] <= 0) & ((age % shield_every) < 12)
        keys[:, 4] = torch.where(guard, SHIELD, SWORD) + 1
        keys[:, 7] = guard.long()
        keys[:, 6] = ((~guard) & (sim.ticker[rows] >= 13.0) & (flat < 3.1)).long()
    else:
        keys[:, 6] = ((sim.ticker[rows] >= 13.0) & (flat < 3.1)).long()
    return keys


def prop(kind, sim, rows):
    if kind == CRIT:
        # Sometimes shielding, so axe still has to come out instead of a breach crit.
        return _strafe_prop(sim, rows, shield_every=40)
    if kind == COMBO:
        return _strafe_prop(sim, rows, shield_every=36)
    if kind == PUNISH:
        keys = _strafe_prop(sim, rows)
        keys[:, 0], keys[:, 3] = 2, 1
        return keys
    if kind == SPACING:
        return sword_master(sim, rows)
    if kind == SWORD_DUEL:
        return sword_master(sim, rows)
    return prev_prop(kind, sim, rows)


def _place_close(sim, a, n, lo, hi):
    k = len(a)
    b = a + n
    heading = torch.rand(k) * 2 * torch.pi
    way = torch.stack([torch.cos(heading), torch.zeros(k), torch.sin(heading)], 1)
    sim.pos[a] = 0.0
    sim.pos[b] = way * (lo + torch.rand(k) * (hi - lo))[:, None]
    sim.vel[a], sim.vel[b] = 0.0, 0.0
    sim.on_ground[a], sim.on_ground[b] = True, True
    facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
    sim.yaw[a] = facing + (torch.rand(k) - 0.5) * 30.0
    sim.yaw[b] = facing + 180.0
    sim.pitch[a], sim.pitch[b] = 0.0, 0.0
    sim.health[a], sim.health[b] = 20.0, 20.0
    sim.buff[a], sim.speed_buff[a] = 1800.0, 1800.0
    sim.buff[b], sim.speed_buff[b] = 1800.0, 1800.0
    sim.hold(a, SWORD)
    sim.hold(b, SWORD)
    sim.history[:, a], sim.history[:, b] = sim.pos[a], sim.pos[b]
    return b, way


def set_up_drills(sim, kinds, arenas):
    prev_set_up(sim, kinds, arenas)
    T.DRILL_SHARES = SHARES
    n = sim.n
    of = lambda kind: torch.nonzero(arenas & (kinds == kind)).flatten()

    a = of(CRIT)
    if len(a):
        _place_close(sim, a, n, 1.8, 3.2)

    a = of(COMBO)
    if len(a):
        b, way = _place_close(sim, a, n, 2.2, 3.4)
        # Opponent just took a sprint hit: knock them back so the learner has to
        # reset sprint and choose the next charged / crit follow-up.
        sim.vel[b, 0] = way[:, 0] * 0.45
        sim.vel[b, 2] = way[:, 2] * 0.45
        sim.ticker[a] = 2.0
        sim.sprinting[a] = True
        sim.kb_ready[a] = False

    a = of(PUNISH)
    if len(a):
        b, way = _place_close(sim, a, n, 1.6, 2.8)
        # Learner just got hit: popped up, not yet falling. A punish crit is the
        # falling swing on the way back down.
        sim.vel[a, 0] = -way[:, 0] * 0.35
        sim.vel[a, 2] = -way[:, 2] * 0.35
        sim.vel[a, 1] = 0.32 + torch.rand(len(a)) * 0.10
        sim.on_ground[a] = False
        sim.since_hurt[a] = 0.0
        sim.sprinting[a] = False
        sim.kb_ready[a] = False

    a = of(SPACING)
    if len(a):
        _place_close(sim, a, n, 2.4, 4.2)

    a = of(SWORD_DUEL)
    if len(a):
        b = a + n
        sim.buff[a], sim.speed_buff[a] = 1800.0, 1800.0
        sim.buff[b] = torch.where(torch.rand(len(a)) < 0.7, 1800.0, 0.0)
        sim.speed_buff[b] = torch.where(torch.rand(len(a)) < 0.7, 1800.0, 0.0)
        sim.hold(a, torch.where(torch.rand(len(a)) < 0.7, SWORD, torch.randint(0, 5, (len(a),))))


class SelfPlay(GM.SelfPlay):
    def __init__(self, arenas, bonus=0.0, league=()):
        super().__init__(arenas, bonus, league)
        zero = lambda: torch.zeros(arenas)
        self.sw_crit = zero()
        self.sw_crit_breach = zero()
        self.sw_charged = zero()
        self.sw_sprint = zero()
        self.sw_punish = zero()
        self.sw_combo = zero()
        self.sw_since_hit = torch.full((arenas,), 1000.0)

        sim, prev_step = self.sim, self.sim.step

        def watched(action):
            n = arenas
            crits = sim.stats["crits"][:n].clone()
            crit_breach = sim.stats["crit_breach_swaps"][:n].clone()
            charged = sim.stats["charged_hits"][:n].clone()
            sprint_hits = sim.stats["sprint_hits"][:n].clone()
            hits = sim.stats["melee_hits"][:n].clone()
            hurt = sim.since_hurt[:n].clone()
            falling = (~sim.on_ground[:n]) & (sim.fall[:n] > 0.0)
            result = prev_step(action)

            first = sim.age <= 1
            for name in ("sw_crit", "sw_crit_breach", "sw_charged", "sw_sprint",
                         "sw_punish", "sw_combo"):
                setattr(self, name, torch.where(first, 0.0, getattr(self, name)))
            self.sw_since_hit = torch.where(first, 1000.0, self.sw_since_hit + 1)

            landed_crit = sim.stats["crits"][:n] > crits
            landed_cb = sim.stats["crit_breach_swaps"][:n] > crit_breach
            landed_charged = sim.stats["charged_hits"][:n] > charged
            landed_sprint = sim.stats["sprint_hits"][:n] > sprint_hits
            landed_hit = sim.stats["melee_hits"][:n] > hits
            prev_gap = self.sw_since_hit.clone()
            self.sw_since_hit = torch.where(landed_hit, 0.0, self.sw_since_hit)

            crit = landed_crit & (self.sw_crit < 4.0)
            cb = landed_cb & (self.sw_crit_breach < 4.0)
            ch = landed_charged & (self.sw_charged < 6.0)
            sp = landed_sprint & (self.sw_sprint < 4.0)
            punish = landed_crit & (hurt <= 14.0) & falling & (self.sw_punish < 3.0)
            combo = landed_hit & (hits > 0) & (prev_gap <= 18.0) & (self.sw_combo < 4.0)

            self.sw_crit += crit.float()
            self.sw_crit_breach += cb.float()
            self.sw_charged += ch.float()
            self.sw_sprint += sp.float()
            self.sw_punish += punish.float()
            self.sw_combo += combo.float()

            weak = landed_hit & ~landed_charged
            self.extra = self.extra + (
                1.4 * crit.float()
                + 2.2 * cb.float()
                + 0.70 * ch.float()
                + 0.55 * sp.float()
                + 1.6 * punish.float()
                + 0.7 * combo.float()
            )
            # Uncharged swings that still connect teach the wrong cooldown habit.
            self.healed = self.healed - 0.18 * weak.float()
            return result

        sim.step = watched


T.prop, T.set_up_drills, T.SelfPlay = prop, set_up_drills, SelfPlay

if __name__ == "__main__":
    T.main()
