#!/usr/bin/env python3
"""
gm5 Pro Mace/Spear PvP Training:
  - Uses the 122-dim tactical observation space (use_cd, opp_fall, opp_shield_cd) and
    [384, 384] widened MLP.
  - Trains against 4 distinct Specialist Archetypes (rushdown, turtle_counter, sky_mace,
    spear_zoner) + full PFSP Champion & Exploiter League.
  - Sharpens real pro Mace/Spear tactics:
      1. BACKSTAB / Anti-shield flanking (Axe stun-slam + opp_shield_cd punish + lateral
         behind-the-180°-shield backstabs).
      2. EXECUTE / Post-totem pursuit (read opp_totem 1->0 & escape opp_pearl_rel, deny
         re-pot/gapple with Lunge + Axe/Breach swaps).
      3. AERIAL_CHAIN & CATCH (fast 4-8b Breach drops, Spear/Sword/Axe->Breach swaps,
         Wind Burst III ~24b Density chains, and straight-up pearl catch using use_cd).
      4. Mild 1-4 tick (50-200ms) latency randomization for real-world Minecraft ping.
  - Preserves permanent POT_GUARD (clean double-potting & zero wasted golden apples)
    through every stage including pure --bonus 0.0, SMOOTH=0.0 polish.

Environment knobs:
    SMOOTH=0.0          action-fidget penalty (0.0 for full speed)
    DRILL_SCALE=1.0     scales drill+archetype fraction (1.0 -> 0.55 -> 0.25)
    DET_OPP=0.6         fraction of league opponents acting deterministically
    POT_GUARD=0.6       permanent potting & golden-apple discipline guard
    PING_MIN=1          minimum simulated ping ticks (default 1 = 50ms)
    PING_MAX=5          exclusive upper bound on ping ticks (default 5 -> 1..4 ticks = 50-200ms)
"""
import os

import torch

import train_arsenal as T
import train_potting as PT
from archetypes import rushdown, sky_mace, spear_zoner, turtle_counter
from arsenal_sim import (AXE, BREACH, DENSITY, IDLE, PEARL, SHIELD, SPEAR, SWORD, USE_SHIELD,
                         WIND, aim_error, melee_in_reach, view_vector)

PING_MIN = int(os.environ.get("PING_MIN", "1"))
PING_MAX = int(os.environ.get("PING_MAX", "5"))

# New archetype & pro-tactic arena IDs (distinct from existing 0..19)
ARCH_RUSH, ARCH_TURTLE, ARCH_SKY, ARCH_SPEAR = 20, 21, 22, 23
BACKSTAB, EXECUTE, AERIAL_CHAIN = 24, 25, 26
T.FULL_KINDS |= {ARCH_RUSH, ARCH_TURTLE, ARCH_SKY, ARCH_SPEAR}

BASE_GM5_DRILLS = {
    # 4 Specialist Archetypes (full fights — always live combat!)
    ARCH_RUSH: 0.055,
    ARCH_TURTLE: 0.055,
    ARCH_SKY: 0.055,
    ARCH_SPEAR: 0.055,
    # Pro tactical drills
    BACKSTAB: 0.045,
    EXECUTE: 0.050,
    AERIAL_CHAIN: 0.040,
    # Clean potting & discipline retention
    T.BREW: 0.035,
    PT.REBUFF: 0.035,
    PT.G.D.HEAL: 0.020,
    PT.G.P.BLOCK: 0.025,
    T.DYNAMIC: 0.030,
}

scale = PT.G.DRILL_SCALE
total = sum(BASE_GM5_DRILLS.values())
# Cap non-PFSP arenas at 55% even at DRILL_SCALE=1.0 so PFSP league always has >=45% (and ~85% in polish)
cap = min(0.55, total) * scale
SHARES = {k: v * (cap / total) for k, v in BASE_GM5_DRILLS.items()}
T.DRILL_SHARES = SHARES

prev_prop, prev_set_up = PT.prop, PT.set_up_drills


def prop(kind, sim, rows):
    if kind == ARCH_RUSH:
        return rushdown(sim, rows)
    if kind == ARCH_TURTLE:
        return turtle_counter(sim, rows)
    if kind == ARCH_SKY:
        return sky_mace(sim, rows)
    if kind == ARCH_SPEAR:
        return spear_zoner(sim, rows)
    if kind == BACKSTAB:
        # Turtles behind shield turning at realistic human speed (15 deg/tick) so flanking or
        # Axe stun-slam + opp_shield_cd punish both work cleanly!
        keys = torch.tensor(IDLE).repeat(len(rows), 1)
        T.look_at(sim, rows, keys, most=15.0)
        shield_ok = sim.shield_cd[rows] <= 0
        keys[:, 4] = torch.where(shield_ok, SHIELD, SWORD) + 1
        keys[:, 7] = shield_ok.long()
        return keys
    if kind == EXECUTE:
        # Just had totem popped (1 HP + 8 abs, unbuffed): throws escape pearl, runs away, tries to pot/gapple!
        keys = torch.tensor(IDLE).repeat(len(rows), 1)
        other = sim.other[rows]
        rel = sim.pos[other] - sim.pos[rows]
        flat = torch.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2)
        T.look_at(sim, rows, keys, turn_away=True, most=90.0)
        # Throw escape pearl immediately if close and pearl available
        throw_p = (flat < 10.0) & (sim.pearls[rows] > 0) & (sim.pearl_cd[rows] <= 0) & ~sim.pearl_on[rows]
        keys[:, 0] = 2
        keys[:, 3] = 1
        keys[:, 4] = torch.where(throw_p, PEARL, SWORD) + 1
        keys[:, 7] = throw_p.long()
        if throw_p.any():
            # Lob escape pearl forward-up (~-22 deg) away from attacker
            p_bins = torch.tensor(T.PITCH_BINS)
            keys[throw_p, 9] = (p_bins[None] - (-22.0 - sim.pitch[rows][throw_p])[:, None]).abs().argmin(1)
        # If it successfully escaped (>11b), try to re-pot / eat!
        safe = (flat > 11.0) & ~throw_p
        T.brew(sim, rows, keys, safe)
        return keys
    if kind == AERIAL_CHAIN:
        # Opponent guards occasionally unless shield is disabled (opp_shield_cd > 0)
        keys = torch.tensor(IDLE).repeat(len(rows), 1)
        T.look_at(sim, rows, keys, most=25.0)
        guard = (sim.shield_cd[rows] <= 0) & ((sim.age[rows % sim.n] % 40) < 16)
        keys[:, 4] = torch.where(guard, SHIELD, SWORD) + 1
        keys[:, 7] = guard.long()
        return keys
    return prev_prop(kind, sim, rows)


def set_up_drills(sim, kinds, arenas):
    prev_set_up(sim, kinds, arenas)
    T.DRILL_SHARES = SHARES
    n = sim.n
    of = lambda kind: torch.nonzero(arenas & (kinds == kind)).flatten()

    # Archetypes start as full varied fights (buffed or unbuffed) so learner practices both
    # clean opening double-pot AND mid-fight adaptations against all 4 playstyles.
    for kind in (ARCH_RUSH, ARCH_TURTLE, ARCH_SKY, ARCH_SPEAR):
        a = of(kind)
        if len(a):
            b = a + n
            sim.buff[b] = torch.where(torch.rand(len(a)) < 0.6, 1800.0, 0.0)
            sim.speed_buff[b] = torch.where(torch.rand(len(a)) < 0.6, 1800.0, 0.0)

    # 1. BACKSTAB: face-to-face or mid-air vs a shielding opponent (buffed so immediate combat).
    a = of(BACKSTAB)
    k = len(a)
    if k:
        b = a + n
        heading = torch.rand(k) * 2 * torch.pi
        way = torch.stack([torch.cos(heading), torch.zeros(k), torch.sin(heading)], 1)
        sim.pos[a] = 0.0
        sim.pos[b] = way * (2.2 + torch.rand(k) * 3.5)[:, None]
        air_start = torch.rand(k) < 0.4
        sim.pos[a, 1] = torch.where(air_start, 3.0 + torch.rand(k) * 6.0, 0.0)
        sim.vel[a], sim.vel[b] = 0.0, 0.0
        sim.on_ground[a], sim.on_ground[b] = ~air_start, True
        sim.impulse_y[a] = torch.where(air_start, 0.0, float("inf"))
        facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
        sim.yaw[a], sim.yaw[b] = facing, facing + 180.0
        sim.pitch[a], sim.pitch[b] = torch.where(air_start, 35.0, 0.0), 0.0
        sim.health[a], sim.health[b] = 20.0, 20.0
        sim.buff[a], sim.speed_buff[a] = 1800.0, 1800.0
        sim.hold(a, torch.randint(0, 6, (k,)))
        sim.hold(b, SHIELD)
        sim.use_kind[b], sim.use_ticks[b] = USE_SHIELD, 6.0
        sim.history[:, a], sim.history[:, b] = sim.pos[a], sim.pos[b]

    # 2. EXECUTE: opponent's totem JUST popped (1 HP + 8 abs, unbuffed, no totem) -> chase & finish!
    a = of(EXECUTE)
    k = len(a)
    if k:
        b = a + n
        heading = torch.rand(k) * 2 * torch.pi
        way = torch.stack([torch.cos(heading), torch.zeros(k), torch.sin(heading)], 1)
        sim.pos[a] = 0.0
        sim.pos[b] = way * (2.5 + torch.rand(k) * 6.0)[:, None]
        sim.vel[a], sim.vel[b] = 0.0, 0.0
        sim.on_ground[a], sim.on_ground[b] = True, True
        facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
        sim.yaw[a], sim.yaw[b] = facing, facing + 180.0
        sim.pitch[a], sim.pitch[b] = 0.0, 0.0
        sim.health[a] = 12.0 + torch.rand(k) * 8.0
        sim.buff[a], sim.speed_buff[a] = 1400.0, 1400.0
        sim.health[b] = 1.0
        sim.absorption[b] = 8.0
        sim.regen[b] = 900.0
        sim.totem[b] = False
        sim.buff[b], sim.speed_buff[b] = 0.0, 0.0
        sim.hold(a, torch.randint(0, 5, (k,)))
        sim.history[:, a], sim.history[:, b] = sim.pos[a], sim.pos[b]

    # 3. AERIAL_CHAIN: either just bounced off Wind Burst III (y=3..10, vy=1.2..2.2) OR opponent's
    # shield is disabled (opp_shield_cd=95) so learner chains high Density / fast Breach smashes!
    a = of(AERIAL_CHAIN)
    k = len(a)
    if k:
        b = a + n
        heading = torch.rand(k) * 2 * torch.pi
        way = torch.stack([torch.cos(heading), torch.zeros(k), torch.sin(heading)], 1)
        sim.pos[a] = 0.0
        sim.pos[b] = way * (1.0 + torch.rand(k) * 5.0)[:, None]
        bounce = torch.rand(k) < 0.65
        sim.pos[a, 1] = torch.where(bounce, 2.0 + torch.rand(k) * 6.0, 0.0)
        sim.vel[a] = 0.0
        sim.vel[a, 1] = torch.where(bounce, 1.0 + torch.rand(k) * 1.2, 0.0)
        sim.vel[b] = 0.0
        sim.on_ground[a], sim.on_ground[b] = ~bounce, True
        sim.impulse_y[a] = torch.where(bounce, 0.0, float("inf"))
        facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
        sim.yaw[a], sim.yaw[b] = facing, facing + 180.0
        sim.pitch[a], sim.pitch[b] = torch.where(bounce, 45.0, 0.0), 0.0
        sim.health[a], sim.health[b] = 20.0, 20.0
        sim.buff[a], sim.speed_buff[a] = 1800.0, 1800.0
        # Half start with opponent's shield disabled so opp_shield_cd feature lights up immediately!
        disabled = torch.rand(k) < 0.6
        sim.shield_cd[b] = torch.where(disabled, 95.0, 0.0)
        sim.hold(a, torch.where(bounce, DENSITY, torch.randint(0, 6, (k,))))
        sim.history[:, a], sim.history[:, b] = sim.pos[a], sim.pos[b]


class SelfPlay(PT.SelfPlay):
    def __init__(self, arenas, bonus=0.0, league=()):
        super().__init__(arenas, bonus, league)
        # Enable mild 1-4 tick (50-200ms) real-world ping randomization!
        self.sim.lag_low = PING_MIN
        self.sim.lag_high = PING_MAX

        zero = lambda: torch.zeros(arenas)
        self.gm5_backstab = zero()
        self.gm5_sh_punish = zero()
        self.gm5_chain = zero()
        self.gm5_exec_window = torch.full((arenas,), 1000.0)
        self.gm5_exec_paid = zero()
        self.gm5_since_dens = torch.full((arenas,), 1000.0)

        sim, prev_step = self.sim, self.sim.step

        def watched(action):
            n = arenas
            opp_totem_b = sim.totem[n:].clone()
            opp_guard_b = (sim.use_kind[n:] == USE_SHIELD) & (sim.use_ticks[n:] >= 5)
            opp_yaw_b = sim.yaw[n:].clone()
            opp_sh_cd_b = sim.shield_cd[n:].clone()
            opp_hp_b = sim.health[n:].clone()
            hits_b = sim.stats["melee_hits"][:n].clone()
            smashes_b = sim.stats["smashes"][:n].clone()
            fall_b = sim.fall[:n].clone()
            rel_b = sim.pos[:n] - sim.pos[n:]          # attacker relative to opponent
            dist_b = rel_b.norm(dim=1)

            result = prev_step(action)

            first = sim.age <= 1
            for name in ("gm5_backstab", "gm5_sh_punish", "gm5_chain", "gm5_exec_paid"):
                setattr(self, name, torch.where(first, 0.0, getattr(self, name)))
            self.gm5_exec_window = torch.where(first, 1000.0, self.gm5_exec_window + 1)
            self.gm5_since_dens = torch.where(first, 1000.0, self.gm5_since_dens + 1)

            # In EXECUTE drill, window starts open from tick 1!
            self.gm5_exec_window = torch.where(first & (self.kinds == EXECUTE), 0.0, self.gm5_exec_window)
            # In real fights, open post-totem execution window the exact tick opp_totem drops 1 -> 0!
            popped_opp = opp_totem_b & ~sim.totem[n:]
            self.gm5_exec_window = torch.where(popped_opp, 0.0, self.gm5_exec_window)

            landed_hit = sim.stats["melee_hits"][:n] > hits_b
            landed_smash = sim.stats["smashes"][:n] > smashes_b

            # 1. Anti-shield backstab: hit landed on shielding opponent from behind their 180° arc!
            oy = torch.deg2rad(opp_yaw_b)
            ahead = -torch.sin(oy) * rel_b[:, 0] + torch.cos(oy) * rel_b[:, 2]
            backstab = landed_hit & opp_guard_b & (ahead < 0.0) & (self.gm5_backstab < 2.0)
            self.gm5_backstab += backstab.float()

            # 2. Shield-disable punish: land smash during the 100-tick opp_shield_cd window!
            sh_punish = landed_smash & (opp_sh_cd_b > 0.0) & (self.gm5_sh_punish < 2.0)
            self.gm5_sh_punish += sh_punish.float()

            # 3. Wind Burst III Density chain: consecutive Density smash within 90 ticks of prior Density smash!
            dens_smash = landed_smash & (sim.slot[:n] == DENSITY) & (fall_b > 5.0)
            chained = dens_smash & (self.gm5_since_dens <= 90.0) & (self.gm5_chain < 2.0)
            self.gm5_chain += chained.float()
            self.gm5_since_dens = torch.where(dens_smash, 0.0, self.gm5_since_dens)

            # 4. Post-totem execution: chase pressure + killing opponent within 100t of totem pop!
            in_exec = self.gm5_exec_window <= 100.0
            dist_now = (sim.pos[n:] - sim.pos[:n]).norm(dim=1)
            exec_close = (in_exec & (dist_b > 3.5) & (sim.health[n:] > 0)
                          & (self.gm5_exec_paid < 1.0))
            close_gain = torch.where(exec_close, (dist_b - dist_now).clamp(-0.5, 1.5) * 0.04, 0.0)
            exec_kill = in_exec & (opp_hp_b > 0) & (sim.health[n:] <= 0) & (self.gm5_exec_paid < 2.0)
            self.gm5_exec_paid += exec_kill.float() * 2.0
            self.gm5_exec_window = torch.where(exec_kill, 1000.0, self.gm5_exec_window)

            # All tactical bonuses live in bonus-scaled self.extra (so --bonus 0.0 is pure win+damage+POT_GUARD!)
            self.extra = self.extra + (
                2.5 * backstab.float()
                + 2.0 * sh_punish.float()
                + 3.0 * chained.float()
                + close_gain
                + 3.0 * exec_kill.float()
            )
            return result

        sim.step = watched


T.prop, T.set_up_drills, T.SelfPlay = prop, set_up_drills, SelfPlay

if __name__ == "__main__":
    T.main()
