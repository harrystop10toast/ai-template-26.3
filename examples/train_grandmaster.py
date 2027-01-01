#!/usr/bin/env python3
"""
Grandmaster spear / mace training: builds on train_super.py to unlock the full unassisted
repertoire (neutral-start straight-up pearl catch -> 20-block density smash, aerial pearl
grapple, safe-range golden apple eating, cooldown-forced shield blocking, dual Strength II
+ Speed II buffing) and transition smoothly into pure PFSP league self-play against both
stochastic and deterministic champions/exploiters.

Key physics & curriculum fixes:
- Pearl catch only works reliably when thrown nearly straight up (pitch in [-90, -84])
  followed 4-6 ticks later (after use_cd=4) by a wind charge at the same angle (100% catch
  to ~20-23 blocks height). Drills and shaping target that exact window.
- Non-BREW skill drills pre-apply Strength II + Speed II so the policy doesn't interrupt
  time-critical skills (pearl catch, grapple, gapple, block, windup) to drink potions first;
  BREW and real self-play still start unbuffed so dual-buffing stays at 100%.
- All shaping (including Density vs Breach choice) is scaled by --bonus so final polish
  (--bonus 0.0, SMOOTH=0.0) optimizes purely for winning and damage.

Environment knobs:
    SMOOTH=0.0005       action-fidget penalty (from train_drills; 0.0 in polish)
    CRUTCH=1.0          fraction of staged mid-action drill starts (1.0 -> 0.35 -> 0.0)
    DRILL_SCALE=1.0     multiplier on drill arena shares (1.0 -> 0.65 -> 0.20)
    DET_OPP=0.5         fraction of league self-play opponents acting deterministically
"""
import os

import torch

import train_arsenal as T
import train_drills as D
import train_pro as P
import train_super as S
from arsenal_sim import (APPLE, BREACH, DENSITY, IDLE, PEARL, SHIELD, SPEAR, SWORD, USE_APPLE,
                         USE_SHIELD, WIND, aim_error, melee_in_reach, view_vector)

CRUTCH = float(os.environ.get("CRUTCH", "1.0"))
DRILL_SCALE = float(os.environ.get("DRILL_SCALE", "1.0"))
DET_OPP = float(os.environ.get("DET_OPP", "0.5"))

BASE_SHARES = {**D.ORIGINAL, **D.EXTRA}
BASE_SHARES[S.CATCH] = 0.12
BASE_SHARES[P.GRAPPLE] = 0.11
BASE_SHARES[D.HEAL] = 0.05
BASE_SHARES[P.BLOCK] = 0.045
BASE_SHARES[T.WINDUP] = 0.075
BASE_SHARES[S.MACE] = 0.06
BASE_SHARES[T.BREW] = 0.055
BASE_SHARES[T.DYNAMIC] = 0.10
BASE_SHARES[T.TANK] = 0.04

total_base = sum(BASE_SHARES.values())
cap = min(0.65, total_base) * DRILL_SCALE
SHARES = {k: v * (cap / total_base) for k, v in BASE_SHARES.items()}
T.DRILL_SHARES = SHARES

previous_prop = T.prop


def prop(kind, sim, rows):
    if kind == D.HEAL:
        keys = torch.tensor(IDLE).repeat(len(rows), 1)
        T.look_at(sim, rows, keys, most=30.0)
        rel = sim.pos[sim.other][rows] - sim.pos[rows]
        flat = torch.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2)
        keys[:, 0] = torch.where(flat < 14.0, 0, torch.where(flat > 24.0, 2, 1))
        keys[:, 4] = SHIELD + 1
        keys[:, 7] = (flat < 12.0).long()
        return keys
    if kind == S.CATCH:
        keys = torch.tensor(IDLE).repeat(len(rows), 1)
        T.look_at(sim, rows, keys, most=30.0)
        rel = sim.pos[sim.other][rows] - sim.pos[rows]
        flat = torch.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2)
        diving = ~sim.on_ground[sim.other][rows] & (rel[:, 1] > 4.0)
        keys[:, 4] = torch.where(diving, SWORD, SHIELD) + 1
        keys[:, 7] = (~diving & (flat < 14.0)).long()
        return keys
    if kind == P.BLOCK:
        keys = torch.tensor(IDLE).repeat(len(rows), 1)
        T.look_at(sim, rows, keys, most=90.0)
        keys[:, 4] = DENSITY + 1
        rel = sim.pos[sim.other][rows] - sim.pos[rows]
        flat = torch.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2)
        keys[:, 0] = torch.where(flat > 0.8, 2, 1)
        reach = melee_in_reach(rel, view_vector(sim.yaw[rows], sim.pitch[rows]))
        keys[:, 6] = (reach & (sim.fall[rows] > 1.5)).long()
        return keys
    return previous_prop(kind, sim, rows)


def some(rows, share):
    if len(rows) == 0 or share <= 0.0:
        return rows[:0]
    if share >= 1.0:
        return rows
    return rows[torch.rand(len(rows)) < share]


def set_up_drills(sim, kinds, arenas):
    S.set_up_drills(sim, kinds, arenas)
    T.DRILL_SHARES = SHARES
    n = sim.n
    of = lambda kind: torch.nonzero(arenas & (kinds == kind)).flatten()

    # Pre-buff focused combat drills (except BREW, TANK, DYNAMIC, PLAY) so the policy
    # executes the drill skill immediately instead of stopping to drink potions first.
    for kind in (D.HEAL, P.BLOCK, P.GRAPPLE, S.CATCH, S.MACE, T.WINDUP, T.DROP, T.LAUNCH,
                 P.STUN, P.LUNGE, D.CHARGE, T.SHIELDED, T.RUNNER):
        r = of(kind)
        if len(r):
            sim.buff[r] = 1800.0
            sim.speed_buff[r] = 1800.0

    # 1. HEAL: hurt + low stamina at safe range; stage from near-finished bite -> neutral.
    a = of(D.HEAL)
    k = len(a)
    if k:
        b = a + n
        heading = torch.rand(k) * 2 * torch.pi
        way = torch.stack([torch.cos(heading), torch.zeros(k), torch.sin(heading)], 1)
        sim.pos[a] = 0.0
        sim.pos[b] = way * (18.0 + torch.rand(k) * 12.0)[:, None]
        sim.vel[a], sim.vel[b] = 0.0, 0.0
        sim.on_ground[a], sim.on_ground[b] = True, True
        facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
        sim.yaw[a] = facing + (torch.rand(k) - 0.5) * 60.0
        sim.yaw[b] = facing + 180.0
        sim.pitch[a], sim.pitch[b] = 0.0, 0.0
        sim.health[a] = 3.0 + torch.rand(k) * 8.0
        sim.health[b] = 20.0
        sim.food[a] = 5.0 + torch.rand(k) * 11.0
        sim.hold(a, torch.randint(0, 6, (k,)))
        sim.use_kind[a], sim.use_ticks[a], sim.last[a, 7] = 0, 0.0, 0
        u = torch.rand(k)
        p_busy = 0.55 * CRUTCH
        p_hold = 0.25 * CRUTCH
        busy = a[u < p_busy]
        if len(busy):
            sim.hold(busy, APPLE)
            sim.use_kind[busy], sim.last[busy, 7] = USE_APPLE, 1
            # Half start very close to completion (26..31) so PPO feels the finish immediately.
            near_done = torch.rand(len(busy)) < 0.5
            ticks = torch.where(near_done, 26.0 + torch.rand(len(busy)) * 6.0,
                                12.0 + torch.rand(len(busy)) * 16.0)
            sim.use_ticks[busy] = torch.floor(ticks).clamp(max=31.0)
        holding = a[(u >= p_busy) & (u < p_busy + p_hold)]
        if len(holding):
            sim.hold(holding, APPLE)
        sim.history[:, a], sim.history[:, b] = sim.pos[a], sim.pos[b]

    # 2. BLOCK: incoming Density smash; force blocking when wind/pearl are unavailable.
    a = of(P.BLOCK)
    k = len(a)
    if k:
        b = a + n
        heading = torch.rand(k) * 2 * torch.pi
        way = torch.stack([torch.cos(heading), torch.zeros(k), torch.sin(heading)], 1)
        sim.pos[a] = 0.0
        sim.pos[b] = way * (torch.rand(k) * 2.0)[:, None]
        sim.pos[b, 1] = 6.0 + torch.rand(k) * 10.0
        sim.vel[a], sim.vel[b] = 0.0, 0.0
        sim.on_ground[a], sim.on_ground[b] = True, False
        facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
        sim.yaw[a] = facing + (torch.rand(k) - 0.5) * 40.0
        sim.yaw[b] = facing + 180.0
        sim.pitch[a], sim.pitch[b] = -30.0 + torch.rand(k) * 30.0, 80.0
        sim.health[a], sim.health[b] = 20.0, 20.0
        sim.hold(b, DENSITY)
        sim.hold(a, torch.randint(0, 6, (k,)))
        sim.use_kind[a], sim.use_ticks[a], sim.last[a, 7] = 0, 0.0, 0
        no_escape = some(a, 0.7)
        sim.wind_cd[no_escape] = 10.0
        sim.pearl_cd[no_escape] = 20.0
        no_wind = some(no_escape, 0.6)
        sim.winds[no_wind] = 0.0
        sim.pearls[no_wind] = 0.0
        pre_shield = some(a, 0.4 * CRUTCH)
        sim.hold(pre_shield, SHIELD)
        up = some(pre_shield, 0.4)
        sim.use_kind[up], sim.last[up, 7] = USE_SHIELD, 1
        sim.use_ticks[up] = torch.floor(torch.rand(len(up)) * 6.0)
        sim.history[:, a], sim.history[:, b] = sim.pos[a], sim.pos[b]

    # 3. GRAPPLE: two-tier aerial targets (close/rising 6-14b + high 14-28b).
    a = of(P.GRAPPLE)
    k = len(a)
    if k:
        b = a + n
        heading = torch.rand(k) * 2 * torch.pi
        way = torch.stack([torch.cos(heading), torch.zeros(k), torch.sin(heading)], 1)
        high_tier = torch.rand(k) < 0.45
        flat = torch.where(high_tier, 2.5 + torch.rand(k) * 8.0, 1.5 + torch.rand(k) * 5.0)
        sim.pos[a] = 0.0
        sim.pos[b] = way * flat[:, None]
        sim.pos[b, 1] = torch.where(high_tier, 14.0 + torch.rand(k) * 14.0,
                                    6.0 + torch.rand(k) * 8.0)
        sim.vel[a] = 0.0
        sim.vel[b] = 0.0
        sim.vel[b, 1] = torch.where(high_tier, torch.rand(k) * 1.0, 0.45 + torch.rand(k) * 0.9)
        sim.on_ground[a], sim.on_ground[b] = True, False
        sim.impulse_y[b] = 0.0
        facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
        sim.yaw[a] = facing + (torch.rand(k) - 0.5) * 40.0
        sim.yaw[b] = facing + 180.0
        sim.pitch[a], sim.pitch[b] = 0.0, 45.0
        sim.health[a], sim.health[b] = 20.0, 20.0
        sim.hold(a, torch.randint(0, 6, (k,)))
        pre_pearl = some(a, 0.6 * CRUTCH)
        if len(pre_pearl):
            sim.hold(pre_pearl, PEARL)
            aimed = some(pre_pearl, 0.7)
            if len(aimed):
                y_err, p_err = aim_error(sim.pos[aimed + n] - sim.pos[aimed],
                                         sim.yaw[aimed], torch.zeros(len(aimed)))
                sim.yaw[aimed] += y_err + (torch.rand(len(aimed)) - 0.5) * 8.0
                sim.pitch[aimed] = (p_err + (torch.rand(len(aimed)) - 0.5) * 10.0).clamp(-89.0, 0.0)
        sim.history[:, a], sim.history[:, b] = sim.pos[a], sim.pos[b]

    # 4. CATCH: physics-exact straight-up pearl catch (pitch in [-90, -85], wait 4-6t -> 100%).
    a = of(S.CATCH)
    k = len(a)
    if k:
        b = a + n
        heading = torch.rand(k) * 2 * torch.pi
        way = torch.stack([torch.cos(heading), torch.zeros(k), torch.sin(heading)], 1)
        sim.pos[a] = 0.0
        sim.pos[b] = way * (8.0 + torch.rand(k) * 18.0)[:, None]
        sim.vel[a], sim.vel[b] = 0.0, 0.0
        sim.on_ground[a], sim.on_ground[b] = True, True
        facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
        sim.yaw[a], sim.yaw[b] = facing, facing + 180.0
        sim.health[a], sim.health[b] = 20.0, 20.0
        sim.pitch[a] = 0.0
        sim.pearl_on[a] = False
        sim.pearl_cd[a] = 0.0
        sim.use_cd[a] = 0.0
        sim.hold(a, torch.randint(0, 6, (k,)))

        u = torch.rand(k)
        p_aloft = 0.30 * CRUTCH
        p_ready = 0.35 * CRUTCH
        ready = a[(u >= p_aloft) & (u < p_aloft + p_ready)]
        if len(ready):
            sim.hold(ready, PEARL)
            sim.pitch[ready] = -90.0 + torch.rand(len(ready)) * 5.0

        aloft = a[u < p_aloft]
        m = len(aloft)
        if m:
            # Launch straight up [-90, -86] and advance 4..6 ticks so right-clicking WIND hits 100%.
            pitch_deg = -90.0 + torch.rand(m) * 4.0
            pitch = torch.deg2rad(pitch_deg)
            yaw = torch.deg2rad(sim.yaw[aloft])
            look = torch.stack([-torch.sin(yaw) * torch.cos(pitch), -torch.sin(pitch),
                                torch.cos(yaw) * torch.cos(pitch)], 1)
            p_pos = sim.pos[aloft] + torch.tensor([0.0, 1.52, 0.0])
            p_vel = look * 1.5
            age_ticks = torch.randint(4, 7, (m,))
            for t in range(6):
                step_mask = t < age_ticks
                if step_mask.any():
                    p_vel[step_mask, 1] -= 0.03
                    p_vel[step_mask] *= 0.99
                    p_pos[step_mask] += p_vel[step_mask]
            sim.pearl_on[aloft] = True
            sim.pearl_pos[aloft] = p_pos
            sim.pearl_vel[aloft] = p_vel
            sim.pearl_cd[aloft] = (20.0 - age_ticks.float()).clamp(min=0.0)
            sim.use_cd[aloft] = 0.0
            sim.hold(aloft, WIND)
            sim.pitch[aloft] = (pitch_deg + (torch.rand(m) - 0.5) * 2.0).clamp(-90.0, -84.0)
        sim.history[:, a], sim.history[:, b] = sim.pos[a], sim.pos[b]

    # 5. BREW: include post-totem scenarios (unbuffed, no totem, medium-low HP).
    a = of(T.BREW)
    post_totem = some(a, 0.4)
    if len(post_totem):
        sim.totem[post_totem] = False
        sim.buff[post_totem] = 0.0
        sim.speed_buff[post_totem] = 0.0
        sim.health[post_totem] = 6.0 + torch.rand(len(post_totem)) * 8.0


class SelfPlay(S.SelfPlay):
    def __init__(self, arenas, bonus=0.0, league=()):
        super().__init__(arenas, bonus, league)
        zero = lambda: torch.zeros(arenas)
        self.gm_steep = zero()
        self.gm_track = zero()
        self.gm_catch = zero()
        self.gm_catch_smash = zero()
        self.gm_grapple_throw = zero()
        self.gm_grapple_near = zero()
        self.gm_grapple_tp = zero()
        self.gm_grapple_hit = zero()
        self.gm_eat_ticks = zero()
        self.gm_ate = zero()
        self.gm_block_ticks = zero()
        self.gm_blocked = zero()
        self.gm_dual_buff = zero()
        self.gm_wind_big = zero()
        self.gm_since_catch = torch.full((arenas,), 1000.0)
        self.gm_since_gpearl = torch.full((arenas,), 1000.0)
        self.gm_best_pdist = torch.full((arenas,), 8.0)

        sim, prev_step = self.sim, self.sim.step

        def watched(action):
            n = arenas
            health = sim.health[:n].clone()
            opp_y = sim.pos[n:, 1].clone()
            flat = torch.sqrt((sim.pos[n:, 0] - sim.pos[:n, 0]) ** 2
                              + (sim.pos[n:, 2] - sim.pos[:n, 2]) ** 2)
            pearl_was_on = sim.pearl_on[:n].clone()
            was_eating = sim.use_kind[:n] == USE_APPLE
            pearls = sim.stats["pearl_throws"][:n].clone()
            catches = sim.stats["pearl_catches"][:n].clone()
            smashes = sim.stats["smashes"][:n].clone()
            bigs = sim.stats["big_smashes"][:n].clone()
            hits = sim.stats["melee_hits"][:n].clone()
            apples = sim.stats["apples_eaten"][:n].clone()
            blocks = sim.stats["shield_blocks"][:n].clone()
            fall_before = sim.fall[:n].clone()

            result = prev_step(action)

            first = sim.age <= 1
            for name in ("gm_steep", "gm_track", "gm_catch", "gm_catch_smash",
                         "gm_grapple_throw", "gm_grapple_near", "gm_grapple_tp", "gm_grapple_hit",
                         "gm_eat_ticks", "gm_ate", "gm_block_ticks", "gm_blocked",
                         "gm_dual_buff", "gm_wind_big"):
                setattr(self, name, torch.where(first, 0.0, getattr(self, name)))
            self.gm_since_catch = torch.where(first, 1000.0, self.gm_since_catch + 1)
            self.gm_since_gpearl = torch.where(first, 1000.0, self.gm_since_gpearl + 1)
            self.gm_best_pdist = torch.where(first, 8.0, self.gm_best_pdist)

            threw_pearl = sim.stats["pearl_throws"][:n] > pearls
            self.gm_best_pdist = torch.where(threw_pearl, 8.0, self.gm_best_pdist)

            # ---- A. Full Straight-Up Pearl Catch -> High Density Smash ----
            in_catch = self.kinds == S.CATCH
            steep_pearl = (threw_pearl & (sim.pitch[:n] <= -82.0) & (sim.winds[:n] > 0)
                           & (sim.wind_cd[:n] <= 0) & (in_catch | (flat > 8.0))
                           & (self.gm_steep < 1.0))
            self.gm_steep += steep_pearl.float()

            p_rel = sim.pearl_pos[:n] - (sim.pos[:n] + torch.tensor([0.0, 1.62, 0.0]))
            tracking = (sim.pearl_on[:n] & (p_rel[:, 1] > 1.0) & (sim.pitch[:n] <= -82.0)
                        & (sim.slot[:n] == WIND) & (self.gm_track < 0.9))
            self.gm_track += 0.18 * tracking.float()

            caught = (sim.stats["pearl_catches"][:n] > catches) & (self.gm_catch < 2.0)
            self.gm_catch += caught.float()
            self.gm_since_catch = torch.where(caught, 0.0, self.gm_since_catch)

            post_smash = ((sim.stats["smashes"][:n] > smashes) & (self.gm_since_catch <= 120)
                          & (fall_before > 10.0) & (sim.slot[:n] == DENSITY)
                          & (self.gm_catch_smash < 2.0))
            self.gm_catch_smash += post_smash.float()
            self.gm_since_catch = torch.where(post_smash, 1000.0, self.gm_since_catch)

            # Shorten CATCH drill so rushing melee doesn't beat pearl-catching.
            short_catch = in_catch & (sim.age >= 130) & (sim.health[:n] > 0) & (sim.health[n:] > 0)
            sim.age[short_catch] = sim.max_ticks
            self.healed += 4.0 * (short_catch & (self.gm_catch > 0)).float()

            # ---- B. Aerial Pearl Grapple (with smooth closest-approach shaping) ----
            in_grapple = self.kinds == P.GRAPPLE
            rel_now = sim.pos[n:] - sim.pos[:n]
            yaw_err, _ = aim_error(rel_now, sim.yaw[:n], sim.pitch[:n])
            g_throw = (threw_pearl & (opp_y > 4.0) & (sim.pitch[:n] < -15.0)
                       & (yaw_err.abs() < 25.0) & (self.gm_grapple_throw < 1.0))
            self.gm_grapple_throw += g_throw.float()
            self.gm_since_gpearl = torch.where(g_throw, 0.0, self.gm_since_gpearl)

            opp_center = sim.pos[n:] + torch.tensor([0.0, 0.9, 0.0])
            pearl_to_opp = (sim.pearl_pos[:n] - opp_center).norm(dim=1)
            air_flight = sim.pearl_on[:n] & (sim.pos[n:, 1] > 4.0)
            improved = torch.where(air_flight, (self.gm_best_pdist - pearl_to_opp).clamp(min=0.0), 0.0)
            self.gm_best_pdist = torch.where(air_flight,
                                             torch.minimum(self.gm_best_pdist, pearl_to_opp),
                                             self.gm_best_pdist)
            g_near_gain = (improved / 8.0) * (self.gm_grapple_near < 1.5).float()
            self.gm_grapple_near += g_near_gain

            g_tp = (pearl_was_on & ~sim.pearl_on[:n] & ~(sim.stats["pearl_catches"][:n] > catches)
                    & (sim.pos[:n, 1] > 3.0) & (sim.pos[n:, 1] > 3.0)
                    & (rel_now.norm(dim=1) < 4.5) & (self.gm_grapple_tp < 2.0))
            self.gm_grapple_tp += g_tp.float()

            g_hit = ((sim.stats["melee_hits"][:n] > hits) & (self.gm_since_gpearl <= 60)
                     & (opp_y > 4.0) & (self.gm_grapple_hit < 2.0))
            self.gm_grapple_hit += g_hit.float()
            self.gm_since_gpearl = torch.where(g_hit, 1000.0, self.gm_since_gpearl)

            # End GRAPPLE drill at 75 ticks so ignoring the pearl to fight on the ground can't pay.
            short_g = in_grapple & (sim.age >= 75) & (sim.health[:n] > 0) & (sim.health[n:] > 0)
            sim.age[short_g] = sim.max_ticks
            self.healed += 4.0 * (short_g & (self.gm_grapple_tp > 0)).float()

            # ---- C. Golden Apple: cancel triple-counting from train_drills (+3) + train_super (+2) ----
            # Keep total apple bonus moderate (+3.0 in HEAL drill, +1.2 in real PLAY) so the bot
            # eats when hurt & safe without farming apples into timeouts!
            ate = (sim.stats["apples_eaten"][:n] > apples) & (health < 14.0)
            in_heal = self.kinds == D.HEAL
            apple_adjust = torch.where(in_heal, -2.0 * ate.float(), -3.8 * ate.float())
            cancelled = (was_eating & (sim.use_kind[:n] != USE_APPLE) & ~ate
                         & in_heal & (health < 14.0) & (flat > 8.0))

            # ---- D. Defensive Shield Block vs Diving Mace ----
            yaw = torch.deg2rad(sim.yaw[:n])
            facing = (-torch.sin(yaw) * rel_now[:, 0] + torch.cos(yaw) * rel_now[:, 2]) >= -0.2
            coming = (sim.fall[n:] > 1.5) & (rel_now[:, 1] > 1.0) & (rel_now.norm(dim=1) < 15.0)
            guard = ((sim.use_kind[:n] == USE_SHIELD) & (sim.use_ticks[:n] >= 5)
                     & coming & facing & (self.gm_block_ticks < 0.6))
            self.gm_block_ticks += 0.06 * guard.float()
            # Keep block bonus focused on BLOCK drill + capped 1 in PLAY so it doesn't turtle.
            blocked = ((sim.stats["shield_blocks"][:n] > blocks)
                       & torch.where(self.kinds == P.BLOCK, self.gm_blocked < 2.0,
                                     self.gm_blocked < 0.5))
            self.gm_blocked += blocked.float()

            # ---- E. Dual Potion Buff + Windup Big Smash ----
            dual = ((sim.buff[:n] > 600.0) & (sim.speed_buff[:n] > 600.0)
                    & (sim.fetched[:n] < 0) & (self.gm_dual_buff < 1.0))
            self.gm_dual_buff += dual.float()
            wind_big = ((sim.stats["big_smashes"][:n] > bigs)
                        & (self.kinds == T.WINDUP) & (self.gm_wind_big < 2.0))
            self.gm_wind_big += wind_big.float()

            # Move train_super's unscaled mace-choice shaping into bonus-scaled self.extra
            # so pure-combat polish (--bonus 0) optimizes purely for winning and damage.
            self.healed = self.healed - 1.2 * self.choice
            self.extra = self.extra + (
                1.5 * self.choice
                + 1.2 * steep_pearl.float() + 0.18 * tracking.float()
                + 4.0 * caught.float() + 6.0 * post_smash.float()
                + 0.5 * g_throw.float() + 1.8 * g_near_gain
                + 4.5 * g_tp.float() + 4.0 * g_hit.float()
                + apple_adjust - 0.6 * cancelled.float()
                + 0.06 * guard.float() + 1.5 * blocked.float()
                + 2.5 * dual.float() + 2.0 * wind_big.float()
            )
            return result

        sim.step = watched

    def step_wait(self):
        if DET_OPP > 0.0 and hasattr(self, "opponents"):
            orig_act = T.act

            def mixed_act(policy, obs, deterministic=False):
                if deterministic or torch.rand(1).item() < DET_OPP:
                    return orig_act(policy, obs, deterministic=True)
                return orig_act(policy, obs, deterministic=False)

            T.act = mixed_act
            try:
                return super().step_wait()
            finally:
                T.act = orig_act
        return super().step_wait()


T.prop, T.set_up_drills, T.SelfPlay = prop, set_up_drills, SelfPlay

if __name__ == "__main__":
    T.main()
