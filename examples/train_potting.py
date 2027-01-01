#!/usr/bin/env python3
"""
Clean self-potting + Grandmaster combat RL training (builds on train_grandmaster.py).

Enforces disciplined, high-duration self-potting in BOTH focused drills (start-of-fight +
close-range post-totem disengage-and-re-pot) AND live PFSP league self-play:
  - Pot ONLY when Strength II or Speed II is missing (<40 ticks).
  - Create safe distance first (>=7.5 blocks) before splashing; never splash near opponent.
  - Splash directly at feet (+85..+90 deg) or straight up (-90..-85 deg) for maximum (~1800t)
    duration.
  - Penalize accidentally buffing the opponent, potting too close (<6.5b), or wasting a
    potion when already buffed (>200t) — kept active even in polish (--pot-guard).

Environment knobs:
    SMOOTH=0.0
    CRUTCH=0.0
    DRILL_SCALE=0.20    fraction of arenas on drills (rest is pure PFSP league self-play)
    DET_OPP=0.6         fraction of league opponents acting deterministically
    POT_GUARD=1.0       permanent anti-bad-pot discipline weight (active in every stage!)
"""
import os

import torch

import train_arsenal as T
import train_grandmaster as G
from arsenal_sim import BUFF_TICKS, IDLE, SWORD, USE_APPLE

POT_GUARD = float(os.environ.get("POT_GUARD", "1.0"))

# Rebalance drills: prioritize BREW (clean start-of-fight & post-totem disengage-and-pot!)
# plus light retention of HEAL, BLOCK, TANK, DYNAMIC while spending 75-85% in pure league play.
REBUFF = 19
POT_DRILLS = {
    T.BREW: 0.08,
    REBUFF: 0.08,
    G.D.HEAL: 0.03,
    G.P.BLOCK: 0.03,
    T.DYNAMIC: 0.05,
    T.TANK: 0.03,
}
scale = G.DRILL_SCALE
total = sum(POT_DRILLS.values())
SHARES = {k: v * scale for k, v in POT_DRILLS.items()} if total * scale <= 0.6 else {
    k: v * (0.6 / total) for k, v in POT_DRILLS.items()}
T.DRILL_SHARES = SHARES

prev_prop, prev_set_up = G.prop, G.set_up_drills


def prop(kind, sim, rows):
    if kind == REBUFF:
        # Realistic aggressive opponent after a totem pop: chases at walking/sprinting pace
        # so the learner MUST create safe space (>=8b) before splashing Strength II + Speed II!
        keys = torch.tensor(IDLE).repeat(len(rows), 1)
        T.look_at(sim, rows, keys, most=30.0)
        rel = sim.pos[sim.other][rows] - sim.pos[rows]
        flat = torch.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2)
        keys[:, 0] = torch.where(flat > 2.6, 2, 1)
        keys[:, 3] = (flat > 8.0).long()
        keys[:, 4] = SWORD + 1
        keys[:, 6] = ((sim.ticker[rows] >= 13) & (flat < 3.0)).long()
        return keys
    return prev_prop(kind, sim, rows)


def set_up_drills(sim, kinds, arenas):
    prev_set_up(sim, kinds, arenas)
    T.DRILL_SHARES = SHARES
    n = sim.n
    of = lambda kind: torch.nonzero(arenas & (kinds == kind)).flatten()

    # BREW: start-of-fight / safe range, unbuffed (both missing, or one missing).
    a = of(T.BREW)
    k = len(a)
    if k:
        b = a + n
        heading = torch.rand(k) * 2 * torch.pi
        way = torch.stack([torch.cos(heading), torch.zeros(k), torch.sin(heading)], 1)
        sim.pos[a] = 0.0
        sim.pos[b] = way * (11.0 + torch.rand(k) * 14.0)[:, None]
        sim.vel[a], sim.vel[b] = 0.0, 0.0
        sim.on_ground[a], sim.on_ground[b] = True, True
        facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
        sim.yaw[a] = facing + (torch.rand(k) - 0.5) * 40.0
        sim.yaw[b] = facing + 180.0
        sim.pitch[a], sim.pitch[b] = 0.0, 0.0
        sim.health[a], sim.health[b] = 20.0, 20.0
        u = torch.rand(k)
        sim.buff[a] = torch.where(u < 0.2, 1200.0, 0.0)
        sim.speed_buff[a] = torch.where((u >= 0.2) & (u < 0.35), 1200.0, 0.0)
        sim.buff[b], sim.speed_buff[b] = 0.0, 0.0
        sim.hold(a, torch.randint(0, 5, (k,)))
        sim.history[:, a], sim.history[:, b] = sim.pos[a], sim.pos[b]

    # REBUFF: post-totem close range (2.5..7 blocks, unbuffed, no totem) -> disengage & double pot!
    a = of(REBUFF)
    k = len(a)
    if k:
        b = a + n
        heading = torch.rand(k) * 2 * torch.pi
        way = torch.stack([torch.cos(heading), torch.zeros(k), torch.sin(heading)], 1)
        sim.pos[a] = 0.0
        sim.pos[b] = way * (2.5 + torch.rand(k) * 4.5)[:, None]
        sim.vel[a], sim.vel[b] = 0.0, 0.0
        sim.on_ground[a], sim.on_ground[b] = True, True
        facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
        sim.yaw[a] = facing + (torch.rand(k) - 0.5) * 40.0
        sim.yaw[b] = facing + 180.0
        sim.pitch[a], sim.pitch[b] = 0.0, 0.0
        sim.health[a] = 8.0 + torch.rand(k) * 12.0
        sim.health[b] = 20.0
        sim.totem[a] = False
        sim.buff[a], sim.speed_buff[a] = 0.0, 0.0
        sim.buff[b], sim.speed_buff[b] = 1800.0, 1800.0
        sim.hold(a, torch.randint(0, 5, (k,)))
        sim.history[:, a], sim.history[:, b] = sim.pos[a], sim.pos[b]


class SelfPlay(G.SelfPlay):
    def __init__(self, arenas, bonus=0.0, league=()):
        super().__init__(arenas, bonus, league)
        zero = lambda: torch.zeros(arenas)
        self.pot_reward = zero()
        self.pot_clean_str = zero()
        self.pot_clean_spd = zero()
        self.pot_dual_paid = zero()
        self.pot_opened = zero()

        sim = self.sim
        orig_splash = sim._splash

        def watched_splash(owners, at, direct):
            mine = owners < arenas
            if mine.any():
                m_own = owners[mine]
                str_me_b = sim.buff[m_own].clone()
                spd_me_b = sim.speed_buff[m_own].clone()
                str_op_b = sim.buff[m_own + arenas].clone()
                spd_op_b = sim.speed_buff[m_own + arenas].clone()
                kind = sim.brew_kind[m_own].clone()
                orig_splash(owners, at, direct)

                str_me_a = sim.buff[m_own]
                spd_me_a = sim.speed_buff[m_own]
                str_op_a = sim.buff[m_own + arenas]
                spd_op_a = sim.speed_buff[m_own + arenas]

                is_str = kind == 1
                me_b = torch.where(is_str, str_me_b, spd_me_b)
                me_a = torch.where(is_str, str_me_a, spd_me_a)
                op_gain = torch.where(is_str, str_op_a - str_op_b, spd_op_a - spd_op_b).clamp(min=0.0)
                dist = (sim.pos[m_own + arenas] - sim.pos[m_own]).norm(dim=1)

                # Penalties (always active via POT_GUARD, even when --bonus 0!):
                # 1. Accidentally buffing the opponent -> big penalty!
                bad_opp = (op_gain > 0.0).float() * -2.5
                # 2. Splashing too close during combat (<6.0 blocks) -> penalty!
                bad_close = (dist < 6.0).float() * -0.9
                # 3. Wasting a potion while already buffed (>200 ticks left) -> penalty!
                bad_waste = (me_b > 200.0).float() * -1.2
                # 4. Whiffing / terrible weak splash (<900 ticks when unbuffed) -> penalty!
                bad_weak = ((me_b < 40.0) & (me_a < 900.0)).float() * -0.8

                # Rewards for clean, safe, max-duration self-potting (duration >= 1500/1800,
                # safe dist >= 6.5, zero opponent buff, was unbuffed):
                clean = (me_b < 40.0) & (dist >= 6.5) & (op_gain <= 0.0) & (me_a >= 1500.0)
                dur_quality = ((me_a - 1400.0) / 400.0).clamp(0.0, 1.0)
                cap_ok = torch.where(is_str, self.pot_clean_str[m_own] < 2.0,
                                     self.pot_clean_spd[m_own] < 2.0)
                good_pot = (clean & cap_ok).float() * (0.6 + 0.6 * dur_quality)
                self.pot_clean_str[m_own] += (clean & is_str).float()
                self.pot_clean_spd[m_own] += (clean & ~is_str).float()

                self.pot_reward[m_own] += POT_GUARD * (bad_opp + bad_close + bad_waste + bad_weak
                                                       + good_pot)
            else:
                orig_splash(owners, at, direct)

        sim._splash = watched_splash

        prev_step = sim.step

        def watched_step(action):
            n = arenas
            self.pot_reward.zero_()
            dist_before = (sim.pos[n:] - sim.pos[:n]).norm(dim=1)
            hp_before = sim.health[:n].clone()
            abs_before = sim.absorption[:n].clone()
            food_before = sim.food[:n].clone()
            apples_before = sim.stats["apples_eaten"][:n].clone()
            result = prev_step(action)
            first = sim.age <= 1
            for name in ("pot_clean_str", "pot_clean_spd", "pot_dual_paid", "pot_opened"):
                setattr(self, name, torch.where(first, 0.0, getattr(self, name)))

            # Reward achieving BOTH high-duration Strength II + Speed II cleanly stowed!
            both_clean = ((sim.buff[:n] >= 1450.0) & (sim.speed_buff[:n] >= 1450.0)
                          & (sim.fetched[:n] < 0) & (self.pot_dual_paid < 1.0)
                          & (self.pot_clean_str > 0) & (self.pot_clean_spd > 0))
            self.pot_dual_paid += both_clean.float()
            self.pot_reward += POT_GUARD * 1.6 * both_clean.float()

            # Golden apple anti-waste discipline (active in every stage via POT_GUARD):
            # Penalize chugging golden apples when already healthy & saturated!
            # Only eat when actually hurt (hp < 16) or low food/saturation (food < 12).
            ate_now = sim.stats["apples_eaten"][:n] > apples_before
            eating_now = sim.use_kind[:n] == USE_APPLE
            already_full = (hp_before >= 18.0) & (food_before >= 14.0)
            super_full = already_full & (abs_before >= 1.5)
            wasted_apple = ate_now & already_full
            wasted_tick = eating_now & already_full
            self.pot_reward -= POT_GUARD * (
                1.6 * wasted_apple.float()
                + 1.0 * (ate_now & super_full).float()
                + 0.05 * wasted_tick.float()
                + 0.04 * (eating_now & super_full).float()
            )

            # In REBUFF drill, gently reward opening safe distance while unbuffed & close.
            dist_now = (sim.pos[n:] - sim.pos[:n]).norm(dim=1)
            need_any = (sim.buff[:n] < 40.0) | (sim.speed_buff[:n] < 40.0)
            opening = ((self.kinds == REBUFF) & need_any & (dist_before < 10.0)
                       & (self.pot_opened < 1.0))
            gain_d = torch.where(opening, (dist_now - dist_before).clamp(-0.5, 1.0) * 0.08, 0.0)
            self.pot_opened += gain_d.clamp(min=0.0)
            self.extra = self.extra + gain_d

            # Add POT_GUARD discipline directly into unscaled self.healed so it holds even when --bonus 0!
            self.healed = self.healed + self.pot_reward
            return result

        sim.step = watched_step


T.prop, T.set_up_drills, T.SelfPlay = prop, set_up_drills, SelfPlay

if __name__ == "__main__":
    T.main()
