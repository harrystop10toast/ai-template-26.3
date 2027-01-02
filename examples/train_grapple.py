#!/usr/bin/env python3
"""
Unscripted pearl-grapple fine-tune.

The policy still chooses every key. Drills only start an airborne opponent.
Observation already carries drag/gravity intercept error. A teleport is paid
only when a thrown pearl actually lands on that player. Full fights tax an
airborne throw that misses the intercept, so a floor teleport is not free.

    ./venv/bin/python3 examples/train_grapple.py --model pvprl_arsenal_grapple.zip \
        --league pvprl_arsenal_before_grapple.zip
"""
import os

import torch

import train_arsenal as T
import train_sword as SW
from arsenal_sim import IDLE, PEARL, PITCH_BINS, SWORD, YAW_BINS
from pearl_intercept import intercept

# Distinct from pearl 39 and pressure 35..38
EASY, MID, HARD = 40, 41, 42
STAGE = int(os.environ.get("GRAPPLE_STAGE", "1"))

if STAGE <= 1:
    extra = {EASY: 0.10, MID: 0.06, HARD: 0.04}
elif STAGE == 2:
    extra = {EASY: 0.05, MID: 0.07, HARD: 0.05}
else:
    extra = {EASY: 0.03, MID: 0.05, HARD: 0.06}

BASE = {
    **{k: v * 0.58 for k, v in SW.BASE_SWORD_DRILLS.items()},
    **extra,
}
scale = SW.GM.PT.G.DRILL_SCALE
total = sum(BASE.values())
cap = min(0.50, total) * scale
SHARES = {k: v * (cap / total) for k, v in BASE.items()}
T.DRILL_SHARES = SHARES

prev_prop, prev_set_up = SW.prop, SW.set_up_drills
MISS = float(os.environ.get("GRAPPLE_MISS", "0.12"))
AIM = float(os.environ.get("GRAPPLE_AIM", "0.22"))


def prop(kind, sim, rows):
    if kind not in (EASY, MID, HARD):
        return prev_prop(kind, sim, rows)
    keys = torch.tensor(IDLE).repeat(len(rows), 1)
    T.look_at(sim, rows, keys, most=20.0)
    age = sim.age[rows % sim.n]
    if kind == EASY:
        keys[:, 1] = 1
        keys[:, 0] = 1
    else:
        keys[:, 1] = torch.where(((age // 8) + rows) % 2 == 0, 0, 2)
        keys[:, 0] = 1
    keys[:, 4] = SWORD + 1
    return keys


def _place(sim, a, n, flat_lo, flat_hi, high_lo, high_hi, yaw_span, pitch_mode,
           strafe, pearl_hand):
    k = len(a)
    b = a + n
    heading = torch.rand(k) * 2 * torch.pi
    way = torch.stack([torch.cos(heading), torch.zeros(k), torch.sin(heading)], 1)
    side = torch.stack([-way[:, 2], torch.zeros(k), way[:, 0]], 1)
    flat = flat_lo + torch.rand(k) * (flat_hi - flat_lo)
    high = high_lo + torch.rand(k) * (high_hi - high_lo)
    sim.pos[a] = 0.0
    sim.pos[b] = way * flat[:, None]
    sim.pos[b, 1] = high
    sim.vel[a], sim.vel[b] = 0.0, 0.0
    sim.vel[b, 1] = 0.12 + torch.rand(k) * (0.25 if pitch_mode == "easy" else 0.80)
    sim.vel[b] += side * ((torch.rand(k) - 0.5) * strafe)[:, None]
    sim.on_ground[a], sim.on_ground[b] = True, False
    sim.impulse_y[b] = 0.0
    facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
    sim.yaw[a] = facing + (torch.rand(k) - 0.5) * yaw_span
    sim.yaw[b] = facing + 180.0
    if pitch_mode == "easy":
        sim.pitch[a] = -15.0 - torch.rand(k) * 25.0
    elif pitch_mode == "mid":
        look = torch.rand(k)
        sim.pitch[a] = torch.where(look < 0.45, -10.0 - torch.rand(k) * 35.0,
                                   (torch.rand(k) - 0.5) * 40.0)
    else:
        look = torch.rand(k)
        sim.pitch[a] = torch.where(look < 0.40, 25.0 + torch.rand(k) * 50.0,
                                   torch.where(look < 0.70, -20.0 - torch.rand(k) * 30.0,
                                               (torch.rand(k) - 0.5) * 50.0))
    sim.pitch[b] = 15.0
    sim.health[a], sim.health[b] = 20.0, 20.0
    hand = torch.where(torch.rand(k) < pearl_hand, torch.full((k,), PEARL),
                       torch.randint(0, 6, (k,)))
    sim.hold(a, hand)
    sim.hold(b, SWORD)
    sim.history[:, a], sim.history[:, b] = sim.pos[a], sim.pos[b]


def set_up_drills(sim, kinds, arenas):
    prev_set_up(sim, kinds, arenas)
    T.DRILL_SHARES = SHARES
    n = sim.n
    a = torch.nonzero(arenas & (kinds == EASY)).flatten()
    if len(a):
        _place(sim, a, n, 2.8, 6.0, 6.5, 11.0, 24.0, "easy", 0.06, 0.85)
    a = torch.nonzero(arenas & (kinds == MID)).flatten()
    if len(a):
        _place(sim, a, n, 4.0, 9.0, 7.0, 16.0, 70.0, "mid", 0.40, 0.55)
    a = torch.nonzero(arenas & (kinds == HARD)).flatten()
    if len(a):
        _place(sim, a, n, 5.0, 12.0, 8.0, 20.0, 140.0, "hard", 0.55, 0.45)


def _lead(sim, n, yaw, pitch):
    rel = sim.pos[n:] - sim.pos[:n]
    return intercept(rel, sim.vel[:n], sim.on_ground[:n], sim.vel[n:],
                     sim.on_ground[n:], yaw, pitch)


class SelfPlay(SW.SelfPlay):
    def __init__(self, arenas, bonus=0.0, league=()):
        super().__init__(arenas, bonus, league)
        zero = lambda: torch.zeros(arenas)
        self.pg_err = torch.full((arenas,), 180.0)
        self.pg_tp = zero()
        self.pg_hit = zero()
        self.pg_since = torch.full((arenas,), 1000.0)
        self.pg_player = zero()
        sim, prev_step = self.sim, self.sim.step

        def watched(action):
            n = arenas
            pearls = sim.stats["pearl_throws"][:n].clone()
            catches = sim.stats["pearl_catches"][:n].clone()
            hits = sim.stats["melee_hits"][:n].clone()
            was_on = sim.pearl_on[:n].clone()
            yaw_after = sim.yaw[:n] + torch.tensor(YAW_BINS)[action[:n, 8]]
            pitch_after = (sim.pitch[:n] + torch.tensor(PITCH_BINS)[action[:n, 9]]).clamp(-90.0, 90.0)
            before = _lead(sim, n, yaw_after, pitch_after)
            err_before = before["yaw_err"].abs() + before["pitch_err"].abs()
            result = prev_step(action)

            first = sim.age <= 1
            self.pg_err = torch.where(first, torch.full((n,), 180.0), self.pg_err)
            self.pg_tp = torch.where(first, 0.0, self.pg_tp)
            self.pg_hit = torch.where(first, 0.0, self.pg_hit)
            self.pg_since = torch.where(first, 1000.0, self.pg_since + 1)
            self.pg_player = torch.where(first, 0.0, self.pg_player)

            threw = sim.stats["pearl_throws"][:n] > pearls
            player_hit = sim.stats["pearl_player_hits"][:n] > self.pg_player
            self.pg_player = sim.stats["pearl_player_hits"][:n].clone()
            self.pg_since = torch.where(threw, 0.0, self.pg_since)

            after = _lead(sim, n, sim.yaw[:n], sim.pitch[:n])
            err_after = after["yaw_err"].abs() + after["pitch_err"].abs()
            opp_air = (~sim.on_ground[n:]) | (sim.pos[n:, 1] > 3.0)
            ready = opp_air & ~sim.pearl_on[:n] & (sim.pearl_cd[:n] <= 0) & (sim.pearls[:n] > 0)
            drill = (self.kinds == EASY) | (self.kinds == MID) | (self.kinds == HARD)
            # Fight states also have to line the intercept; isolated drills are not enough.
            aiming = ready
            gain = torch.where(aiming, (self.pg_err - err_after).clamp(min=0.0, max=30.0), 0.0)
            self.pg_err = torch.where(aiming, err_after, self.pg_err)

            landed = was_on & ~sim.pearl_on[:n]
            caught = sim.stats["pearl_catches"][:n] > catches
            tele = (player_hit & ~caught & (self.pg_tp < 3.0))
            near = (landed & ~caught & (sim.pos[:n, 1] > 3.0) & (sim.pos[n:, 1] > 3.0)
                    & ((sim.pos[n:] - sim.pos[:n]).norm(dim=1) < 4.5) & (self.pg_tp < 3.0))
            tele = tele | near
            self.pg_tp += tele.float()

            follow = ((sim.stats["melee_hits"][:n] > hits) & (self.pg_since <= 60)
                      & (sim.pos[n:, 1] > 3.0) & (self.pg_hit < 2.0) & (self.pg_tp > 0))
            self.pg_hit += follow.float()

            # Floor teleports still happen; they are not a successful grapple.
            unaimed = threw & opp_air & ((err_before > 22.0) | (before["miss"] > 1.6)
                                         | (before["pitch_err"].abs() > 12.0))
            lined_throw = threw & opp_air & (err_before < 14.0) & (before["miss"] < 1.2)
            floor = landed & ~caught & ~tele & (sim.pos[:n, 1] <= 0.5) & opp_air
            wait_ok = aiming & (err_after > 18.0) & ~threw
            fight_unaimed = unaimed & ~drill
            fight_floor = floor & ~drill

            short = drill & (sim.age >= 100) & (sim.health[:n] > 0) & (sim.health[n:] > 0)
            sim.age[short] = sim.max_ticks

            tele_only = os.environ.get("GRAPPLE_TELE_ONLY", "0") == "1"
            if tele_only:
                self.extra = self.extra + 3.5 * tele.float() + 1.2 * follow.float()
                self.healed = self.healed + 0.25 * tele.float()
            else:
                self.extra = self.extra + (
                    AIM * gain
                    + 0.10 * (aiming & after["lined"]).float()
                    + 4.0 * tele.float()
                    + 1.6 * follow.float()
                    + 0.45 * lined_throw.float()
                    + 0.04 * wait_ok.float()
                )
                self.healed = (self.healed
                               + 0.45 * tele.float()
                               + 0.18 * follow.float()
                               - MISS * (unaimed & drill).float()
                               - 0.70 * MISS * fight_unaimed.float()
                               - 0.45 * MISS * (floor & drill).float()
                               - 0.55 * MISS * fight_floor.float()
                               + 2.8 * (short & (self.pg_tp > 0)).float())
            return result

        sim.step = watched


T.prop, T.set_up_drills, T.SelfPlay = prop, set_up_drills, SelfPlay

if __name__ == "__main__":
    T.main()
