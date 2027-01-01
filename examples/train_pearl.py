#!/usr/bin/env python3
"""
Pearl-grapple fine-tune on top of the sword champion.

The champion throws pearls often while looking away from the other player, and
rarely looks up at an airborne target, so the pearl hits the floor. This stage keeps the learner unscripted:
the drill only starts an airborne opponent, and the policy still presses every key.
A hit is paid only when a thrown pearl actually teleports onto that player.

    ./venv/bin/python3 examples/train_pearl.py --model pvprl_arsenal_pearl.zip \
        --league pvprl_arsenal_before_pearl.zip
"""
import os

import torch

import train_arsenal as T
import train_sword as SW
from arsenal_sim import IDLE, PEARL, PITCH_BINS, SWORD, YAW_BINS, aim_error

# Distinct from pressure 35..38
GRAPPLE = 39

BASE_PEARL_DRILLS = {
    **{k: v * 0.62 for k, v in SW.BASE_SWORD_DRILLS.items()},
    GRAPPLE: 0.140,
}

scale = SW.GM.PT.G.DRILL_SCALE
total = sum(BASE_PEARL_DRILLS.values())
cap = min(0.55, total) * scale
SHARES = {k: v * (cap / total) for k, v in BASE_PEARL_DRILLS.items()}
T.DRILL_SHARES = SHARES

prev_prop, prev_set_up = SW.prop, SW.set_up_drills
MISS = float(os.environ.get("PEARL_MISS", "0.04"))


def prop(kind, sim, rows):
    if kind != GRAPPLE:
        return prev_prop(kind, sim, rows)
    keys = torch.tensor(IDLE).repeat(len(rows), 1)
    T.look_at(sim, rows, keys, most=25.0)
    age = sim.age[rows % sim.n]
    keys[:, 1] = torch.where(((age // 10) + rows) % 2 == 0, 0, 2)
    keys[:, 4] = SWORD + 1
    return keys


def set_up_drills(sim, kinds, arenas):
    prev_set_up(sim, kinds, arenas)
    T.DRILL_SHARES = SHARES
    n = sim.n
    a = torch.nonzero(arenas & (kinds == GRAPPLE)).flatten()
    if len(a) == 0:
        return
    b = a + n
    k = len(a)
    heading = torch.rand(k) * 2 * torch.pi
    way = torch.stack([torch.cos(heading), torch.zeros(k), torch.sin(heading)], 1)
    side = torch.stack([-way[:, 2], torch.zeros(k), way[:, 0]], 1)
    close = torch.rand(k) < 0.60
    flat = torch.where(close, 3.0 + torch.rand(k) * 4.5, 5.0 + torch.rand(k) * 7.0)
    high = torch.where(close, 7.0 + torch.rand(k) * 7.0, 8.0 + torch.rand(k) * 12.0)
    sim.pos[a] = 0.0
    sim.pos[b] = way * flat[:, None]
    sim.pos[b, 1] = high
    sim.vel[a], sim.vel[b] = 0.0, 0.0
    sim.vel[b, 1] = 0.15 + torch.rand(k) * 0.85
    sim.vel[b] += side * ((torch.rand(k) - 0.5) * 0.55)[:, None]
    sim.on_ground[a], sim.on_ground[b] = True, False
    sim.impulse_y[b] = 0.0
    facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
    # Mix easy looks with the live habit of looking down or away.
    wide = torch.rand(k) < 0.35
    sim.yaw[a] = facing + torch.where(wide, (torch.rand(k) - 0.5) * 140.0,
                                      (torch.rand(k) - 0.5) * 36.0)
    sim.yaw[b] = facing + 180.0
    look = torch.rand(k)
    sim.pitch[a] = torch.where(look < 0.30, 35.0 + torch.rand(k) * 50.0,
                               torch.where(look < 0.55, -20.0 - torch.rand(k) * 30.0,
                                           (torch.rand(k) - 0.5) * 30.0))
    sim.pitch[b] = 20.0
    sim.health[a], sim.health[b] = 20.0, 20.0
    sim.hold(a, torch.where(torch.rand(k) < 0.5, PEARL, torch.randint(0, 6, (k,))))
    sim.hold(b, SWORD)
    sim.history[:, a], sim.history[:, b] = sim.pos[a], sim.pos[b]


class SelfPlay(SW.SelfPlay):
    def __init__(self, arenas, bonus=0.0, league=()):
        super().__init__(arenas, bonus, league)
        zero = lambda: torch.zeros(arenas)
        self.pg_best = torch.full((arenas,), 99.0)
        self.pg_near = zero()
        self.pg_tp = zero()
        self.pg_hit = zero()
        self.pg_since = torch.full((arenas,), 1000.0)
        self.pg_lead = torch.full((arenas,), 180.0)
        sim, prev_step = self.sim, self.sim.step

        def watched(action):
            n = arenas
            pearls = sim.stats["pearl_throws"][:n].clone()
            catches = sim.stats["pearl_catches"][:n].clone()
            hits = sim.stats["melee_hits"][:n].clone()
            was_on = sim.pearl_on[:n].clone()
            rel = sim.pos[n:] - sim.pos[:n]
            yaw_after = sim.yaw[:n] + torch.tensor(YAW_BINS)[action[:n, 8]]
            pitch_after = (sim.pitch[:n] + torch.tensor(PITCH_BINS)[action[:n, 9]]).clamp(-90.0, 90.0)
            yaw_err, pitch_err = aim_error(rel, yaw_after, pitch_after)
            result = prev_step(action)

            first = sim.age <= 1
            self.pg_best = torch.where(first, torch.full((n,), 99.0), self.pg_best)
            self.pg_near = torch.where(first, 0.0, self.pg_near)
            self.pg_tp = torch.where(first, 0.0, self.pg_tp)
            self.pg_hit = torch.where(first, 0.0, self.pg_hit)
            self.pg_since = torch.where(first, 1000.0, self.pg_since + 1)
            self.pg_lead = torch.where(first, torch.full((n,), 180.0), self.pg_lead)

            threw = sim.stats["pearl_throws"][:n] > pearls
            self.pg_since = torch.where(threw, 0.0, self.pg_since)
            self.pg_best = torch.where(threw, torch.full((n,), 99.0), self.pg_best)

            # Lead point the pearl has to meet: opponent motion plus drop over flight time.
            dist = rel.norm(dim=1).clamp(min=1.0)
            tof = (dist / 1.46).clamp(1.0, 22.0)
            pred = rel.clone()
            pred[:, 0] += sim.vel[n:, 0] * tof
            pred[:, 2] += sim.vel[n:, 2] * tof
            pred_y = (sim.pos[n:, 1] + sim.vel[n:, 1] * tof - 0.038 * tof * tof).clamp(min=0.5)
            pred[:, 1] = pred_y - sim.pos[:n, 1] + 0.014 * tof * tof
            lead_yaw, lead_pitch = aim_error(pred, yaw_after, pitch_after)
            lead_err = lead_yaw.abs() + lead_pitch.abs()

            opp_air = sim.pos[n:, 1] > 4.0
            aiming = (self.kinds == GRAPPLE) & opp_air & ~sim.pearl_on[:n] & (sim.pearl_cd[:n] <= 0)
            aim_gain = torch.where(aiming, (self.pg_lead - lead_err).clamp(min=0.0, max=25.0), 0.0)
            self.pg_lead = torch.where(aiming, lead_err, self.pg_lead)
            opp_center = sim.pos[n:] + torch.tensor([0.0, 0.9, 0.0])
            pearl_gap = (sim.pearl_pos[:n] - opp_center).norm(dim=1)
            flying = sim.pearl_on[:n] & opp_air
            improved = torch.where(flying, (self.pg_best - pearl_gap).clamp(min=0.0), 0.0)
            self.pg_best = torch.where(flying, torch.minimum(self.pg_best, pearl_gap), self.pg_best)
            near = flying & (self.pg_near < 1.6)
            self.pg_near += (improved / 8.0) * near.float()

            landed = was_on & ~sim.pearl_on[:n]
            caught = sim.stats["pearl_catches"][:n] > catches
            tele = (landed & ~caught & (sim.pos[:n, 1] > 3.0) & opp_air
                    & ((sim.pos[n:] - sim.pos[:n]).norm(dim=1) < 4.5) & (self.pg_tp < 2.0))
            self.pg_tp += tele.float()

            follow = ((sim.stats["melee_hits"][:n] > hits) & (self.pg_since <= 60)
                      & opp_air & (self.pg_hit < 2.0) & (self.pg_tp > 0))
            self.pg_hit += follow.float()

            unaimed = threw & opp_air & ((pitch_after > -8.0) | (yaw_err.abs() > 22.0)
                                         | (pitch_err.abs() > 18.0) | (lead_pitch.abs() > 16.0))
            floor = landed & ~caught & ~tele & (sim.pos[:n, 1] <= 0.4) & opp_air

            drill = self.kinds == GRAPPLE
            short = drill & (sim.age >= 90) & (sim.health[:n] > 0) & (sim.health[n:] > 0)
            sim.age[short] = sim.max_ticks

            lined = aiming & (lead_yaw.abs() < 12.0) & (lead_pitch.abs() < 10.0)
            self.extra = self.extra + (
                0.12 * aim_gain
                + 0.08 * lined.float()
                + 1.1 * (improved / 8.0) * near.float()
                + 3.2 * tele.float()
                + 2.0 * follow.float()
            )
            self.healed = (self.healed
                           + 0.35 * tele.float()
                           + 0.20 * follow.float()
                           - MISS * unaimed.float()
                           - 0.5 * MISS * floor.float()
                           + 2.5 * (short & (self.pg_tp > 0)).float())
            return result

        sim.step = watched


T.prop, T.set_up_drills, T.SelfPlay = prop, set_up_drills, SelfPlay

if __name__ == "__main__":
    T.main()
