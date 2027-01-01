#!/usr/bin/env python3
"""
Look-recovery fine-tune on top of the sword bot.

Live fights sometimes fall into a stuck state: the view snaps left and right,
the crosshair stays off the opponent, and the bot neither attacks, eats, nor pots.
This stage starts some arenas already looking away, pays a small recovery bonus,
and prices a large turn that immediately reverses.

    ./venv/bin/python3 examples/train_recover.py --model pvprl_arsenal_ppo.zip \
        --league pvprl_arsenal_before_recover.zip
"""
import os

import torch

import train_arsenal as T
import train_sword as SW
from arsenal_sim import IDLE, YAW_BINS, aim_error

# Distinct from sword ids 27..31
RECOVER = 32

BASE_RECOVER_DRILLS = {
    **{k: v * 0.70 for k, v in SW.BASE_SWORD_DRILLS.items()},
    RECOVER: 0.090,
}

scale = SW.GM.PT.G.DRILL_SCALE
total = sum(BASE_RECOVER_DRILLS.values())
cap = min(0.55, total) * scale
SHARES = {k: v * (cap / total) for k, v in BASE_RECOVER_DRILLS.items()}
T.DRILL_SHARES = SHARES

prev_prop, prev_set_up = SW.prop, SW.set_up_drills
REVERSE = float(os.environ.get("REVERSE", "0.008"))
LOST = float(os.environ.get("LOST", "0.003"))


def prop(kind, sim, rows):
    if kind == RECOVER:
        keys = torch.tensor(IDLE).repeat(len(rows), 1)
        T.look_at(sim, rows, keys, most=25.0)
        return keys
    return prev_prop(kind, sim, rows)


def set_up_drills(sim, kinds, arenas):
    prev_set_up(sim, kinds, arenas)
    T.DRILL_SHARES = SHARES
    n = sim.n
    a = torch.nonzero(arenas & (kinds == RECOVER)).flatten()
    if not len(a):
        return
    b, way = SW._place_close(sim, a, n, 2.4, 7.5)
    facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
    # Start looking well away, sometimes almost behind, so recovery has to finish.
    offset = 80.0 + torch.rand(len(a)) * 100.0
    sign = torch.where(torch.rand(len(a)) < 0.5, -1.0, 1.0)
    sim.yaw[a] = facing + sign * offset
    sim.pitch[a] = (torch.rand(len(a)) - 0.5) * 50.0
    sim.history[:, a], sim.history[:, b] = sim.pos[a], sim.pos[b]


class SelfPlay(SW.SelfPlay):
    def __init__(self, arenas, bonus=0.0, league=()):
        super().__init__(arenas, bonus, league)
        zero = lambda: torch.zeros(arenas)
        self.rec_paid = zero()
        sim, prev_step = self.sim, self.sim.step

        def watched(action):
            n = arenas
            last_yaw = torch.tensor(YAW_BINS)[sim.last[:n, 8]]
            now_yaw = torch.tensor(YAW_BINS)[action[:n, 8]]
            rel = sim.pos[n:] - sim.pos[:n]
            yaw_err, pitch_err = aim_error(rel, sim.yaw[:n], sim.pitch[:n])
            aim = yaw_err.abs() + pitch_err.abs()
            lost = aim > 45.0
            reverse = (now_yaw * last_yaw < -8.0) & (now_yaw.abs() >= 10.0)
            # A reverse while already looking at them is the live jitter. A reverse
            # while looking away is often the correction after an overshoot.
            jitter = reverse & (aim < 22.0)
            result = prev_step(action)

            first = sim.age <= 1
            self.rec_paid = torch.where(first, 0.0, self.rec_paid)
            rel_now = sim.pos[n:] - sim.pos[:n]
            yaw_now, pitch_now = aim_error(rel_now, sim.yaw[:n], sim.pitch[:n])
            recovered = ((yaw_now.abs() + pitch_now.abs()) < 18.0) & (self.rec_paid < 1.0)
            recover_drill = self.kinds == RECOVER
            self.rec_paid += recovered.float()
            self.extra = self.extra + 1.6 * (recovered & recover_drill).float()
            # Kept in every stage, including --bonus 0, so the live loop stays expensive.
            self.healed = (self.healed - REVERSE * jitter.float()
                           - LOST * (lost & recover_drill).float())
            return result

        sim.step = watched


T.prop, T.set_up_drills, T.SelfPlay = prop, set_up_drills, SelfPlay

if __name__ == "__main__":
    T.main()
