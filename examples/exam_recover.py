#!/usr/bin/env python3
"""Measure look recovery, reverse-turn rate, and leftover sword skills.

    ./venv/bin/python3 examples/exam_recover.py MODEL.zip [BASELINE.zip]
"""
import sys

import torch
from stable_baselines3 import PPO

from arsenal_sim import ArsenalSim, YAW_BINS, aim_error
from night_report import duel
from train_arsenal import act, evaluate


@torch.no_grad()
def recover_stats(policy, arenas=400, ticks=80, deterministic=True, temp=0.0):
    sim = ArsenalSim(arenas, max_ticks=ticks)
    sim.reset(torch.ones(arenas, dtype=torch.bool), varied=False)
    n = arenas
    heading = torch.rand(n) * 2 * torch.pi
    way = torch.stack([torch.cos(heading), torch.zeros(n), torch.sin(heading)], 1)
    sim.pos[:n] = 0.0
    sim.pos[n:] = way * (3.0 + torch.rand(n) * 10.0)[:, None]
    facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
    sim.yaw[:n] = facing + torch.where(torch.rand(n) < 0.5, -1.0, 1.0) * (90.0 + torch.rand(n) * 90.0)
    sim.yaw[n:] = facing + 180.0
    sim.pitch[:n] = (torch.rand(n) - 0.5) * 40.0
    sim.history[:] = sim.pos
    recovered = torch.zeros(n, dtype=torch.bool)
    recover_tick = torch.full((n,), float(ticks))
    reverse = 0
    jitter = 0
    lost = 0
    total = 0
    last_yaw = torch.zeros(n)
    for t in range(ticks):
        obs = sim.observation()
        keys = act(policy, obs[:n], deterministic=deterministic, temperature=temp)
        opp = act(policy, obs[n:], deterministic=True)
        yaw = torch.tensor(YAW_BINS)[keys[:, 8]]
        rel = sim.pos[n:] - sim.pos[:n]
        err = aim_error(rel, sim.yaw[:n], sim.pitch[:n])
        aim = err[0].abs() + err[1].abs()
        turned = (yaw * last_yaw < -8.0) & (yaw.abs() >= 10.0)
        reverse += int(turned.sum())
        jitter += int((turned & (aim < 22.0)).sum())
        last_yaw = yaw
        lost += int((aim > 45.0).sum())
        newly = (~recovered) & (aim < 18.0)
        recover_tick[newly] = float(t)
        recovered |= newly
        total += n
        sim.step(torch.cat([keys, opp]))
    return {
        "recover": float(recovered.float().mean()),
        "recover_tick": float(recover_tick.mean()),
        "reverse": reverse / total,
        "jitter": jitter / total,
        "lost": lost / total,
    }


def report(path):
    policy = PPO.load(path, device="cpu").policy
    det = recover_stats(policy, deterministic=True)
    sampled = recover_stats(policy, deterministic=False, temp=0.3)
    fight = evaluate(policy, arenas=400)
    print(path)
    print("  recover det ", {k: round(v, 3) for k, v in det.items()})
    print("  recover t0.3", {k: round(v, 3) for k, v in sampled.items()})
    print("  vs sword/spear/tank",
          {k: round(fight[k]["win"], 3) for k in ("sword", "spear", "tank")})
    return policy


def main():
    torch.set_num_threads(6)
    paths = sys.argv[1:]
    if not paths:
        raise SystemExit("usage: exam_recover.py MODEL.zip [BASELINE.zip]")
    bots = [report(p) for p in paths]
    if len(bots) == 2:
        win, loss = duel(bots[0], bots[1], arenas=800)
        print(f"h2h {paths[0]} vs {paths[1]}: {win:.1%} won, {loss:.1%} lost")


if __name__ == "__main__":
    main()
