#!/usr/bin/env python3
"""
Sword-technique report: jump-crit breach swaps, charged hits, sprint resets,
and a head-to-head against another checkpoint.

    ./venv/bin/python3 examples/exam_sword.py MODEL.zip [OPPONENT.zip]
"""
import sys

import torch
from stable_baselines3 import PPO

import train_arsenal as T
from arsenal_sim import SWORD, ArsenalSim
from night_report import duel


@torch.no_grad()
def fight_stats(policy, arenas=400, ticks=400):
    sim = ArsenalSim(arenas)
    sim.reset(torch.ones(arenas, dtype=torch.bool), varied=False)
    sim.late[:] = 0.08
    sim.hold(torch.arange(sim.m), SWORD)
    totals = {k: 0.0 for k in ("melee_hits", "crits", "crit_breach_swaps",
                               "sprint_hits", "charged_hits", "breach_swaps", "damage")}
    done_all = torch.zeros(arenas, dtype=torch.bool)
    for _ in range(ticks):
        obs = sim.observation()
        _, done, _ = sim.step(torch.cat([
            T.act(policy, obs[:arenas], temperature=0.3),
            T.act(policy, obs[arenas:], temperature=0.3),
        ]))
        new = done & ~done_all
        if new.any():
            for k in totals:
                totals[k] += float(sim.stats[k][:arenas][new].sum())
        done_all |= done
        if done_all.all():
            break
    left = ~done_all
    if left.any():
        for k in totals:
            totals[k] += float(sim.stats[k][:arenas][left].sum())
    fights = float(arenas)
    hits = max(totals["melee_hits"], 1.0)
    return {
        "hits": totals["melee_hits"] / fights,
        "crits": totals["crits"] / fights,
        "crit_breach": totals["crit_breach_swaps"] / fights,
        "sprint_hits": totals["sprint_hits"] / fights,
        "charged_share": totals["charged_hits"] / hits,
        "crit_share": totals["crits"] / hits,
        "breach": totals["breach_swaps"] / fights,
        "damage": totals["damage"] / fights,
    }


@torch.no_grad()
def crit_exam(policy, n=300, deterministic=False):
    sim = ArsenalSim(n)
    sim.reset(torch.ones(n, dtype=torch.bool), varied=False)
    sim.late[:] = 0.1
    heading = torch.rand(n) * 2 * torch.pi
    way = torch.stack([torch.cos(heading), torch.zeros(n), torch.sin(heading)], 1)
    sim.pos[:n] = 0.0
    sim.pos[n:] = way * (1.8 + torch.rand(n) * 1.2)[:, None]
    facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
    sim.yaw[:n], sim.yaw[n:] = facing, facing + 180.0
    sim.hold(torch.arange(n), SWORD)
    sim.buff[:], sim.speed_buff[:] = 1800.0, 1800.0
    sim.history[:, :n], sim.history[:, n:] = sim.pos[:n], sim.pos[n:]
    done_it = torch.zeros(n, dtype=torch.bool)
    alive = torch.ones(n, dtype=torch.bool)
    for _ in range(180):
        obs = sim.observation()
        prev = sim.stats["crit_breach_swaps"][:n].clone()
        theirs = T.prop(T.APPROACH, sim, torch.arange(n, 2 * n))
        _, done, _ = sim.step(torch.cat([
            T.act(policy, obs[:n], deterministic=deterministic, temperature=0.3),
            theirs,
        ]))
        done_it |= (sim.stats["crit_breach_swaps"][:n] > prev) & alive
        alive &= ~done
        if not alive.any():
            break
    return float(done_it.float().mean())


def main():
    torch.set_num_threads(4)
    path = sys.argv[1]
    policy = PPO.load(path, device="cpu").policy
    print(f"=== Sword exam: {path} ===")
    stats = fight_stats(policy)
    for k, v in stats.items():
        print(f"{k:16s} {v:.3f}")
    print(f"{'crit exam stoch':16s} {crit_exam(policy, deterministic=False):.0%}")
    print(f"{'crit exam det':16s} {crit_exam(policy, deterministic=True):.0%}")
    if len(sys.argv) > 2:
        other = PPO.load(sys.argv[2], device="cpu").policy
        win, loss = duel(policy, other, arenas=400)
        print(f"vs {sys.argv[2]}: {win:.0%} won, {loss:.0%} lost")


if __name__ == "__main__":
    main()
