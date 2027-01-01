#!/usr/bin/env python3
"""Compares the saved spear / mace bots head to head and keeps the strongest one."""
import shutil
import sys
from pathlib import Path

import torch
from stable_baselines3 import PPO

from arsenal_sim import ArsenalSim
from train_arsenal import act, evaluate


@torch.no_grad()
def duel(a, b, arenas=1000):
    sim = ArsenalSim(arenas)
    sim.reset(torch.ones(arenas, dtype=torch.bool), varied=False)
    done_all = torch.zeros(arenas, dtype=torch.bool)
    out = torch.zeros(arenas)
    for _ in range(sim.max_ticks):
        obs = sim.observation()
        _, done, winner = sim.step(torch.cat([act(a, obs[:arenas]), act(b, obs[arenas:])]))
        new = done & ~done_all
        out[new] = winner[new]
        done_all |= done
        if done_all.all():
            break
    return float((out > 0).float().mean()), float((out < 0).float().mean())


def main():
    torch.set_num_threads(6)
    paths = [p for p in map(Path, sys.argv[1:]) if p.exists()]
    bots = {p.name: PPO.load(str(p), device="cpu").policy for p in paths}
    score = {name: 0.0 for name in bots}
    names = list(bots)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            win, loss = duel(bots[a], bots[b])
            score[a] += win - loss
            score[b] += loss - win
            print(f"{a} vs {b}: {win:.0%} won, {loss:.0%} lost", flush=True)
    for name, policy in bots.items():
        for kind, result in evaluate(policy, arenas=500).items():
            print(name, "vs", kind, {k: round(v, 2) for k, v in result.items()}, flush=True)
    best = max(score, key=score.get)
    shutil.copy(next(p for p in paths if p.name == best), "pvprl_arsenal_best_ppo.zip")
    print(f"strongest: {best} (copied to pvprl_arsenal_best_ppo.zip)")


if __name__ == "__main__":
    main()
