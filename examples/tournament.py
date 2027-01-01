#!/usr/bin/env python3
"""
Head-to-head round-robin tournament (both stochastic and deterministic play) across
checkpoints, plus combat-style stats vs each other and vs scripted opponents.

    ./venv/bin/python3 examples/tournament.py MODEL1.zip MODEL2.zip ...
"""
import sys
from pathlib import Path

import torch
from stable_baselines3 import PPO

from arsenal_sim import ArsenalSim
from train_arsenal import act, evaluate


@torch.no_grad()
def duel(a, b, arenas=400, deterministic=False):
    sim = ArsenalSim(arenas)
    sim.reset(torch.ones(arenas, dtype=torch.bool), varied=False)
    sim.late[:] = 0.1
    done_all = torch.zeros(arenas, dtype=torch.bool)
    out = torch.zeros(arenas)
    stats_a = {k: torch.zeros(arenas) for k in sim.STATS}
    for _ in range(sim.max_ticks):
        obs = sim.observation()
        act_a = act(a, obs[:arenas], deterministic=deterministic)
        act_b = act(b, obs[arenas:], deterministic=deterministic)
        _, done, winner = sim.step(torch.cat([act_a, act_b]))
        new = done & ~done_all
        out[new] = winner[new]
        for k in stats_a:
            stats_a[k][new] = sim.stats[k][:arenas][new]
        done_all |= done
        if done_all.all():
            break
    return (float((out > 0).float().mean()), float((out < 0).float().mean()),
            {k: float(v.mean()) for k, v in stats_a.items()})


def main():
    torch.set_num_threads(6)
    paths = [p for p in map(Path, sys.argv[1:]) if p.exists()]
    bots = {p.name: PPO.load(str(p), device="cpu").policy for p in paths}
    names = list(bots)
    for mode, det in (("STOCHASTIC", False), ("DETERMINISTIC", True)):
        print(f"\n=== {mode} ROUND-ROBIN (400 fights/pair) ===", flush=True)
        score = {n: 0.0 for n in names}
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                w, l, st = duel(bots[a], bots[b], arenas=400, deterministic=det)
                score[a] += w - l
                score[b] += l - w
                print(f"{a:38s} vs {b:38s}: {w:4.0%}-{l:4.0%} | "
                      f"smash {st['smashes']:.1f} big {st['big_smashes']:.2f} "
                      f"catch {st['pearl_catches']:.2f} blk {st['shield_blocks']:.1f} "
                      f"gap {st['apples_eaten']:.2f} buf {st['buffs']:.2f}", flush=True)
        ranked = sorted(score.items(), key=lambda kv: -kv[1])
        print("Ranking:", [(k, round(v, 3)) for k, v in ranked], flush=True)


if __name__ == "__main__":
    main()
