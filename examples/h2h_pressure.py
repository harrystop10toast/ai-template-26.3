#!/usr/bin/env python3
"""
Head-to-head fights between two spear / mace zips. Prints win / loss rates and
does not copy anything onto the champion files.

    ./venv/bin/python3 examples/h2h_pressure.py CANDIDATE.zip CHAMPION.zip
"""
import sys

import torch
from stable_baselines3 import PPO

from arsenal_sim import ArsenalSim
from train_arsenal import act


@torch.no_grad()
def duel(a, b, arenas=1000, temperature=1.0, deterministic=False):
    sim = ArsenalSim(arenas)
    sim.reset(torch.ones(arenas, dtype=torch.bool), varied=False)
    sim.late[:] = 0.1
    done_all = torch.zeros(arenas, dtype=torch.bool)
    out = torch.zeros(arenas)
    for _ in range(sim.max_ticks):
        obs = sim.observation()
        left = act(a, obs[:arenas], deterministic=deterministic, temperature=temperature)
        right = act(b, obs[arenas:], deterministic=deterministic, temperature=temperature)
        _, done, winner = sim.step(torch.cat([left, right]))
        new = done & ~done_all
        out[new] = winner[new]
        done_all |= done
        if done_all.all():
            break
    return float((out > 0).float().mean()), float((out < 0).float().mean()), float((out == 0).float().mean())


def main():
    torch.set_num_threads(6)
    left, right = sys.argv[1], sys.argv[2]
    arenas = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    a = PPO.load(left, device="cpu").policy
    b = PPO.load(right, device="cpu").policy
    for label, kwargs in (
        ("temp 1.0", {"temperature": 1.0}),
        ("temp 0.3", {"temperature": 0.3}),
        ("argmax", {"deterministic": True, "temperature": 0.0}),
    ):
        torch.manual_seed(11)
        win, loss, draw = duel(a, b, arenas=arenas, **kwargs)
        print(f"{left} vs {right} [{label}]: {win:.1%} won, {loss:.1%} lost, {draw:.1%} draw",
              flush=True)


if __name__ == "__main__":
    main()
