#!/usr/bin/env python3
"""
Head-to-head between two spear / mace checkpoints, with grapple numbers. Writes nothing.

    ./venv/bin/python3 examples/h2h_grapple.py CANDIDATE.zip CHAMPION.zip --fights 4000

Each fight is run once per arena. The candidate plays first as player 0, then as player 1.
"""
from __future__ import annotations

import argparse
import math

import torch

from arsenal_sim import ACTION_DIMS, ArsenalSim
from grapple import Fighter


@torch.no_grad()
def duel(a: Fighter, b: Fighter, fights: int, temperature: float, side: int = 0,
         grapples: bool = True, seed: int = 11, lag: tuple[int, int] = (1, 4)) -> dict:
    """Results for `a`, playing as `side`."""
    torch.manual_seed(seed)
    sim = ArsenalSim(fights)
    sim.lag_low, sim.lag_high = lag
    sim.reset(torch.ones(fights, dtype=torch.bool), varied=False)
    sim.late[:] = 0.1
    mine = slice(0, fights) if side == 0 else slice(fights, None)
    theirs = slice(fights, None) if side == 0 else slice(0, fights)
    sim.aimer = a.aimer
    done_all = torch.zeros(fights, dtype=torch.bool)
    outcome = torch.zeros(fights)
    totals = dict.fromkeys(("grapples", "grapple_hits", "pearl_throws", "melee_hits", "smashes"), 0.0)
    for _ in range(sim.max_ticks):
        obs = sim.observation()
        keys = torch.empty(sim.m, len(ACTION_DIMS), dtype=torch.long)
        flags = torch.zeros(sim.m, dtype=torch.bool)
        keys[mine], flags[mine] = a.act(obs[mine], temperature, grapples)
        keys[theirs], _ = b.act(obs[theirs], temperature, grapples=False)
        _, done, winner = sim.step(keys, flags)
        new = done & ~done_all
        outcome[new] = winner[new] if side == 0 else -winner[new]
        for name in totals:
            totals[name] += float(sim.stats[name][mine][new].sum())
        done_all |= done
        if done_all.all():
            break
    win, loss = float((outcome > 0).float().mean()), float((outcome < 0).float().mean())
    return {"win": win, "loss": loss, "draw": 1.0 - win - loss,
            **{k: v / fights for k, v in totals.items()}}


def line(r: dict) -> str:
    hit = r["grapple_hits"] / r["grapples"] if r["grapples"] else 0.0
    return (f"won {r['win']:.1%} lost {r['loss']:.1%} draw {r['draw']:.1%} | pearls "
            f"{r['pearl_throws']:.1f}/fight, grapples {r['grapples']:.2f}/fight, hit {hit:.0%} | "
            f"melee {r['melee_hits']:.1f} smashes {r['smashes']:.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("candidate")
    ap.add_argument("champion")
    ap.add_argument("--fights", type=int, default=4000, help="per side and temperature")
    ap.add_argument("--no-grapple", action="store_true", help="switch the candidate's gate off")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--lag", type=int, nargs=2, default=[1, 4],
                    help="ticks late each side sees the other, as low and one past high; "
                         "the live game measures about 2")
    ap.add_argument("--temps", type=float, nargs="*", default=[1.0, 0.3, 0.0])
    args = ap.parse_args()
    torch.set_num_threads(4)
    a, b = Fighter.load(args.candidate), Fighter.load(args.champion)
    for temperature in args.temps:
        for side in (0, 1):
            r = duel(a, b, args.fights, temperature, side, not args.no_grapple, args.seed + side,
                     tuple(args.lag))
            margin = r["win"] - r["loss"]
            spread = math.sqrt(max(r["win"] + r["loss"] - margin ** 2, 1e-9) / args.fights)
            name = "argmax" if temperature == 0 else f"temp {temperature}"
            print(f"[{name}, player {side}] {line(r)} | margin {margin:+.1%} "
                  f"({margin / spread:+.0f} sd)", flush=True)


if __name__ == "__main__":
    main()
