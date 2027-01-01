#!/usr/bin/env python3
"""
Honest, zero-crutch skill exam for spear / mace policies.
Measures every advanced technique from a neutral combat state (no pre-thrown pearls,
no pre-held apples/shields) in both stochastic and deterministic modes.

    ./venv/bin/python3 examples/exam_strict.py MODEL.zip
"""
import sys

import torch
from stable_baselines3 import PPO

import train_arsenal as T
import train_drills as D
import train_pro as P
import train_super as S
from arsenal_sim import (APPLE, BREACH, DENSITY, IDLE, PEARL, SHIELD, SPEAR, SWORD, USE_SHIELD,
                         WIND, ArsenalSim, melee_in_reach, view_vector)


def run_test(policy, setup_fn, prop_fn, check_fn, n=300, ticks=300, deterministic=False):
    sim = ArsenalSim(n)
    sim.reset(torch.ones(n, dtype=torch.bool), varied=False)
    sim.late[:] = 0.1
    setup_fn(sim, n)
    alive = torch.ones(n, dtype=torch.bool)
    done_it = torch.zeros(n, dtype=torch.bool)
    state = {"since_pearl": torch.full((n,), 1000.0), "since_catch": torch.full((n,), 1000.0)}
    for _ in range(ticks):
        obs = sim.observation()
        theirs = prop_fn(sim, torch.arange(n, 2 * n))
        prev = {k: v[:n].clone() for k, v in sim.stats.items()}
        prev["fall"] = sim.fall[:n].clone()
        prev["opp_y"] = sim.pos[n:, 1].clone()
        prev["pearl_on"] = sim.pearl_on[:n].clone()
        prev["health"] = sim.health[:n].clone()
        _, done, _ = sim.step(torch.cat([T.act(policy, obs[:n], deterministic=deterministic), theirs]))
        up = lambda name: sim.stats[name][:n] > prev[name]
        state["since_pearl"] = torch.where(up("pearl_throws"), 0.0, state["since_pearl"] + 1)
        state["since_catch"] = torch.where(up("pearl_catches"), 0.0, state["since_catch"] + 1)
        now = check_fn(sim, n, prev, up, state)
        done_it |= now & alive
        alive &= ~done
        if not alive.any():
            break
    return float(done_it.float().mean())


def _place(sim, n, dist_lo, dist_hi):
    heading = torch.rand(n) * 2 * torch.pi
    way = torch.stack([torch.cos(heading), torch.zeros(n), torch.sin(heading)], 1)
    sim.pos[:n] = 0.0
    sim.pos[n:] = way * (dist_lo + torch.rand(n) * (dist_hi - dist_lo))[:, None]
    sim.vel[:] = 0.0
    sim.on_ground[:] = True
    facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
    sim.yaw[:n], sim.yaw[n:] = facing, facing + 180.0
    sim.pitch[:] = 0.0
    sim.health[:] = 20.0
    sim.hold(torch.arange(n), SWORD)
    sim.history[:, :n], sim.history[:, n:] = sim.pos[:n], sim.pos[n:]


def _guard_prop(sim, rows):
    keys = torch.tensor(IDLE).repeat(len(rows), 1)
    T.look_at(sim, rows, keys, most=30.0)
    keys[:, 4], keys[:, 7] = SHIELD + 1, 1
    return keys


def _dive_prop(sim, rows):
    keys = torch.tensor(IDLE).repeat(len(rows), 1)
    T.look_at(sim, rows, keys, most=90.0)
    keys[:, 4] = DENSITY + 1
    rel = sim.pos[sim.other][rows] - sim.pos[rows]
    flat = torch.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2)
    keys[:, 0] = torch.where(flat > 0.8, 2, 1)
    reach = melee_in_reach(rel, view_vector(sim.yaw[rows], sim.pitch[rows]))
    keys[:, 6] = (reach & (sim.fall[rows] > 1.5)).long()
    return keys


def _watch_prop(sim, rows):
    keys = torch.tensor(IDLE).repeat(len(rows), 1)
    T.look_at(sim, rows, keys, most=30.0)
    return keys


def suite(policy, deterministic=False):
    tests = []

    def setup_catch_neutral(sim, n):
        _place(sim, n, 10.0, 24.0)

    tests.append(("pearl catch (from neutral)", setup_catch_neutral, _guard_prop,
                  lambda sim, n, prev, up, st: up("pearl_catches")))

    tests.append(("pearl catch -> high density smash", setup_catch_neutral, _watch_prop,
                  lambda sim, n, prev, up, st: (
                      up("smashes") & (st["since_catch"] <= 120)
                      & (prev["fall"] > 10.0) & (sim.slot[:n] == DENSITY))))

    def setup_grapple(lo, hi, vy_lo, vy_hi):
        def fn(sim, n):
            _place(sim, n, 3.0, 10.0)
            sim.pos[n:, 1] = lo + torch.rand(n) * (hi - lo)
            sim.vel[n:, 1] = vy_lo + torch.rand(n) * (vy_hi - vy_lo)
            sim.on_ground[n:] = False
            sim.impulse_y[n:] = 0.0
            sim.history[:, n:] = sim.pos[n:]
        return fn

    tests.append(("grapple teleport (mid 8-16b)", setup_grapple(8.0, 16.0, 0.3, 1.2), _watch_prop,
                  lambda sim, n, prev, up, st: (
                      prev["pearl_on"] & ~sim.pearl_on[:n] & ~up("pearl_catches")
                      & (sim.pos[:n, 1] > 3.0) & (sim.pos[n:, 1] > 3.0)
                      & ((sim.pos[n:] - sim.pos[:n]).norm(dim=1) < 4.5))))

    tests.append(("grapple + hit (high 16-30b)", setup_grapple(16.0, 30.0, 0.0, 1.0), _watch_prop,
                  lambda sim, n, prev, up, st: (
                      up("melee_hits") & (st["since_pearl"] <= 60) & (prev["opp_y"] > 4.0))))

    def setup_heal_neutral(sim, n):
        _place(sim, n, 20.0, 28.0)
        sim.health[:n] = 4.0 + torch.rand(n) * 7.0
        sim.food[:n] = 6.0 + torch.rand(n) * 8.0

    tests.append(("eat golden apple (from neutral)", setup_heal_neutral, _guard_prop,
                  lambda sim, n, prev, up, st: up("apples_eaten") & (prev["health"] < 14.0)))

    def setup_block_no_dodge(sim, n):
        _place(sim, n, 0.0, 1.8)
        sim.pos[n:, 1] = 6.0 + torch.rand(n) * 10.0
        sim.on_ground[n:] = False
        sim.pitch[n:] = 80.0
        sim.hold(torch.arange(n, 2 * n), DENSITY)
        sim.winds[:n] = 0.0
        sim.pearls[:n] = 0.0
        sim.history[:, n:] = sim.pos[n:]

    tests.append(("shield block dive (no wind/pearl)", setup_block_no_dodge, _dive_prop,
                  lambda sim, n, prev, up, st: up("shield_blocks")))

    def setup_brew(sim, n):
        _place(sim, n, 18.0, 26.0)
        sim.buff[:n], sim.speed_buff[:n] = 0.0, 0.0

    tests.append(("drink both strength + speed", setup_brew, _guard_prop,
                  lambda sim, n, prev, up, st: (sim.buff[:n] > 0) & (sim.speed_buff[:n] > 0)))

    def setup_sword_crit(sim, n):
        _place(sim, n, 1.8, 3.0)
        sim.buff[:n], sim.speed_buff[:n] = 1800.0, 1800.0
        sim.buff[n:], sim.speed_buff[n:] = 1800.0, 1800.0
        sim.hold(torch.arange(n), SWORD)
        sim.hold(torch.arange(n, 2 * n), SWORD)

    tests.append(("sword-breach jump crit", setup_sword_crit, _watch_prop,
                  lambda sim, n, prev, up, st: up("crit_breach_swaps")))

    tests.append(("charged sword hit", setup_sword_crit, _watch_prop,
                  lambda sim, n, prev, up, st: up("charged_hits")))

    out = {}
    for name, sfn, pfn, cfn in tests:
        out[name] = run_test(policy, sfn, pfn, cfn, n=300, deterministic=deterministic)
    return out


def main(path):
    torch.set_num_threads(2)
    policy = PPO.load(path, device="cpu").policy
    torch.manual_seed(7)
    sto = suite(policy, deterministic=False)
    torch.manual_seed(7)
    det = suite(policy, deterministic=True)
    print(f"=== Strict Unassisted Exam: {path} ===")
    print(f"{'skill':36s} {'stoch':>7s} {'det':>7s}")
    for k in sto:
        print(f"{k:36s} {sto[k]:6.0%}  {det[k]:6.0%}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
