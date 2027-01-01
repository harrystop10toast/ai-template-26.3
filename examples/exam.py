#!/usr/bin/env python3
"""
Can the bot do each technique? Puts it in the situation that calls for one, many times over,
and counts how often it pulls it off within 15 seconds (lunge travel: 3).

    ./venv/bin/python3 examples/exam.py MODEL.zip
"""
import sys

import torch
from stable_baselines3 import PPO

import train_arsenal as T
import train_drills as D
import train_pro as P
import train_super as S
from arsenal_sim import BREACH, DENSITY, SPEAR, ArsenalSim


def sit(policy, kind, n=400):
    sim = ArsenalSim(n)
    sim.reset(torch.ones(n, dtype=torch.bool), varied=False)
    sim.late[:] = 0.1
    T.set_up_drills(sim, torch.full((n,), kind), torch.ones(n, dtype=torch.bool))
    alive = torch.ones(n, dtype=torch.bool)
    done_it = torch.zeros(n, dtype=torch.bool)
    since_pearl = torch.full((n,), 1000.0)
    # Travelling has to happen at once to mean anything.
    for _ in range(60 if kind == P.LUNGE else 300):
        obs = sim.observation()
        theirs = T.prop(kind, sim, torch.arange(n, 2 * n))
        stats = {k: v[:n].clone() for k, v in sim.stats.items()}
        height_before = sim.fall[:n].clone()
        held, health = sim.attr_slot[:n].clone(), sim.health[:n].clone()
        gap, height = (sim.pos[n:] - sim.pos[:n]).norm(dim=1), sim.pos[n:, 1].clone()
        _, done, _ = sim.step(torch.cat([T.act(policy, obs[:n]), theirs]))
        up = lambda name: sim.stats[name][:n] > stats[name]
        since_pearl = torch.where(up("pearl_throws"), 0.0, since_pearl + 1)
        now = {P.LUNGE: up("lunges") & (held != SPEAR) & (gap > 7.0),
               P.STUN: up("stun_slams"), P.BLOCK: up("shield_blocks"),
               P.GRAPPLE: up("melee_hits") & (since_pearl <= 60) & (height > 4.0),
               D.HEAL: up("apples_eaten") & (health < 14.0), D.CHARGE: up("charge_hits"),
               T.DROP: up("smashes"), T.WINDUP: up("big_smashes"),
               T.SHIELDED: up("stun_slams") | up("melee_hits"),
               S.CATCH: up("pearl_catches"), S.MACE: up("smashes") & (sim.slot[:n] == DENSITY)
               & (height_before > 6.0)}[kind]
        done_it |= now & alive
        alive &= ~done
        if not alive.any():
            break
    return float(done_it.float().mean())


def main(path):
    torch.set_num_threads(2)
    torch.manual_seed(5)
    policy = PPO.load(path, device="cpu").policy
    for name, kind in (("lunge travel within 3 seconds", P.LUNGE), ("stun slam", P.STUN),
                       ("shield block", P.BLOCK), ("pearl grapple", P.GRAPPLE),
                       ("eat golden apple when hurt", D.HEAL), ("spear charge hit", D.CHARGE),
                       ("mace smash from above", T.DROP),
                       ("big smash from a wind charge", T.WINDUP),
                       ("get through a raised shield", T.SHIELDED),
                       ("catch own pearl with wind", S.CATCH),
                       ("density used for a high smash", S.MACE)):
        print(f"{name:30s} {sit(policy, kind):.0%}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
