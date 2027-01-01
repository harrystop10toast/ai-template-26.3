#!/usr/bin/env python3
"""
train_drills.py plus drills for the advanced techniques the bot rarely used: travelling with
lunge swaps, stun slams, shield blocks and the pearl grapple. Same options.

The drills only set up a situation and pay when the technique works (scaled by --bonus);
the policy still presses every key.
"""
import torch

import train_arsenal as T
import train_drills as D
from arsenal_sim import (BREACH, DENSITY, IDLE, PEARL, SHIELD, SPEAR, SWORD, USE_SHIELD,
                         melee_in_reach, view_vector)

LUNGE, STUN, BLOCK, GRAPPLE = 13, 14, 15, 16
NEW = {LUNGE: 0.07, STUN: 0.05, BLOCK: 0.05, GRAPPLE: 0.04}
for shares in (D.ORIGINAL, D.EXTRA):
    for kind in shares:
        shares[kind] *= 0.75
D.EXTRA.update(NEW)
T.DRILL_SHARES = {**D.ORIGINAL, **D.EXTRA}

previous_prop, previous_set_up = T.prop, T.set_up_drills


def prop(kind, sim, rows):
    if kind == LUNGE:                       # runs away
        return previous_prop(T.RUNNER, sim, rows)
    if kind == STUN:                        # hides behind the shield
        return previous_prop(T.SHIELDED, sim, rows)
    if kind not in (BLOCK, GRAPPLE):
        return previous_prop(kind, sim, rows)
    keys = torch.tensor(IDLE).repeat(len(rows), 1)
    T.look_at(sim, rows, keys, most=30.0)
    keys[:, 4] = DENSITY + 1
    if kind == BLOCK:                       # comes down on the learner with the mace
        rel = sim.pos[sim.other][rows] - sim.pos[rows]
        flat = torch.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2)
        keys[:, 0] = torch.where(flat > 1.0, 2, 1)
        reach = melee_in_reach(rel, view_vector(sim.yaw[rows], sim.pitch[rows]))
        keys[:, 6] = (reach & (sim.fall[rows] > 1.5)).long()
    return keys


def set_up_drills(sim, kinds, arenas):
    previous_set_up(sim, kinds, arenas)
    T.DRILL_SHARES = {**D.ORIGINAL, **D.EXTRA}
    n = sim.n
    for kind in NEW:
        a = torch.nonzero(arenas & (kinds == kind)).flatten()
        k = len(a)
        if k == 0:
            continue
        b = a + n
        heading = torch.rand(k) * 2 * torch.pi
        way = torch.stack([torch.cos(heading), torch.zeros(k), torch.sin(heading)], 1)
        near, spread = {LUNGE: (16.0, 20.0), STUN: (0.0, 2.5), BLOCK: (0.0, 2.5),
                        GRAPPLE: (3.0, 10.0)}[kind]
        sim.pos[a] = 0.0
        sim.pos[b] = way * (near + torch.rand(k) * spread)[:, None]
        sim.vel[a], sim.vel[b] = 0.0, 0.0
        sim.on_ground[a], sim.on_ground[b] = True, True
        facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
        sim.yaw[a] = facing + (torch.rand(k) - 0.5) * 60.0
        sim.yaw[b] = facing + (0.0 if kind == LUNGE else 180.0)
        sim.pitch[a], sim.pitch[b] = 0.0, 0.0
        sim.health[a], sim.health[b] = 20.0, 20.0
        if kind == LUNGE:               # something quick in hand, the spear put away
            sim.hold(a, torch.randint(SWORD, BREACH + 1, (k,)))
        elif kind == STUN:              # already above a raised shield
            sim.pos[a, 1] = 5.0 + torch.rand(k) * 10.0
            sim.on_ground[a] = False
            sim.pitch[a] = 40.0 + torch.rand(k) * 50.0
            sim.hold(a, torch.randint(SWORD, BREACH + 1, (k,)))
            sim.hold(b, SHIELD)
            sim.use_kind[b], sim.use_ticks[b] = USE_SHIELD, 5.0
        elif kind == BLOCK:             # someone is coming down with a mace
            sim.pos[b, 1] = 6.0 + torch.rand(k) * 10.0
            sim.on_ground[b] = False
            sim.pitch[b] = 80.0
            sim.hold(b, DENSITY)
            sim.hold(a, torch.where(torch.rand(k) < 0.5, SHIELD, torch.randint(0, 5, (k,))))
        else:                           # the other is high overhead: pearl up to them
            sim.pos[b, 1] = 16.0 + torch.rand(k) * 16.0
            sim.vel[b, 1] = torch.rand(k) * 1.0
            sim.on_ground[b] = False
            sim.impulse_y[b] = 0.0          # thrown up by a wind charge: lands unhurt
            sim.hold(a, torch.where(torch.rand(k) < 0.5, PEARL, torch.randint(0, 5, (k,))))
        sim.history[:, a], sim.history[:, b] = sim.pos[a], sim.pos[b]


class SelfPlay(D.SelfPlay):
    def __init__(self, arenas, bonus=0.0, league=()):
        super().__init__(arenas, bonus, league)
        self.lunged = torch.zeros(arenas)           # bonuses paid this fight
        self.blocked = torch.zeros(arenas)
        self.since_pearl = torch.full((arenas,), 1000.0)
        sim, step = self.sim, self.sim.step

        def watched(action):
            n = arenas
            stat = lambda name: sim.stats[name][:n].clone()
            lunges, stuns, blocks = stat("lunges"), stat("stun_slams"), stat("shield_blocks")
            pearls, hits = stat("pearl_throws"), stat("melee_hits")
            held = sim.attr_slot[:n].clone()
            gap = (sim.pos[n:] - sim.pos[:n]).norm(dim=1)
            height = sim.pos[n:, 1].clone()
            result = step(action)
            first = sim.age <= 1
            self.lunged = torch.where(first, 0.0, self.lunged)
            self.blocked = torch.where(first, 0.0, self.blocked)
            self.since_pearl = torch.where(first, 1000.0, self.since_pearl + 1)
            # Travel: a lunge off a quicker item while the other is far off.
            travel = (sim.stats["lunges"][:n] > lunges) & (held != SPEAR) & (gap > 7.0)
            travel &= self.lunged < 4
            self.lunged += travel.float()
            closed = (gap - (sim.pos[n:] - sim.pos[:n]).norm(dim=1)).clamp(-2.0, 2.0)
            block = (sim.stats["shield_blocks"][:n] > blocks) & (self.blocked < 2)
            self.blocked += block.float()
            self.since_pearl = torch.where(sim.stats["pearl_throws"][:n] > pearls, 0.0,
                                           self.since_pearl)
            grapple = ((sim.stats["melee_hits"][:n] > hits) & (self.since_pearl <= 60)
                       & (height > 4.0))
            self.since_pearl = torch.where(grapple, 1000.0, self.since_pearl)
            self.extra = self.extra + (
                0.8 * travel.float() + 0.04 * torch.where(self.kinds == LUNGE, closed, 0.0)
                + 2.0 * (sim.stats["stun_slams"][:n] > stuns).float()
                + 1.5 * block.float() + 2.5 * grapple.float())
            return result

        sim.step = watched


T.prop, T.set_up_drills, T.SelfPlay = prop, set_up_drills, SelfPlay

if __name__ == "__main__":
    T.main()
