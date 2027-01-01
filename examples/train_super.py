#!/usr/bin/env python3
"""
train_pro.py plus what the bot still could not do: eat a golden apple, block a mace with the
shield, grapple up to someone overhead, catch its own pearl with a wind charge, and pick the
right mace. Same options.

Nothing here presses a key or turns the view. Drills only choose where a fight starts (often
part of the way through the technique, so that finishing it is met often enough to be
learned) and pay when something works.
"""
import torch

import train_arsenal as T
import train_drills as D
import train_pro as P
from arsenal_sim import (APPLE, BREACH, DENSITY, IDLE, PEARL, SHIELD, SWORD, USE_APPLE,
                         USE_SHIELD, WIND)

CATCH, MACE = 17, 18
MORE = {CATCH: 0.09, MACE: 0.06}
for shares in (D.ORIGINAL, D.EXTRA):
    for kind in shares:
        shares[kind] *= 0.85
D.EXTRA.update(MORE)
T.DRILL_SHARES = {**D.ORIGINAL, **D.EXTRA}

previous_prop, previous_set_up = T.prop, T.set_up_drills


def prop(kind, sim, rows):
    if kind not in MORE:
        return previous_prop(kind, sim, rows)
    keys = torch.tensor(IDLE).repeat(len(rows), 1)          # stands and watches
    T.look_at(sim, rows, keys, most=30.0)
    return keys


def some(rows, share):
    return rows[torch.rand(len(rows)) < share]


def set_up_drills(sim, kinds, arenas):
    previous_set_up(sim, kinds, arenas)
    T.DRILL_SHARES = {**D.ORIGINAL, **D.EXTRA}
    n = sim.n
    of = lambda kind: torch.nonzero(arenas & (kinds == kind)).flatten()

    # Half of the eating and blocking drills start with the thing already in hand, and part
    # of those with the button already down.
    a = some(of(D.HEAL), 0.6)
    sim.hold(a, APPLE)
    sim.health[a] = 3.0 + torch.rand(len(a)) * 9.0
    busy = some(a, 0.7)
    sim.use_kind[busy], sim.last[busy, 7] = USE_APPLE, 1
    sim.use_ticks[busy] = torch.floor(torch.rand(len(busy)) * 31.0)

    a = some(of(P.BLOCK), 0.7)
    sim.hold(a, SHIELD)
    up = some(a, 0.5)
    sim.use_kind[up], sim.last[up, 7] = USE_SHIELD, 1
    sim.use_ticks[up] = torch.floor(torch.rand(len(up)) * 8.0)

    a = some(of(P.GRAPPLE), 0.5)
    sim.hold(a, PEARL)

    a = of(CATCH)
    k = len(a)
    if k:
        b = a + n
        heading = torch.rand(k) * 2 * torch.pi
        way = torch.stack([torch.cos(heading), torch.zeros(k), torch.sin(heading)], 1)
        sim.pos[a] = 0.0
        sim.pos[b] = way * (3.0 + torch.rand(k) * 27.0)[:, None]
        sim.vel[a], sim.vel[b] = 0.0, 0.0
        sim.on_ground[a], sim.on_ground[b] = True, True
        facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
        sim.yaw[a], sim.yaw[b] = facing, facing + 180.0
        sim.health[a], sim.health[b] = 20.0, 20.0
        sim.pitch[a] = 0.0
        sim.hold(a, torch.randint(0, 6, (k,)))
        ready = some(a, 0.3)                    # pearl in hand, looking up
        sim.hold(ready, PEARL)
        sim.pitch[ready] = -90.0 + torch.rand(len(ready)) * 45.0
        aloft = a[torch.rand(k) < 0.4]          # pearl just thrown: the wind charge is left
        m = len(aloft)
        pitch = torch.deg2rad(-90.0 + torch.rand(m) * 30.0)
        yaw = torch.deg2rad(sim.yaw[aloft])
        look = torch.stack([-torch.sin(yaw) * torch.cos(pitch), -torch.sin(pitch),
                            torch.cos(yaw) * torch.cos(pitch)], 1)
        sim.pearl_on[aloft] = True
        sim.pearl_pos[aloft] = sim.pos[aloft] + torch.tensor([0.0, 1.52, 0.0])
        sim.pearl_vel[aloft] = look * 1.5
        sim.pearl_cd[aloft] = 20.0
        sim.hold(aloft, WIND)
        sim.pitch[aloft] = torch.rad2deg(pitch) + (torch.rand(m) - 0.5) * 16.0
        sim.history[:, a], sim.history[:, b] = sim.pos[a], sim.pos[b]

    a = of(MACE)
    k = len(a)
    if k:
        b = a + n
        heading = torch.rand(k) * 2 * torch.pi
        way = torch.stack([torch.cos(heading), torch.zeros(k), torch.sin(heading)], 1)
        sim.pos[a] = 0.0
        sim.pos[b] = way * (torch.rand(k) * 2.0)[:, None]
        sim.pos[a, 1] = 3.0 + torch.rand(k) * 27.0       # any height a smash can come from
        sim.vel[a], sim.vel[b] = 0.0, 0.0
        sim.on_ground[a], sim.on_ground[b] = False, True
        sim.impulse_y[a] = 0.0
        facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
        sim.yaw[a], sim.yaw[b] = facing, facing + 180.0
        sim.pitch[a] = 30.0 + torch.rand(k) * 60.0
        sim.health[a], sim.health[b] = 20.0, 20.0
        sim.hold(a, torch.randint(SWORD, BREACH + 1, (k,)))
        sim.history[:, a], sim.history[:, b] = sim.pos[a], sim.pos[b]


class SelfPlay(P.SelfPlay):
    def __init__(self, arenas, bonus=0.0, league=()):
        super().__init__(arenas, bonus, league)
        zero = lambda: torch.zeros(arenas)
        self.ate, self.guarded, self.threw, self.caught = zero(), zero(), zero(), zero()
        self.since_catch = torch.full((arenas,), 1000.0)
        sim, step = self.sim, self.sim.step
        # The mace that struck, and from how high: only the swing itself knows both.
        self.choice = zero()
        strike = sim._strike

        def judged(a, raw, dealt, breach=None, can_disable=False):
            mine = a[a < arenas] if can_disable else a[:0]
            held, fall = sim.slot[mine].clone(), sim.fall[mine].clone()
            hit, fresh = strike(a, raw, dealt, breach, can_disable)
            landed = (mine[:, None] == hit[None, :]).any(1) if len(mine) else mine.bool()
            density, breaching = landed & (held == DENSITY), landed & (held == BREACH)
            # Density wins from about 5 blocks up; below that breach, swapped from the sword.
            swapped = sim.attr_slot[mine] == SWORD
            score = torch.where(fall > 6.0, density.float() - breaching.float(),
                                torch.where(fall <= 4.0,
                                            0.3 * (breaching & swapped).float()
                                            - 0.3 * density.float(), 0.0))
            self.choice[mine] += score
            return hit, fresh

        sim._strike = judged

        def watched(action):
            n = arenas
            health = sim.health[:n].clone()
            apples = sim.stats["apples_eaten"][:n].clone()
            catches = sim.stats["pearl_catches"][:n].clone()
            pearls, hits = sim.stats["pearl_throws"][:n].clone(), sim.stats["melee_hits"][:n].clone()
            self.choice.zero_()
            result = step(action)
            first = sim.age <= 1
            for name in ("ate", "guarded", "threw", "caught"):
                setattr(self, name, torch.where(first, 0.0, getattr(self, name)))
            self.since_catch = torch.where(first, 1000.0, self.since_catch + 1)

            eating = (sim.use_kind[:n] == USE_APPLE) & (health < 14.0) & (self.ate < 1.0)
            self.ate += 0.03 * eating.float()
            finished = (sim.stats["apples_eaten"][:n] > apples) & (health < 14.0)

            rel = sim.pos[n:] - sim.pos[:n]
            yaw = torch.deg2rad(sim.yaw[:n])
            facing = (-torch.sin(yaw) * rel[:, 0] + torch.cos(yaw) * rel[:, 2]) >= -0.3
            coming = (sim.fall[n:] > 1.5) & (rel[:, 1] > 1.0) & (rel.norm(dim=1) < 14.0)
            guard = ((sim.use_kind[:n] == USE_SHIELD) & (sim.use_ticks[:n] >= 5) & coming & facing
                     & (self.guarded < 1.0))
            self.guarded += 0.06 * guard.float()

            drilled = self.kinds == CATCH
            steep = (sim.stats["pearl_throws"][:n] > pearls) & (sim.pitch[:n] < -55.0) & drilled
            steep &= self.threw < 2
            self.threw += steep.float()
            caught = (sim.stats["pearl_catches"][:n] > catches) & (self.caught < 2)
            self.caught += caught.float()
            self.since_catch = torch.where(caught, 0.0, self.since_catch)
            # The catch is only the setup: the pay-off is the hit that follows it.
            popped = (sim.stats["melee_hits"][:n] > hits) & (self.since_catch <= 100)
            self.since_catch = torch.where(popped, 1000.0, self.since_catch)

            self.extra = self.extra + (
                0.03 * eating.float() + 2.0 * finished.float() + 0.06 * guard.float()
                + 0.2 * steep.float() + 1.5 * caught.float() + 3.0 * popped.float())
            # The mace choice is paid in every stage, whatever --bonus is.
            self.healed = self.healed + 1.2 * self.choice
            return result

        sim.step = watched


T.prop, T.set_up_drills, T.SelfPlay = prop, set_up_drills, SelfPlay

if __name__ == "__main__":
    T.main()
