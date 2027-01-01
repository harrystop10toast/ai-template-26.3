#!/usr/bin/env python3
"""
train_arsenal.py with two more practice drills: eating golden apples and spear charges.

A separate file so that a training run already in progress is not changed under its feet.
Same options as train_arsenal.py.  The drills only set up situations and pay a bonus
(scaled by --bonus) when something works; the policy still presses every key.
"""
import os

import torch

import train_arsenal as T
from opponents import dynamic
from arsenal_sim import APPLE, SHIELD, SPEAR, USE_APPLE, USE_SHIELD, USE_SPEAR

HEAL, CHARGE, STANDOFF = 9, 10, 11
SMOOTH = float(os.environ.get("SMOOTH", "0"))     # price of fidgeting, per change
ORIGINAL = {kind: share * 0.5 for kind, share in T.DRILL_SHARES.items()}
EXTRA = {HEAL: 0.035, CHARGE: 0.035, STANDOFF: 0.05, T.DYNAMIC: 0.25}

original_prop, original_set_up = T.prop, T.set_up_drills


def prop(kind, sim, rows):
    if kind == T.DYNAMIC:
        return dynamic(sim, rows)
    # Both walk at the learner; only the charge drill's opponent sprints.
    return original_prop({HEAL: T.BREW, CHARGE: T.APPROACH, STANDOFF: T.SHIELDED}.get(kind, kind), sim, rows)


def stand_off(sim, a):
    """Face to face with someone behind a raised shield, badly hurt: the fight that stalled."""
    k, n = len(a), sim.n
    if k == 0:
        return
    b = a + n
    heading = torch.rand(k) * 2 * torch.pi
    way = torch.stack([torch.cos(heading), torch.zeros(k), torch.sin(heading)], 1)
    sim.pos[a] = 0.0
    sim.pos[b] = way * (2.0 + torch.rand(k) * 2.0)[:, None]
    sim.on_ground[a], sim.on_ground[b] = True, True
    facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
    sim.yaw[a], sim.yaw[b] = facing, facing + 180.0
    sim.pitch[a] = 0.0
    sim.health[a], sim.health[b] = 2.0 + torch.rand(k) * 8.0, 2.0 + torch.rand(k) * 18.0
    sim.hold(a, torch.where(torch.rand(k) < 0.5, SHIELD, torch.randint(0, 5, (k,))))
    sim.hold(b, SHIELD)
    sim.use_kind[b], sim.use_ticks[b] = USE_SHIELD, 5.0
    sim.history[:, a], sim.history[:, b] = sim.pos[a], sim.pos[b]


def set_up_drills(sim, kinds, arenas):
    T.DRILL_SHARES = ORIGINAL          # the original only knows its own drills
    original_set_up(sim, kinds, arenas)
    T.DRILL_SHARES = {**ORIGINAL, **EXTRA}
    n = sim.n
    stand_off(sim, torch.nonzero(arenas & (kinds == STANDOFF)).flatten())
    for kind, near, spread in ((HEAL, 16.0, 12.0), (CHARGE, 14.0, 12.0)):
        a = torch.nonzero(arenas & (kinds == kind)).flatten()
        k = len(a)
        if k == 0:
            continue
        b = a + n
        heading = torch.rand(k) * 2 * torch.pi
        way = torch.stack([torch.cos(heading), torch.zeros(k), torch.sin(heading)], 1)
        sim.pos[a] = 0.0
        sim.pos[b] = way * (near + torch.rand(k) * spread)[:, None]
        sim.on_ground[a], sim.on_ground[b] = True, True
        facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
        sim.yaw[a] = facing + (torch.rand(k) - 0.5) * 60.0
        sim.yaw[b] = facing + 180.0
        sim.pitch[a] = 0.0
        if kind == HEAL:               # hurt, with time to do something about it
            sim.health[a] = 3.0 + torch.rand(k) * 9.0
            held = torch.where(torch.rand(k) < 0.5, APPLE, torch.randint(0, 6, (k,)))
        else:
            sim.health[a] = 20.0
            held = torch.where(torch.rand(k) < 0.8, SPEAR, torch.randint(0, 6, (k,)))
        sim.hold(a, held)
        sim.history[:, a], sim.history[:, b] = sim.pos[a], sim.pos[b]
        # Half start part of the way through the action, so that finishing it is met often
        # enough to be learned. Letting go of the button still cancels it.
        busy = a[torch.rand(k) < (0.8 if kind == HEAL else 0.5)]
        item, doing = (APPLE, USE_APPLE) if kind == HEAL else (SPEAR, USE_SPEAR)
        sim.hold(busy, item)
        sim.use_kind[busy] = doing
        sim.last[busy, 7] = 1             # the button was down last tick too
        most = 30.0 if kind == HEAL else 12.0
        sim.use_ticks[busy] = torch.floor(torch.rand(len(busy)) * most)


class SelfPlay(T.SelfPlay):
    def __init__(self, arenas, bonus=0.0, league=()):
        super().__init__(arenas, bonus, league)
        self.since_charge = torch.full((arenas,), 1000.0)
        self.extra = torch.zeros(arenas)
        self.healed = torch.zeros(arenas)
        self.paid = torch.zeros(arenas)          # combo bonuses paid this fight
        sim, step = self.sim, self.sim.step

        def watched(action):
            n = arenas
            health = sim.health[:n].clone()
            held, lunged = sim.attr_slot[:n].clone(), sim.stats["lunges"][:n].clone()
            vigour = health + sim.absorption[:n]
            apples, charges = sim.stats["apples_eaten"][:n].clone(), sim.stats["charge_hits"][:n].clone()
            maces = (sim.stats["smashes"] + sim.stats["reach_swaps"])[:n].clone()
            # Mashing keys and shaking the view cost a little: changed walking keys, a new
            # item, a turn straight back the other way, another jump press.
            now, last = action[:n], sim.last[:n].clone()
            turn = torch.tensor(T.YAW_BINS)
            fidget = (((now[:, 0] != last[:, 0]) | (now[:, 1] != last[:, 1])).float()
                      + ((now[:, 4] > 0) & (now[:, 4] - 1 != sim.sel[:n])).float()
                      + (turn[now[:, 8]] * turn[last[:, 8]] < -8.0).float()
                      + 0.25 * (now[:, 2] > last[:, 2]).float())
            result = step(action)
            self.since_charge = torch.where(sim.age <= 1, 1000.0, self.since_charge + 1)
            self.paid = torch.where(sim.age <= 1, 0.0, self.paid)
            ate = (sim.stats["apples_eaten"][:n] > apples) & (health < 14.0)
            charged = sim.stats["charge_hits"][:n] > charges
            mace = (sim.stats["smashes"] + sim.stats["reach_swaps"])[:n] > maces
            # speed from the spear, then the mace as the landing hit
            followed = mace & (self.since_charge <= 30)
            self.since_charge = torch.where(charged, 0.0, self.since_charge)
            self.since_charge = torch.where(followed, 1000.0, self.since_charge)
            open_ = self.paid < 2
            self.extra = (3.0 * (ate & (self.paid < 2)).float() + 0.8 * (charged & open_).float()
                          + 1.0 * (followed & open_).float())
            self.paid += (charged | followed | ate).float()
            # Health gained is worth what the same damage costs (not scaled by --bonus).
            self.healed = (sim.health[:n] + sim.absorption[:n] - vigour).clamp(min=0.0) / 10.0
            # A jab with the spear already in hand wastes its long cooldown; lunging is for
            # swapping in from a quicker item. Kept in every stage.
            plain = (sim.stats["lunges"][:n] > lunged) & (held == SPEAR)
            self.healed -= 0.25 * plain.float()
            # Standing around near the other without hurting them costs a little.
            near = (sim.pos[n:] - sim.pos[:n]).norm(dim=1) < 8.0
            self.healed -= 0.006 * (near & (sim.since_hit[:n] > 80)).float()
            # The potion stack is borrowed from the inventory: leaving it in the hotbar costs.
            self.healed -= 0.008 * (sim.fetched[:n] >= 0).float()
            # The eating drill is short, so that its starting situation comes up often. Ending
            # it early is not the learner's doing: the time-out penalty is given back.
            short = (self.kinds == HEAL) & (sim.age >= 60) & (sim.health[:n] > 0) & (sim.health[n:] > 0)
            sim.age[short] = sim.max_ticks
            self.healed += 4.0 * short.float()
            self.healed -= SMOOTH * fidget
            return result

        sim.step = watched

    def step_wait(self):
        obs, reward, done, infos = super().step_wait()
        return obs, reward + (self.bonus * self.extra + self.healed).numpy().astype(reward.dtype), done, infos


T.DRILL_SHARES = {**ORIGINAL, **EXTRA}
T.prop, T.set_up_drills, T.SelfPlay = prop, set_up_drills, SelfPlay

if __name__ == "__main__":
    T.main()
