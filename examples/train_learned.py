#!/usr/bin/env python3
"""
Long-run spear / mace training: sword foundation + pearl catch + drag-aware aerial grapple.

The policy still chooses every key. Most arenas are league self-play vs the saved champion;
skill drills are a minority and pay only when the technique actually lands.

    ./venv/bin/python3 examples/train_learned.py --model pvprl_arsenal_learned.zip \
        --league pvprl_arsenal_before_grapple.zip
"""
import os

import torch

import train_arsenal as T
import train_grapple as TG
import train_sword as SW
from arsenal_sim import DENSITY, IDLE, PEARL, SHIELD, SWORD, WIND
from pearl_catch import intercept as catch_intercept

CATCH, BOOST, INTERCEPT = 17, 33, 34
EASY, MID, HARD = TG.EASY, TG.MID, TG.HARD

STAGE = int(os.environ.get("LEARNED_STAGE", "1"))
DRILL_SCALE = float(os.environ.get("DRILL_SCALE", "1.0"))
CRUTCH = float(os.environ.get("CRUTCH", "0.35"))
DET_OPP = float(os.environ.get("DET_OPP", "0.55"))

if STAGE <= 1:
    grapple_extra = {EASY: 0.14, MID: 0.05, HARD: 0.01}
    catch_extra = {CATCH: 0.12, BOOST: 0.09, INTERCEPT: 0.09}
elif STAGE == 2:
    grapple_extra = {EASY: 0.06, MID: 0.09, HARD: 0.05}
    catch_extra = {CATCH: 0.08, BOOST: 0.07, INTERCEPT: 0.07}
else:
    grapple_extra = {EASY: 0.03, MID: 0.05, HARD: 0.07}
    catch_extra = {CATCH: 0.05, BOOST: 0.04, INTERCEPT: 0.04}

BASE = {
    **{k: v * 0.50 for k, v in SW.BASE_SWORD_DRILLS.items()},
    **grapple_extra,
    **catch_extra,
}
total = sum(BASE.values())
cap = min(0.46, total) * DRILL_SCALE
SHARES = {k: v * (cap / total) for k, v in BASE.items()}
T.DRILL_SHARES = SHARES

grapple_prop, grapple_set_up = TG.prop, TG.set_up_drills


def _watch(sim, rows, shield=False):
    keys = torch.tensor(IDLE).repeat(len(rows), 1)
    T.look_at(sim, rows, keys, most=30.0)
    if shield:
        keys[:, 4], keys[:, 7] = SHIELD + 1, 1
    return keys


def prop(kind, sim, rows):
    if kind in (CATCH, BOOST, INTERCEPT):
        keys = SW._strafe_prop(sim, rows, shield_every=28)
        hold = (rows % 2) == 0
        if hold.any():
            keys[hold] = _watch(sim, rows[hold], shield=True)
        rel = sim.pos[sim.other][rows] - sim.pos[rows]
        diving = ~sim.on_ground[sim.other][rows] & (rel[:, 1] > 4.0)
        if diving.any():
            keys[diving, 4] = SWORD + 1
            keys[diving, 7] = 0
        return keys
    return grapple_prop(kind, sim, rows)


def _place_catch(sim, a, n, lo, hi):
    k = len(a)
    b = a + n
    heading = torch.rand(k) * 2 * torch.pi
    way = torch.stack([torch.cos(heading), torch.zeros(k), torch.sin(heading)], 1)
    sim.pos[a] = 0.0
    sim.pos[b] = way * (lo + torch.rand(k) * (hi - lo))[:, None]
    sim.vel[a], sim.vel[b] = 0.0, 0.0
    sim.on_ground[a], sim.on_ground[b] = True, True
    facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
    sim.yaw[a] = facing + (torch.rand(k) - 0.5) * 24.0
    sim.yaw[b] = facing + 180.0
    sim.pitch[a] = 0.0
    sim.health[a], sim.health[b] = 20.0, 20.0
    sim.buff[a], sim.speed_buff[a] = 1800.0, 1800.0
    sim.pearl_on[a] = False
    sim.wind_on[a] = False
    sim.pearl_cd[a] = 0.0
    sim.wind_cd[a] = 0.0
    sim.use_cd[a] = 0.0
    sim.hold(a, torch.randint(0, 6, (k,)))
    sim.history[:, a], sim.history[:, b] = sim.pos[a], sim.pos[b]
    return b, way, facing


def set_up_drills(sim, kinds, arenas):
    grapple_set_up(sim, kinds, arenas)
    T.DRILL_SHARES = SHARES
    n = sim.n
    of = lambda kind: torch.nonzero(arenas & (kinds == kind)).flatten()

    a = of(CATCH)
    if len(a):
        placed = a[torch.rand(len(a)) < 0.50]
        if len(placed):
            _place_catch(sim, placed, n, 4.0, 22.0)
        ready = a[torch.rand(len(a)) < 0.30 * CRUTCH]
        if len(ready):
            sim.hold(ready, PEARL)
            sim.pitch[ready] = -90.0 + torch.rand(len(ready)) * 6.0
        aloft = a[torch.rand(len(a)) < 0.22 * CRUTCH]
        if len(aloft):
            pitch = torch.deg2rad(-90.0 + torch.rand(len(aloft)) * 5.0)
            yaw = torch.deg2rad(sim.yaw[aloft])
            look = torch.stack([-torch.sin(yaw) * torch.cos(pitch), -torch.sin(pitch),
                                torch.cos(yaw) * torch.cos(pitch)], 1)
            sim.pearl_on[aloft] = True
            sim.pearl_pos[aloft] = sim.pos[aloft] + torch.tensor([0.0, 1.52, 0.0])
            sim.pearl_vel[aloft] = look * 1.5
            for _ in range(4):
                sim.pearl_vel[aloft, 1] -= 0.03
                sim.pearl_vel[aloft] *= 0.99
                sim.pearl_pos[aloft] += sim.pearl_vel[aloft]
            sim.pearl_cd[aloft] = 16.0
            sim.hold(aloft, WIND)
            sim.pitch[aloft] = -88.0

    a = of(BOOST)
    if len(a):
        _place_catch(sim, a, n, 4.0, 18.0)
        launched = a[torch.rand(len(a)) < 0.28 * CRUTCH]
        if len(launched):
            sim.on_ground[launched] = False
            sim.pos[launched, 1] = 1.2 + torch.rand(len(launched)) * 1.6
            sim.vel[launched, 1] = 0.7 + torch.rand(len(launched)) * 0.4
            sim.impulse_y[launched] = 0.0
            sim.wind_cd[launched] = 6.0
            sim.hold(launched, PEARL)
            sim.pitch[launched] = -70.0 - torch.rand(len(launched)) * 20.0

    a = of(INTERCEPT)
    if len(a):
        _place_catch(sim, a, n, 7.0, 18.0)
        aloft = a[torch.rand(len(a)) < 0.30 * CRUTCH]
        if len(aloft):
            pitch_deg = -74.0 + torch.rand(len(aloft)) * 20.0
            pitch = torch.deg2rad(pitch_deg)
            yaw = torch.deg2rad(sim.yaw[aloft])
            look = torch.stack([-torch.sin(yaw) * torch.cos(pitch), -torch.sin(pitch),
                                torch.cos(yaw) * torch.cos(pitch)], 1)
            sim.pearl_on[aloft] = True
            sim.pearl_pos[aloft] = sim.pos[aloft] + torch.tensor([0.0, 1.52, 0.0])
            sim.pearl_vel[aloft] = look * 1.5
            age = torch.randint(3, 7, (len(aloft),))
            for t in range(6):
                step = t < age
                if step.any():
                    sim.pearl_vel[aloft[step], 1] -= 0.03
                    sim.pearl_vel[aloft[step]] *= 0.99
                    sim.pearl_pos[aloft[step]] += sim.pearl_vel[aloft[step]]
            sim.pearl_cd[aloft] = (20.0 - age.float()).clamp(min=0.0)
            sim.hold(aloft, WIND)
            aim_yaw, aim_pitch, _ = catch_intercept(sim, aloft)
            sim.yaw[aloft] = aim_yaw + (torch.rand(len(aloft)) - 0.5) * 10.0
            sim.pitch[aloft] = aim_pitch + (torch.rand(len(aloft)) - 0.5) * 8.0


class SelfPlay(TG.SelfPlay):
    def __init__(self, arenas, bonus=0.0, league=()):
        super().__init__(arenas, bonus, league)
        zero = lambda: torch.zeros(arenas)
        self.ct_catch = zero()
        self.ct_high = zero()
        self.ct_smash = zero()
        self.ct_since = torch.full((arenas,), 1000.0)
        sim, inner = self.sim, self.sim.step

        def watched(action):
            n = arenas
            catches = sim.stats["pearl_catches"][:n].clone()
            smashes = sim.stats["smashes"][:n].clone()
            pearls = sim.stats["pearl_throws"][:n].clone()
            height = sim.pos[:n, 1].clone()
            fall = sim.fall[:n].clone()
            result = inner(action)

            first = sim.age <= 1
            for name in ("ct_catch", "ct_high", "ct_smash"):
                setattr(self, name, torch.where(first, 0.0, getattr(self, name)))
            self.ct_since = torch.where(first, 1000.0, self.ct_since + 1)

            drilled = ((self.kinds == CATCH) | (self.kinds == BOOST)
                       | (self.kinds == INTERCEPT))
            threw = (sim.stats["pearl_throws"][:n] > pearls) & (sim.pitch[:n] < -48.0)
            caught = (sim.stats["pearl_catches"][:n] > catches) & (self.ct_catch < 2.0)
            high = caught & (sim.pos[:n, 1] > 26.0) & (self.ct_high < 2.0)
            self.ct_catch += caught.float()
            self.ct_high += high.float()
            self.ct_since = torch.where(caught, 0.0, self.ct_since)
            smash = ((sim.stats["smashes"][:n] > smashes) & (self.ct_since <= 120)
                     & (fall > 10.0) & (sim.slot[:n] == DENSITY) & (self.ct_smash < 2.0))
            self.ct_smash += smash.float()
            self.ct_since = torch.where(smash, 1000.0, self.ct_since)

            tracking = torch.zeros(n)
            aloft = sim.pearl_on[:n]
            if aloft.any():
                rows = torch.nonzero(aloft).flatten()
                yaw, pitch, err = catch_intercept(sim, rows)
                yaw_err = ((sim.yaw[rows] - yaw + 180.0) % 360.0 - 180.0).abs()
                pitch_err = (sim.pitch[rows] - pitch).abs()
                tracking[rows] = torch.exp(-(yaw_err + pitch_err) / 25.0) * (err < 2.5).float()
            chase = aloft & (sim.slot[:n] == WIND)
            look_up = drilled & (sim.pitch[:n] < -55.0) & (self.ct_catch < 1.0)

            self.extra = self.extra + (
                0.18 * threw.float()
                + 0.07 * tracking
                + 0.05 * chase.float()
                + 0.04 * look_up.float()
                + 2.5 * caught.float()
                + 1.5 * high.float()
                + 3.5 * smash.float()
            )
            short = drilled & (sim.age >= 150) & (sim.health[:n] > 0) & (sim.health[n:] > 0)
            sim.age[short] = sim.max_ticks
            self.healed = self.healed + 2.5 * (short & (self.ct_catch > 0)).float()
            self.healed = self.healed + 0.008 * look_up.float()
            self.healed = self.healed + 0.008 * ((height > 12.0) & (self.ct_since <= 80)).float()
            return result

        sim.step = watched

    def step_wait(self):
        if DET_OPP > 0.0 and hasattr(self, "opponents"):
            orig_act = T.act

            def mixed_act(policy, obs, deterministic=False, temperature=1.0):
                if deterministic or torch.rand(1).item() < DET_OPP:
                    return orig_act(policy, obs, deterministic=True, temperature=temperature)
                return orig_act(policy, obs, deterministic=False, temperature=temperature)

            T.act = mixed_act
            try:
                return super().step_wait()
            finally:
                T.act = orig_act
        return super().step_wait()


T.prop, T.set_up_drills, T.SelfPlay = prop, set_up_drills, SelfPlay

if __name__ == "__main__":
    T.main()