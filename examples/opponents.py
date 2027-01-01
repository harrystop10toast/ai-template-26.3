"""
A practice opponent that does not hold still: every second or so it picks a new way of
moving, a new weapon and tactic, its own timing and a drifting aim. Only ever the other side;
the policy being trained is given none of this.
"""
from __future__ import annotations

import torch

from arsenal_sim import (APPLE, AXE, BREACH, DENSITY, IDLE, PEARL, PITCH_BINS, SHIELD, SPEAR,
                         SWORD, USE_SHIELD, WIND, YAW_BINS, ArsenalSim, aim_error, melee_in_reach,
                         view_vector)

MELEE, GUARD, JAB, DIVE, THROW, EAT, CHARGE = range(7)
TACTICS = torch.tensor([0.42, 0.12, 0.08, 0.2, 0.05, 0.06, 0.07])
WEAPONS = torch.tensor([SWORD, AXE, BREACH, DENSITY])
WEAPON_ODDS = torch.tensor([0.55, 0.15, 0.15, 0.15])


def _style(m: int) -> dict:
    z = lambda: torch.zeros(m)
    i = lambda: torch.zeros(m, dtype=torch.long)
    return {"timer": z(), "move": i(), "tactic": i(), "weapon": i(), "wait": z(), "turn": z(),
            "hop": z(), "noise": torch.zeros(m, 2), "skill": z()}


def dynamic(sim: ArsenalSim, rows) -> torch.Tensor:
    from train_arsenal import brew

    if not hasattr(sim, "style"):
        sim.style = _style(sim.m)
    st, k = sim.style, len(rows)
    age = sim.age[rows % sim.n]
    st["timer"][rows] -= 1
    renew = rows[(st["timer"][rows] <= 0) | (age == 0)]
    if len(renew):
        r = len(renew)
        st["timer"][renew] = torch.randint(8, 45, (r,)).float()
        st["move"][renew] = torch.randint(0, 5, (r,))
        st["tactic"][renew] = torch.multinomial(TACTICS, r, replacement=True)
        st["weapon"][renew] = WEAPONS[torch.multinomial(WEAPON_ODDS, r, replacement=True)]
        st["wait"][renew] = 6.0 + torch.rand(r) * 18.0
        st["hop"][renew] = torch.rand(r) * 0.15
    fresh = rows[age == 0]
    if len(fresh):              # how good this one is, for the whole fight
        st["skill"][fresh] = torch.rand(len(fresh))
        st["noise"][fresh] = 0.0
    skill = st["skill"][rows]
    st["noise"][rows] = (st["noise"][rows] * 0.85
                         + torch.randn(k, 2) * (4.0 * (1.0 - skill) + 0.5)[:, None])

    other = sim.other[rows]
    rel = sim.pos[other] - sim.pos[rows]
    flat = torch.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2)
    hp = sim.health[rows]
    move, tactic = st["move"][rows], st["tactic"][rows].clone()
    tactic[(tactic == EAT) & ((hp > 14.0) | (sim.apples[rows] <= 0))] = MELEE
    tactic[(tactic == THROW) & ((flat < 8.0) | sim.pearl_on[rows])] = MELEE
    tactic[(tactic == CHARGE) & (flat < 4.0)] = MELEE
    keys = torch.tensor(IDLE).repeat(k, 1)

    # Legs: come in, weave left or right, back off, or circle at arm's length.
    weave = torch.where((age // 9) % 2 == 0, 0, 2)
    keys[:, 0] = torch.where(flat > 2.6, 2, 1)
    keys[:, 1] = torch.where(move == 1, 0, torch.where(move == 2, 2, 1))
    keys[:, 1] = torch.where((move == 4) & (flat < 6.0), weave, keys[:, 1])
    keys[:, 0] = torch.where((move == 3) & (flat < 6.0), 0, keys[:, 0])
    keys[:, 3] = (keys[:, 0] == 2).long()
    keys[:, 2] = (torch.rand(k) < st["hop"][rows]).long()

    # Hands.
    ticker = sim.ticker[rows]
    weapon = st["weapon"][rows].clone()
    guarded = (sim.use_kind[other] == USE_SHIELD) & (torch.rand(k) < skill)
    weapon = torch.where(guarded, AXE, weapon)
    weapon = torch.where((sim.fall[rows] > 1.5) & (skill > 0.3), DENSITY, weapon)
    slot = weapon.clone()
    near = flat < 3.2
    attack = (ticker >= st["wait"][rows]) & near
    attack |= (torch.rand(k) < 0.03) & (flat < 4.5)            # the odd wild click
    use = torch.zeros(k, dtype=torch.bool)

    guard = tactic == GUARD
    slot[guard], use[guard], attack[guard] = SHIELD, True, False
    jab = tactic == JAB
    slot[jab] = SPEAR
    attack[jab] = ((ticker >= 23) & (flat > 2.2) & (flat < 4.4))[jab]
    keys[:, 0] = torch.where(jab & (flat < 3.0), 0, keys[:, 0])
    eat = tactic == EAT
    slot[eat], use[eat], attack[eat] = APPLE, True, False
    keys[:, 0] = torch.where(eat, 0, keys[:, 0])
    charge = tactic == CHARGE
    slot[charge], use[charge], attack[charge] = SPEAR, True, False
    keys[:, 0] = torch.where(charge, 2, keys[:, 0])
    keys[:, 3] = torch.where(charge, 1, keys[:, 3])

    # Eyes: at the target, with a shaky hand; some tactics look elsewhere.
    yaw_err, pitch_err = aim_error(rel, sim.yaw[rows], sim.pitch[rows])
    pitch_want = sim.pitch[rows] + pitch_err
    dive = tactic == DIVE
    launch = dive & sim.on_ground[rows] & (flat < 9.0) & (sim.winds[rows] > 0)
    slot[launch], attack[launch] = WIND, False
    pitch_want = torch.where(launch, 88.0, pitch_want)
    ready = launch & (sim.pitch[rows] > 70.0)
    use |= ready
    keys[:, 2] = torch.where(ready, 1, keys[:, 2])                 # jump as the charge goes off
    falling = dive & ~sim.on_ground[rows]
    slot[falling] = DENSITY
    reach = melee_in_reach(rel, view_vector(sim.yaw[rows], sim.pitch[rows]))
    attack = torch.where(falling, reach & (sim.fall[rows] > 1.0), attack)
    throw = tactic == THROW
    slot[throw], attack[throw] = PEARL, False
    pitch_want = torch.where(throw, -12.0 - flat * 0.5, pitch_want)
    use |= throw & (yaw_err.abs() < 10.0)

    # The better ones get the shield up when something is coming down on them.
    stoop = ~sim.on_ground[other] & (rel[:, 1] > 1.0) & (sim.vel[other, 1] < 0) & (flat < 5.0)
    block = stoop & ~falling & (torch.rand(k) < skill) & (sim.shield_cd[rows] <= 0)
    slot[block], use[block], attack[block] = SHIELD, True, False
    pitch_want = torch.where(block, sim.pitch[rows] + pitch_err, pitch_want)
    turn = 12.0 + 70.0 * skill
    turn_yaw = (yaw_err + st["noise"][rows, 0]).clamp(-90, 90)
    turn_yaw = torch.maximum(torch.minimum(turn_yaw, turn), -turn)
    turn_pitch = pitch_want - sim.pitch[rows] + st["noise"][rows, 1] * 0.5
    turn_pitch = torch.maximum(torch.minimum(turn_pitch, turn), -turn)
    keys[:, 8] = (torch.tensor(YAW_BINS)[None] - turn_yaw[:, None]).abs().argmin(1)
    keys[:, 9] = (torch.tensor(PITCH_BINS)[None] - turn_pitch[:, None]).abs().argmin(1)
    keys[:, 4] = slot + 1
    keys[:, 6] = attack.long()
    keys[:, 7] = use.long()
    brew(sim, rows, keys, (flat > 8.0) & (skill > 0.25) & ~falling)
    return keys
