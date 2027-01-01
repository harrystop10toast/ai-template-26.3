#!/usr/bin/env python3
"""
Four distinct specialist PvP archetypes for the gm5 PFSP league & evaluation:
  1. rushdown       : aggressive close-range (<3b) Sword/Axe -> Breach swaps & post-totem chase
  2. turtle_counter : disciplined shield-guard + golden apple + Axe counter-mace
  3. sky_mace       : aerial Wind Burst III / Density sky-mace chaining 8-24b drops
  4. spear_zoner    : 3.2-4.5b Spear spacing, jabs, lunges, and Spear->Breach reach-swaps

Only ever used as opponents (side 1); the learner receives none of this code.
"""
from __future__ import annotations

import torch

from arsenal_sim import (APPLE, AXE, BREACH, DENSITY, IDLE, PEARL, PITCH_BINS, SHIELD, SPEAR,
                         SWORD, USE_APPLE, USE_SHIELD, WIND, YAW_BINS, ArsenalSim, aim_error,
                         melee_in_reach, spear_in_reach, view_vector)

YAW_T = torch.tensor(YAW_BINS)
PITCH_T = torch.tensor(PITCH_BINS)


def _bin(bins: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    return (bins[None] - delta[:, None]).abs().argmin(1)


def _clean_brew(sim: ArsenalSim, rows, keys, safe: torch.Tensor):
    from train_arsenal import brew
    brew(sim, rows, keys, safe)


def rushdown(sim: ArsenalSim, rows) -> torch.Tensor:
    """Relentless close-range Sword/Axe -> Breach attribute-swap pressure & post-totem rush."""
    k = len(rows)
    keys = torch.tensor(IDLE).repeat(k, 1)
    other = sim.other[rows]
    rel = sim.pos[other] - sim.pos[rows]
    flat = torch.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2)
    yaw_err, pitch_err = aim_error(rel, sim.yaw[rows], sim.pitch[rows])

    keys[:, 8] = _bin(YAW_T, yaw_err.clamp(-90, 90))
    keys[:, 9] = _bin(PITCH_T, pitch_err.clamp(-90, 90))
    keys[:, 0] = torch.where(flat > 2.2, 2, 1)
    keys[:, 3] = (flat > 2.2).long()
    # Strafe-weave in close quarters
    age = sim.age[rows % sim.n]
    keys[:, 1] = torch.where(flat < 4.5, torch.where(((age // 11) + rows) % 2 == 0, 0, 2), 1)
    keys[:, 2] = ((flat < 4.0) & (flat > 2.0) & (age % 12 == 0)).long()

    # Hold Sword (or Axe if opponent is shielding) to charge, then 1-tick swap to Breach on swing!
    opp_guard = (sim.use_kind[other] == USE_SHIELD) & (flat < 4.0)
    in_reach = melee_in_reach(rel, view_vector(sim.yaw[rows], sim.pitch[rows]))
    ready = sim.ticker[rows] >= torch.where(opp_guard, 18.0, 12.0)
    swing = in_reach & ready

    # Attribute swap: hold SWORD while charging, swap to BREACH on the exact attack tick!
    # Against shield: swing AXE directly to disable shield for 100 ticks!
    slot = torch.where(opp_guard, AXE, torch.where(swing, BREACH, SWORD))
    # Close large gaps rapidly with spear lunge or pearl
    far = (flat > 8.5) & sim.on_ground[rows]
    can_pearl = far & (flat > 13.0) & (sim.pearls[rows] > 0) & (sim.pearl_cd[rows] <= 0) & ~sim.pearl_on[rows]
    can_lunge = far & ~can_pearl & (sim.food[rows] >= 9.0) & (sim.ticker[rows] >= 12.0)
    slot = torch.where(can_pearl, PEARL, torch.where(can_lunge, SPEAR, slot))
    attack = swing | can_lunge
    use = can_pearl & (yaw_err.abs() < 12.0)
    keys[:, 9] = torch.where(can_pearl, _bin(PITCH_T, (-12.0 - flat * 0.4) - sim.pitch[rows]), keys[:, 9])

    keys[:, 4] = slot + 1
    keys[:, 6] = attack.long()
    keys[:, 7] = use.long()
    _clean_brew(sim, rows, keys, (flat > 10.0) & sim.on_ground[rows])
    return keys


def turtle_counter(sim: ArsenalSim, rows) -> torch.Tensor:
    """Disciplined shield-guard, safe golden apple healing, and Axe/Breach counter-smashes."""
    k = len(rows)
    keys = torch.tensor(IDLE).repeat(k, 1)
    other = sim.other[rows]
    rel = sim.pos[other] - sim.pos[rows]
    flat = torch.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2)
    yaw_err, pitch_err = aim_error(rel, sim.yaw[rows], sim.pitch[rows])

    keys[:, 8] = _bin(YAW_T, yaw_err.clamp(-90, 90))
    keys[:, 9] = _bin(PITCH_T, pitch_err.clamp(-90, 90))

    diving = ~sim.on_ground[other] & ((sim.fall[other] > 1.5) | (rel[:, 1] > 1.5)) & (flat < 9.0)
    hurt = (sim.health[rows] < 13.0) & (sim.apples[rows] > 0)
    safe_eat = hurt & ~diving & ((flat > 7.5) | ((sim.use_kind[rows] == USE_APPLE) & (flat > 4.0)))

    # Counter-attack window right after blocking or on periodic burst windows when not diving
    age = sim.age[rows % sim.n]
    opp_guard = sim.use_kind[other] == USE_SHIELD
    shield_ok = sim.shield_cd[rows] <= 0
    counter_win = ~diving & ((age % 28) >= 16) & (flat < 4.5)
    must_guard = shield_ok & (diving | (~counter_win & (flat < 6.5)))

    in_reach = melee_in_reach(rel, view_vector(sim.yaw[rows], sim.pitch[rows]))
    ready = sim.ticker[rows] >= torch.where(opp_guard, 19.0, 12.0)
    swing = counter_win & in_reach & ready

    slot = torch.where(must_guard, SHIELD,
                       torch.where(opp_guard, AXE,
                                   torch.where(swing, BREACH, SWORD)))
    use = must_guard
    attack = swing & ~must_guard

    # Movement: hold ground or backpedal if hurt/shield broken
    keys[:, 0] = torch.where(sim.shield_cd[rows] > 0, 0,
                             torch.where(hurt & (flat < 9.0), 0,
                                         torch.where(flat > 3.2, 2, 1)))
    keys[:, 3] = ((keys[:, 0] == 2) & ~must_guard).long()
    keys[:, 1] = torch.where(flat < 6.0, torch.where((age // 18) % 2 == 0, 0, 2), 1)

    # Safe golden apple override
    slot = torch.where(safe_eat, APPLE, slot)
    use = torch.where(safe_eat, torch.ones(k, dtype=torch.bool), use)
    attack = torch.where(safe_eat, torch.zeros(k, dtype=torch.bool), attack)
    keys[:, 0] = torch.where(safe_eat, 0, keys[:, 0])

    keys[:, 4] = slot + 1
    keys[:, 6] = attack.long()
    keys[:, 7] = use.long()
    _clean_brew(sim, rows, keys, (flat > 10.0) & ~diving & ~safe_eat)
    return keys


def sky_mace(sim: ArsenalSim, rows) -> torch.Tensor:
    """Aerial Wind Burst III / Density sky-mace specialist chaining 8-24b drops."""
    k = len(rows)
    keys = torch.tensor(IDLE).repeat(k, 1)
    other = sim.other[rows]
    rel = sim.pos[other] - sim.pos[rows]
    flat = torch.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2)
    yaw_err, pitch_err = aim_error(rel, sim.yaw[rows], sim.pitch[rows])

    on_g = sim.on_ground[rows]
    want_launch = on_g & (flat < 12.0) & (sim.winds[rows] > 0) & (sim.wind_cd[rows] <= 0)
    air = ~on_g

    # Launch: snap down + jump + wind charge
    keys[:, 8] = _bin(YAW_T, yaw_err.clamp(-90, 90))
    pitch_target = torch.where(want_launch, 89.0 - sim.pitch[rows], pitch_err)
    keys[:, 9] = _bin(PITCH_T, pitch_target.clamp(-90, 90))
    fire_wind = want_launch & (sim.pitch[rows] > 76.0)
    keys[:, 2] = fire_wind.long()

    # In air: drift aggressively onto opponent, break shield with Axe if needed, else Density smash!
    keys[:, 0] = torch.where(air | (flat > 3.5), 2, 1)
    keys[:, 3] = (keys[:, 0] == 2).long()
    # Lateral air-flank when opponent is shielding!
    opp_guard = sim.use_kind[other] == USE_SHIELD
    keys[:, 1] = torch.where(air & opp_guard, torch.where(rows % 2 == 0, 0, 2), 1)

    in_reach = melee_in_reach(rel, view_vector(sim.yaw[rows], sim.pitch[rows]))
    air_smash = air & in_reach & (sim.fall[rows] > 1.5)
    mace_kind = torch.where(sim.fall[rows] > 5.0, DENSITY, BREACH)
    air_slot = torch.where(opp_guard & (sim.fall[rows] < 6.0), AXE, mace_kind)

    ground_hit = on_g & ~want_launch & in_reach & (sim.ticker[rows] >= 12.0)
    slot = torch.where(want_launch, WIND,
                       torch.where(air, air_slot,
                                   torch.where(ground_hit, BREACH, SWORD)))
    attack = air_smash | ground_hit
    use = fire_wind

    keys[:, 4] = slot + 1
    keys[:, 6] = attack.long()
    keys[:, 7] = use.long()
    _clean_brew(sim, rows, keys, on_g & (flat > 11.0))
    return keys


def spear_zoner(sim: ArsenalSim, rows) -> torch.Tensor:
    """3.2-4.5b Spear spacing specialist: jabs, lunges, and Spear->Breach reach-swaps."""
    k = len(rows)
    keys = torch.tensor(IDLE).repeat(k, 1)
    other = sim.other[rows]
    rel = sim.pos[other] - sim.pos[rows]
    flat = torch.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2)
    yaw_err, pitch_err = aim_error(rel, sim.yaw[rows], sim.pitch[rows])

    keys[:, 8] = _bin(YAW_T, yaw_err.clamp(-90, 90))
    keys[:, 9] = _bin(PITCH_T, pitch_err.clamp(-90, 90))

    # Strict 3.2-4.4b spacing kite
    keys[:, 0] = torch.where(flat < 3.1, 0, torch.where(flat > 4.2, 2, 1))
    keys[:, 3] = (flat > 4.2).long()
    age = sim.age[rows % sim.n]
    keys[:, 1] = torch.where((age // 14) % 2 == 0, 0, 2)

    direction = view_vector(sim.yaw[rows], sim.pitch[rows])
    in_spear = spear_in_reach(rel, direction)
    holding_spear = sim.attr_slot[rows] == SPEAR
    ready = sim.ticker[rows] >= 20.0
    opp_guard = sim.use_kind[other] == USE_SHIELD

    # Alternate Spear->Breach reach-swaps and Spear jabs from 3.0-4.4 blocks!
    reach_swap = holding_spear & in_spear & ready & ~opp_guard & ((age % 3) != 0)
    spear_jab = in_spear & (sim.ticker[rows] >= 23.0) & ~reach_swap
    break_sh = opp_guard & melee_in_reach(rel, direction) & (sim.ticker[rows] >= 18.0)

    # Shield if opponent dives from above
    diving = ~sim.on_ground[other] & (sim.fall[other] > 2.5) & (flat < 6.0) & (sim.shield_cd[rows] <= 0)

    slot = torch.where(diving, SHIELD,
                       torch.where(break_sh, AXE,
                                   torch.where(reach_swap, BREACH, SPEAR)))
    attack = (reach_swap | spear_jab | break_sh) & ~diving
    use = diving

    keys[:, 4] = slot + 1
    keys[:, 6] = attack.long()
    keys[:, 7] = use.long()
    _clean_brew(sim, rows, keys, (flat > 10.0) & ~diving)
    return keys


def sword_master(sim: ArsenalSim, rows) -> torch.Tensor:
    """
    Advanced sword / breach-swap sparring partner:
    charged hits only, W-tap sprint resets, jump crits with sprint released while falling,
    circle strafes, S-tap spacing, and sword->breach swaps on the attack tick.
    """
    k = len(rows)
    keys = torch.tensor(IDLE).repeat(k, 1)
    other = sim.other[rows]
    rel = sim.pos[other] - sim.pos[rows]
    flat = torch.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2)
    yaw_err, pitch_err = aim_error(rel, sim.yaw[rows], sim.pitch[rows])
    keys[:, 8] = _bin(YAW_T, yaw_err.clamp(-90, 90))
    keys[:, 9] = _bin(PITCH_T, pitch_err.clamp(-90, 90))

    age = sim.age[rows % sim.n]
    falling = ~sim.on_ground[rows] & (sim.fall[rows] > 0.0)
    rising = ~sim.on_ground[rows] & ~falling
    charged = sim.ticker[rows] >= 12.0
    in_reach = melee_in_reach(rel, view_vector(sim.yaw[rows], sim.pitch[rows]))
    opp_guard = (sim.use_kind[other] == USE_SHIELD) & (flat < 4.0)

    # Circle-strafe at sword range; S-tap if stacked too close; close if far.
    keys[:, 1] = torch.where(flat < 4.8, torch.where(((age // 9) + rows) % 2 == 0, 0, 2), 1)
    too_close = flat < 1.7
    keys[:, 0] = torch.where(too_close, 0, torch.where(flat > 2.5, 2, 1))
    # Sprint to close or to W-tap; drop sprint in the air so a falling swing can crit.
    keys[:, 3] = ((flat > 2.4) & sim.on_ground[rows] & ~too_close).long()
    want_crit = charged & (flat < 3.3) & (flat > 1.6) & ~opp_guard
    keys[:, 2] = (want_crit & sim.on_ground[rows] & (age % 11 == 0)).long()
    keys[:, 3] = torch.where(rising | falling, 0, keys[:, 3])
    keys[:, 0] = torch.where(falling, 1, keys[:, 0])          # release W before the crit

    crit_swing = falling & charged & in_reach & ~sim.sprinting[rows]
    sprint_swing = sim.on_ground[rows] & charged & in_reach & ~opp_guard & ~want_crit
    axe_swing = opp_guard & charged & in_reach
    swing = crit_swing | sprint_swing | axe_swing
    # Charge on the sword, swap to breach on the click; axe if they are shielding.
    slot = torch.where(axe_swing, AXE, torch.where(swing & ~axe_swing, BREACH, SWORD))
    keys[:, 4] = slot + 1
    keys[:, 6] = swing.long()
    _clean_brew(sim, rows, keys, (flat > 10.0) & sim.on_ground[rows])
    return keys


ARCHETYPES = {
    "rushdown": rushdown,
    "turtle_counter": turtle_counter,
    "sky_mace": sky_mace,
    "spear_zoner": spear_zoner,
    "sword_master": sword_master,
}
