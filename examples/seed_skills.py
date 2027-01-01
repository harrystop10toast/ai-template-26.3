#!/usr/bin/env python3
"""
Disjoint KL-anchored skill seeding (AlphaStar-style warm-start) for spear / mace PPO.

Seeds all 6 advanced techniques from neutral combat states into a pure neural SB3 PPO
checkpoint without corrupting the base policy's 2.4B-step combat mastery, by filtering
the KL-anchor combat states so they never contradict the 6 skill trigger regimes:

  1. CATCH       (straight-up pearl catch -> 20-block Density smash)
  2. GRAPPLE     (ballistic-lead aerial pearl grapple -> midair hit)
  3. HEAL        (safe-range 32-tick golden apple when hurt)
  4. BLOCK       (snap-shield diving Density smash)
  5. WINDUP+DENS (jump + wind charge -> high Density smash)
  6. DUAL BREW   (fetch & throw Strength II + Speed II, stow hotbar slot)

    ./venv/bin/python3 examples/seed_skills.py BASE.zip OUT.zip
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from stable_baselines3 import PPO

import train_arsenal as T
import train_drills as D
import train_pro as P
import train_super as S
from arsenal_sim import (ACTION_DIMS, APPLE, BREACH, DENSITY, IDLE, PEARL, PITCH_BINS, POTION,
                         SHIELD, SPEAR, SWORD, USE_APPLE, USE_SHIELD, WIND, YAW_BINS, ArsenalSim,
                         aim_error, melee_in_reach, view_vector)

YAW_T = torch.tensor(YAW_BINS)
PITCH_T = torch.tensor(PITCH_BINS)


def nearest_bin(bins: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    return (bins[None] - delta[:, None]).abs().argmin(1)


def collect_catch_demos(n=900):
    """Unassisted straight-up pearl catch -> air-drift -> 20-block Density smash."""
    sim = ArsenalSim(n)
    sim.reset(torch.ones(n, dtype=torch.bool), varied=False)
    sim.late[:] = 0.0
    heading = torch.rand(n) * 2 * torch.pi
    way = torch.stack([torch.cos(heading), torch.zeros(n), torch.sin(heading)], 1)
    # 4..12 blocks lets the 20-block fall air-drift straight onto the opponent for a one-shot smash;
    # include some 12..24 blocks so catch also fires at longer range.
    close = torch.rand(n) < 0.7
    dist_init = torch.where(close, 3.5 + torch.rand(n) * 7.5, 11.0 + torch.rand(n) * 13.0)
    sim.pos[:n] = 0.0
    sim.pos[n:] = way * dist_init[:, None]
    sim.vel[:] = 0.0
    sim.on_ground[:] = True
    facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
    sim.yaw[:n] = facing + (torch.rand(n) - 0.5) * 30.0
    sim.yaw[n:] = facing + 180.0
    sim.pitch[:] = 0.0
    sim.health[:] = 20.0
    # Buffed so CATCH never conflicts with BREW (drink Strength+Speed first, then pearl-catch!).
    sim.buff[:n] = 1800.0
    sim.speed_buff[:n] = 1800.0
    sim.hold(torch.arange(n), torch.randint(0, 6, (n,)))
    sim.history[:, :n], sim.history[:, n:] = sim.pos[:n], sim.pos[n:]

    obs_buf, act_buf, alive_buf = [], [], []
    alive = torch.ones(n, dtype=torch.bool)
    caught_ever = torch.zeros(n, dtype=torch.bool)
    smashed_ever = torch.zeros(n, dtype=torch.bool)
    guard_mode = torch.rand(n) < 0.65

    for t in range(120):
        obs = sim.observation()[:n]
        keys = torch.tensor(IDLE).repeat(n, 1)
        theirs = torch.tensor(IDLE).repeat(n, 1)
        T.look_at(sim, torch.arange(n, 2 * n), theirs, most=30.0)
        # Drop shield while learner dives from >8 blocks so smash demos connect cleanly.
        diving = caught_ever & (sim.pos[:n, 1] > 4.0)
        theirs[:, 4] = torch.where(guard_mode & ~diving, SHIELD, SWORD) + 1
        theirs[:, 7] = (guard_mode & ~diving).long()

        rel = sim.pos[n:] - sim.pos[:n]
        yaw_err, pitch_err = aim_error(rel, sim.yaw[:n], sim.pitch[:n])

        need_pearl = ~caught_ever & ~sim.pearl_on[:n] & sim.on_ground[:n]
        wait_wind = ~caught_ever & sim.pearl_on[:n] & sim.on_ground[:n]
        in_air = caught_ever & ~sim.on_ground[:n]

        p_up = nearest_bin(PITCH_T, -89.5 - sim.pitch[:n])
        y_face = nearest_bin(YAW_T, yaw_err.clamp(-90, 90))
        keys[need_pearl, 9] = p_up[need_pearl]
        keys[need_pearl, 8] = y_face[need_pearl]
        keys[need_pearl, 4] = torch.where(sim.slot[:n][need_pearl] != PEARL, PEARL + 1, 0)
        keys[need_pearl, 7] = (sim.pitch[:n][need_pearl] <= -86.5).long()

        keys[wait_wind, 9] = p_up[wait_wind]
        keys[wait_wind, 4] = torch.where(sim.slot[:n][wait_wind] != WIND, WIND + 1, 0)
        keys[wait_wind, 7] = ((sim.use_cd[:n][wait_wind] <= 1.0)
                              & (sim.slot[:n][wait_wind] == WIND)).long()

        keys[in_air, 8] = nearest_bin(YAW_T, yaw_err[in_air].clamp(-90, 90))
        keys[in_air, 9] = nearest_bin(PITCH_T, pitch_err[in_air].clamp(-90, 90))
        keys[in_air, 0] = 2
        keys[in_air, 3] = 1
        keys[in_air, 4] = torch.where(sim.slot[:n][in_air] != DENSITY, DENSITY + 1, 0)
        reach = melee_in_reach(rel, view_vector(sim.yaw[:n], sim.pitch[:n]))
        keys[in_air, 6] = (reach[in_air] & (sim.fall[:n][in_air] > 1.5)).long()

        rec = alive & (need_pearl | wait_wind | in_air)
        obs_buf.append(obs.clone())
        act_buf.append(keys.clone())
        alive_buf.append(rec.clone())

        prev_c = sim.stats["pearl_catches"][:n].clone()
        prev_s = sim.stats["smashes"][:n].clone()
        _, done, _ = sim.step(torch.cat([keys, theirs]))
        caught_ever |= sim.stats["pearl_catches"][:n] > prev_c
        smashed_ever |= (sim.stats["smashes"][:n] > prev_s) & caught_ever
        alive &= ~done & ~smashed_ever
        if not alive.any():
            break

    keep = caught_ever
    obs_all = torch.stack(obs_buf, 0)[:, keep]
    act_all = torch.stack(act_buf, 0)[:, keep]
    msk_all = torch.stack(alive_buf, 0)[:, keep]
    print(f"  CATCH demos  : {int(keep.sum())}/{n} caught ({int(smashed_ever.sum())} smashed), "
          f"{int(msk_all.sum())} samples", flush=True)
    return obs_all[msk_all], act_all[msk_all]


def collect_grapple_demos(n=1200):
    """Unassisted aerial pearl grapple onto mid/high airborne opponent -> midair hit."""
    sim = ArsenalSim(n)
    sim.reset(torch.ones(n, dtype=torch.bool), varied=False)
    sim.late[:] = 0.0
    heading = torch.rand(n) * 2 * torch.pi
    way = torch.stack([torch.cos(heading), torch.zeros(n), torch.sin(heading)], 1)
    high_tier = torch.rand(n) < 0.5
    flat_d = torch.where(high_tier, 3.0 + torch.rand(n) * 9.0, 2.5 + torch.rand(n) * 7.5)
    sim.pos[:n] = 0.0
    sim.pos[n:] = way * flat_d[:, None]
    sim.pos[n:, 1] = torch.where(high_tier, 15.0 + torch.rand(n) * 15.0,
                                 7.0 + torch.rand(n) * 9.0)
    sim.vel[:] = 0.0
    sim.vel[n:, 1] = torch.where(high_tier, torch.rand(n) * 1.0, 0.3 + torch.rand(n) * 1.0)
    sim.on_ground[:n], sim.on_ground[n:] = True, False
    sim.impulse_y[n:] = 0.0
    facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
    sim.yaw[:n] = facing + (torch.rand(n) - 0.5) * 45.0
    sim.yaw[n:] = facing + 180.0
    sim.pitch[:n], sim.pitch[n:] = 0.0, 45.0
    sim.health[:] = 20.0
    buffed = torch.rand(n) < 0.5
    sim.buff[:n] = torch.where(buffed, 1800.0, 0.0)
    sim.speed_buff[:n] = torch.where(buffed, 1800.0, 0.0)
    sim.hold(torch.arange(n), torch.randint(0, 6, (n,)))
    sim.history[:, :n], sim.history[:, n:] = sim.pos[:n], sim.pos[n:]

    obs_buf, act_buf, alive_buf = [], [], []
    alive = torch.ones(n, dtype=torch.bool)
    tp_hit = torch.zeros(n, dtype=torch.bool)
    melee_done = torch.zeros(n, dtype=torch.bool)

    for t in range(85):
        obs = sim.observation()[:n]
        keys = torch.tensor(IDLE).repeat(n, 1)
        theirs = torch.tensor(IDLE).repeat(n, 1)
        T.look_at(sim, torch.arange(n, 2 * n), theirs, most=30.0)

        rel = sim.pos[n:] - sim.pos[:n]
        dist = rel.norm(dim=1).clamp(min=1.0)
        tof = (dist / 1.46).clamp(1.0, 22.0)
        pred = rel.clone()
        pred[:, 0] += sim.vel[n:, 0] * tof
        pred[:, 2] += sim.vel[n:, 2] * tof
        pred_y = (sim.pos[n:, 1] + sim.vel[n:, 1] * tof - 0.038 * tof * tof).clamp(min=0.5)
        pred[:, 1] = pred_y - sim.pos[:n, 1] + 0.014 * tof * tof

        y_lead, p_lead = aim_error(pred, sim.yaw[:n], sim.pitch[:n])
        y_dir, p_dir = aim_error(rel, sim.yaw[:n], sim.pitch[:n])

        aiming_throw = ~tp_hit & ~sim.pearl_on[:n] & (sim.pos[n:, 1] > 4.0) & (sim.pearl_cd[:n] <= 0)
        in_flight = ~tp_hit & sim.pearl_on[:n]
        after_tp = tp_hit & ~melee_done

        keys[aiming_throw, 8] = nearest_bin(YAW_T, y_lead[aiming_throw].clamp(-90, 90))
        keys[aiming_throw, 9] = nearest_bin(PITCH_T, p_lead[aiming_throw].clamp(-90, 90))
        keys[aiming_throw, 4] = torch.where(sim.slot[:n][aiming_throw] != PEARL, PEARL + 1, 0)
        aligned = (y_lead.abs() < 3.5) & (p_lead.abs() < 3.5) & (sim.slot[:n] == PEARL)
        keys[aiming_throw, 7] = aligned[aiming_throw].long()

        keys[in_flight, 8] = nearest_bin(YAW_T, y_dir[in_flight].clamp(-90, 90))
        keys[in_flight, 9] = nearest_bin(PITCH_T, p_dir[in_flight].clamp(-90, 90))
        keys[in_flight, 4] = torch.where(sim.slot[:n][in_flight] != SWORD, SWORD + 1, 0)

        keys[after_tp, 8] = nearest_bin(YAW_T, y_dir[after_tp].clamp(-90, 90))
        keys[after_tp, 9] = nearest_bin(PITCH_T, p_dir[after_tp].clamp(-90, 90))
        keys[after_tp, 0] = 2
        keys[after_tp, 3] = 1
        weapon = torch.where(sim.fall[:n] > 1.5, DENSITY, SWORD)
        keys[after_tp, 4] = torch.where(sim.slot[:n][after_tp] != weapon[after_tp],
                                        weapon[after_tp] + 1, 0)
        reach = melee_in_reach(rel, view_vector(sim.yaw[:n], sim.pitch[:n]))
        keys[after_tp, 6] = reach[after_tp].long()

        rec = alive & (aiming_throw | in_flight | after_tp)
        obs_buf.append(obs.clone())
        act_buf.append(keys.clone())
        alive_buf.append(rec.clone())

        was_on = sim.pearl_on[:n].clone()
        prev_h = sim.stats["melee_hits"][:n].clone()
        opp_y_pre = sim.pos[n:, 1].clone()
        _, done, _ = sim.step(torch.cat([keys, theirs]))
        landed_tp = (was_on & ~sim.pearl_on[:n] & (sim.pos[:n, 1] > 3.0)
                     & ((sim.pos[n:] - sim.pos[:n]).norm(dim=1) < 4.5))
        tp_hit |= landed_tp
        melee_done |= (sim.stats["melee_hits"][:n] > prev_h) & tp_hit & (opp_y_pre > 4.0)
        alive &= ~done & ~melee_done
        if not alive.any():
            break

    keep = melee_done
    obs_all = torch.stack(obs_buf, 0)[:, keep]
    act_all = torch.stack(act_buf, 0)[:, keep]
    msk_all = torch.stack(alive_buf, 0)[:, keep]
    print(f"  GRAPPLE demos: {int(tp_hit.sum())}/{n} tp-hit ({int(keep.sum())} midair-hit), "
          f"{int(msk_all.sum())} samples", flush=True)
    return obs_all[msk_all], act_all[msk_all]


def collect_heal_demos(n=600):
    """Safe-range golden apple eating from neutral weapon (hurt + low stamina)."""
    sim = ArsenalSim(n)
    sim.reset(torch.ones(n, dtype=torch.bool), varied=False)
    sim.late[:] = 0.0
    heading = torch.rand(n) * 2 * torch.pi
    way = torch.stack([torch.cos(heading), torch.zeros(n), torch.sin(heading)], 1)
    sim.pos[:n] = 0.0
    sim.pos[n:] = way * (15.0 + torch.rand(n) * 15.0)[:, None]
    sim.vel[:] = 0.0
    sim.on_ground[:] = True
    facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
    sim.yaw[:n] = facing + (torch.rand(n) - 0.5) * 60.0
    sim.yaw[n:] = facing + 180.0
    sim.pitch[:] = 0.0
    sim.health[:n] = 3.0 + torch.rand(n) * 9.0
    sim.health[n:] = 20.0
    sim.food[:n] = 5.0 + torch.rand(n) * 15.0
    buffed = torch.rand(n) < 0.5
    sim.buff[:n] = torch.where(buffed, 1800.0, 0.0)
    sim.speed_buff[:n] = torch.where(buffed, 1800.0, 0.0)
    sim.hold(torch.arange(n), torch.randint(0, 6, (n,)))
    sim.history[:, :n], sim.history[:, n:] = sim.pos[:n], sim.pos[n:]

    obs_buf, act_buf, alive_buf = [], [], []
    alive = torch.ones(n, dtype=torch.bool)
    ate = torch.zeros(n, dtype=torch.bool)
    walk_in = torch.rand(n) < 0.5

    for t in range(50):
        obs = sim.observation()[:n]
        keys = torch.tensor(IDLE).repeat(n, 1)
        theirs = torch.tensor(IDLE).repeat(n, 1)
        T.look_at(sim, torch.arange(n, 2 * n), theirs, most=30.0)
        theirs[:, 0] = torch.where(walk_in, 2, 1)
        theirs[:, 4] = torch.where(walk_in, SWORD, SHIELD) + 1
        theirs[:, 7] = (~walk_in).long()

        rel = sim.pos[n:] - sim.pos[:n]
        yaw_err, pitch_err = aim_error(rel, sim.yaw[:n], sim.pitch[:n])
        keys[:, 8] = nearest_bin(YAW_T, yaw_err.clamp(-30, 30))
        keys[:, 9] = nearest_bin(PITCH_T, pitch_err.clamp(-30, 30))
        keys[:, 0] = 0
        keys[:, 4] = torch.where(sim.slot[:n] != APPLE, APPLE + 1, 0)
        keys[:, 7] = 1

        obs_buf.append(obs.clone())
        act_buf.append(keys.clone())
        alive_buf.append(alive.clone())

        prev_a = sim.stats["apples_eaten"][:n].clone()
        _, done, _ = sim.step(torch.cat([keys, theirs]))
        ate |= sim.stats["apples_eaten"][:n] > prev_a
        alive &= ~done & ~ate
        if not alive.any():
            break

    keep = ate
    obs_all = torch.stack(obs_buf, 0)[:, keep]
    act_all = torch.stack(act_buf, 0)[:, keep]
    msk_all = torch.stack(alive_buf, 0)[:, keep]
    print(f"  HEAL demos   : {int(keep.sum())}/{n} ate, {int(msk_all.sum())} samples", flush=True)
    return obs_all[msk_all], act_all[msk_all]


def collect_block_demos(n=600):
    """Snap-shield an incoming diving Density smash."""
    sim = ArsenalSim(n)
    sim.reset(torch.ones(n, dtype=torch.bool), varied=False)
    sim.late[:] = 0.0
    heading = torch.rand(n) * 2 * torch.pi
    way = torch.stack([torch.cos(heading), torch.zeros(n), torch.sin(heading)], 1)
    sim.pos[:n] = 0.0
    sim.pos[n:] = way * (torch.rand(n) * 2.2)[:, None]
    sim.pos[n:, 1] = 6.0 + torch.rand(n) * 10.0
    sim.vel[:] = 0.0
    sim.on_ground[:n], sim.on_ground[n:] = True, False
    facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
    sim.yaw[:n] = facing + (torch.rand(n) - 0.5) * 45.0
    sim.yaw[n:] = facing + 180.0
    sim.pitch[:n], sim.pitch[n:] = 0.0, 80.0
    sim.health[:] = 20.0
    sim.hold(torch.arange(n, 2 * n), DENSITY)
    sim.hold(torch.arange(n), torch.randint(0, 6, (n,)))
    no_dodge = torch.rand(n) < 0.6
    sim.winds[:n] = torch.where(no_dodge, 0.0, 64.0)
    sim.pearls[:n] = torch.where(no_dodge, 0.0, 16.0)
    sim.history[:, :n], sim.history[:, n:] = sim.pos[:n], sim.pos[n:]

    obs_buf, act_buf, alive_buf = [], [], []
    alive = torch.ones(n, dtype=torch.bool)
    blocked = torch.zeros(n, dtype=torch.bool)

    for t in range(45):
        obs = sim.observation()[:n]
        keys = torch.tensor(IDLE).repeat(n, 1)
        theirs = torch.tensor(IDLE).repeat(n, 1)
        T.look_at(sim, torch.arange(n, 2 * n), theirs, most=90.0)
        theirs[:, 4] = DENSITY + 1
        rel_b = sim.pos[:n] - sim.pos[n:]
        flat_b = torch.sqrt(rel_b[:, 0] ** 2 + rel_b[:, 2] ** 2)
        theirs[:, 0] = torch.where(flat_b > 0.8, 2, 1)
        reach_b = melee_in_reach(rel_b, view_vector(sim.yaw[n:], sim.pitch[n:]))
        theirs[:, 6] = (reach_b & (sim.fall[n:] > 1.5)).long()

        rel = sim.pos[n:] - sim.pos[:n]
        yaw_err, pitch_err = aim_error(rel, sim.yaw[:n], sim.pitch[:n])
        keys[:, 8] = nearest_bin(YAW_T, yaw_err.clamp(-90, 90))
        keys[:, 9] = nearest_bin(PITCH_T, pitch_err.clamp(-45, 45))
        keys[:, 4] = torch.where(sim.slot[:n] != SHIELD, SHIELD + 1, 0)
        keys[:, 7] = 1

        obs_buf.append(obs.clone())
        act_buf.append(keys.clone())
        alive_buf.append(alive.clone())

        prev_b = sim.stats["shield_blocks"][:n].clone()
        _, done, _ = sim.step(torch.cat([keys, theirs]))
        blocked |= sim.stats["shield_blocks"][:n] > prev_b
        alive &= ~done & ~blocked
        if not alive.any():
            break

    keep = blocked
    obs_all = torch.stack(obs_buf, 0)[:, keep]
    act_all = torch.stack(act_buf, 0)[:, keep]
    msk_all = torch.stack(alive_buf, 0)[:, keep]
    print(f"  BLOCK demos  : {int(keep.sum())}/{n} blocked, {int(msk_all.sum())} samples", flush=True)
    return obs_all[msk_all], act_all[msk_all]


def collect_windup_demos(n=800):
    """Jump + wind charge launch (>8 blocks) -> high Density smash."""
    sim = ArsenalSim(n)
    sim.reset(torch.ones(n, dtype=torch.bool), varied=False)
    sim.late[:] = 0.0
    heading = torch.rand(n) * 2 * torch.pi
    way = torch.stack([torch.cos(heading), torch.zeros(n), torch.sin(heading)], 1)
    sim.pos[:n] = 0.0
    sim.pos[n:] = way * (1.0 + torch.rand(n) * 2.5)[:, None]
    sim.vel[:] = 0.0
    sim.on_ground[:] = True
    facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
    sim.yaw[:n] = facing + (torch.rand(n) - 0.5) * 30.0
    sim.yaw[n:] = facing + 180.0
    sim.pitch[:n] = 40.0 + torch.rand(n) * 50.0
    sim.health[:] = 20.0
    sim.hold(torch.arange(n), WIND)
    sim.history[:, :n], sim.history[:, n:] = sim.pos[:n], sim.pos[n:]

    obs_buf, act_buf, alive_buf = [], [], []
    alive = torch.ones(n, dtype=torch.bool)
    big_smashed = torch.zeros(n, dtype=torch.bool)
    launched = torch.zeros(n, dtype=torch.bool)

    for t in range(65):
        obs = sim.observation()[:n]
        keys = torch.tensor(IDLE).repeat(n, 1)
        theirs = torch.tensor(IDLE).repeat(n, 1)
        T.look_at(sim, torch.arange(n, 2 * n), theirs, most=30.0)

        rel = sim.pos[n:] - sim.pos[:n]
        yaw_err, pitch_err = aim_error(rel, sim.yaw[:n], sim.pitch[:n])

        launching = ~launched & sim.on_ground[:n]
        air = ~sim.on_ground[:n]

        keys[launching, 4] = torch.where(sim.slot[:n][launching] != WIND, WIND + 1, 0)
        keys[launching, 9] = nearest_bin(PITCH_T, 89.0 - sim.pitch[:n][launching])
        ready = sim.pitch[:n] > 82.0
        # Jump one tick before or same tick as wind charge to clear >8 blocks!
        keys[launching, 2] = ready[launching].long()
        keys[launching, 7] = ready[launching].long()

        keys[air, 8] = nearest_bin(YAW_T, yaw_err[air].clamp(-90, 90))
        keys[air, 9] = nearest_bin(PITCH_T, pitch_err[air].clamp(-90, 90))
        keys[air, 0] = 2
        keys[air, 3] = 1
        keys[air, 4] = torch.where(sim.slot[:n][air] != DENSITY, DENSITY + 1, 0)
        reach = melee_in_reach(rel, view_vector(sim.yaw[:n], sim.pitch[:n]))
        keys[air, 6] = (reach[air] & (sim.fall[:n][air] > 1.5)).long()

        rec = alive & (launching | air)
        obs_buf.append(obs.clone())
        act_buf.append(keys.clone())
        alive_buf.append(rec.clone())

        prev_b = sim.stats["big_smashes"][:n].clone()
        prev_w = sim.stats["wind_launches"][:n].clone()
        _, done, _ = sim.step(torch.cat([keys, theirs]))
        launched |= sim.stats["wind_launches"][:n] > prev_w
        big_smashed |= sim.stats["big_smashes"][:n] > prev_b
        alive &= ~done & ~big_smashed
        if not alive.any():
            break

    keep = big_smashed
    obs_all = torch.stack(obs_buf, 0)[:, keep]
    act_all = torch.stack(act_buf, 0)[:, keep]
    msk_all = torch.stack(alive_buf, 0)[:, keep]
    print(f"  WINDUP demos : {int(keep.sum())}/{n} big-smashed, {int(msk_all.sum())} samples", flush=True)
    return obs_all[msk_all], act_all[msk_all]


def collect_brew_demos(n=500):
    """Drink both Strength II and Speed II and stow the borrowed slot cleanly."""
    sim = ArsenalSim(n)
    sim.reset(torch.ones(n, dtype=torch.bool), varied=False)
    sim.late[:] = 0.0
    heading = torch.rand(n) * 2 * torch.pi
    way = torch.stack([torch.cos(heading), torch.zeros(n), torch.sin(heading)], 1)
    sim.pos[:n] = 0.0
    sim.pos[n:] = way * (16.0 + torch.rand(n) * 12.0)[:, None]
    sim.vel[:] = 0.0
    sim.on_ground[:] = True
    facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
    sim.yaw[:n], sim.yaw[n:] = facing, facing + 180.0
    sim.pitch[:] = 0.0
    sim.health[:] = 20.0
    sim.buff[:n], sim.speed_buff[:n] = 0.0, 0.0
    sim.hold(torch.arange(n), torch.randint(0, 6, (n,)))
    sim.history[:, :n], sim.history[:, n:] = sim.pos[:n], sim.pos[n:]

    obs_buf, act_buf, alive_buf = [], [], []
    alive = torch.ones(n, dtype=torch.bool)
    done_both = torch.zeros(n, dtype=torch.bool)

    for t in range(60):
        obs = sim.observation()[:n]
        keys = torch.tensor(IDLE).repeat(n, 1)
        theirs = torch.tensor(IDLE).repeat(n, 1)
        T.look_at(sim, torch.arange(n, 2 * n), theirs, most=30.0)
        theirs[:, 4], theirs[:, 7] = SHIELD + 1, 1

        T.brew(sim, torch.arange(n), keys, torch.ones(n, dtype=torch.bool))
        obs_buf.append(obs.clone())
        act_buf.append(keys.clone())
        alive_buf.append(alive.clone())

        _, done, _ = sim.step(torch.cat([keys, theirs]))
        done_both |= (sim.buff[:n] > 0) & (sim.speed_buff[:n] > 0) & (sim.fetched[:n] < 0)
        alive &= ~done & ~done_both
        if not alive.any():
            break

    keep = done_both
    obs_all = torch.stack(obs_buf, 0)[:, keep]
    act_all = torch.stack(act_buf, 0)[:, keep]
    msk_all = torch.stack(alive_buf, 0)[:, keep]
    print(f"  BREW demos   : {int(keep.sum())}/{n} dual-buffed, {int(msk_all.sum())} samples", flush=True)
    return obs_all[msk_all], act_all[msk_all]


def collect_density_demos(n=600):
    """Falling from high altitude (7..28 blocks): always switch to DENSITY mace and smash!"""
    sim = ArsenalSim(n)
    sim.reset(torch.ones(n, dtype=torch.bool), varied=False)
    sim.late[:] = 0.0
    heading = torch.rand(n) * 2 * torch.pi
    way = torch.stack([torch.cos(heading), torch.zeros(n), torch.sin(heading)], 1)
    sim.pos[:n] = 0.0
    sim.pos[n:] = way * (torch.rand(n) * 2.5)[:, None]
    sim.pos[:n, 1] = 7.0 + torch.rand(n) * 21.0
    sim.vel[:] = 0.0
    sim.on_ground[:n], sim.on_ground[n:] = False, True
    sim.impulse_y[:n] = 0.0
    facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
    sim.yaw[:n], sim.yaw[n:] = facing, facing + 180.0
    sim.pitch[:n], sim.pitch[n:] = 40.0 + torch.rand(n) * 50.0, 0.0
    sim.health[:] = 20.0
    sim.hold(torch.arange(n), torch.randint(0, 6, (n,)))
    sim.history[:, :n], sim.history[:, n:] = sim.pos[:n], sim.pos[n:]

    obs_buf, act_buf, alive_buf = [], [], []
    alive = torch.ones(n, dtype=torch.bool)
    smashed = torch.zeros(n, dtype=torch.bool)

    for t in range(55):
        obs = sim.observation()[:n]
        keys = torch.tensor(IDLE).repeat(n, 1)
        theirs = torch.tensor(IDLE).repeat(n, 1)
        T.look_at(sim, torch.arange(n, 2 * n), theirs, most=30.0)

        rel = sim.pos[n:] - sim.pos[:n]
        yaw_err, pitch_err = aim_error(rel, sim.yaw[:n], sim.pitch[:n])
        keys[:, 8] = nearest_bin(YAW_T, yaw_err.clamp(-90, 90))
        keys[:, 9] = nearest_bin(PITCH_T, pitch_err.clamp(-90, 90))
        keys[:, 0] = 2
        keys[:, 3] = 1
        keys[:, 4] = torch.where(sim.slot[:n] != DENSITY, DENSITY + 1, 0)
        reach = melee_in_reach(rel, view_vector(sim.yaw[:n], sim.pitch[:n]))
        keys[:, 6] = (reach & (sim.fall[:n] > 1.5)).long()

        obs_buf.append(obs.clone())
        act_buf.append(keys.clone())
        alive_buf.append(alive.clone())

        prev_s = sim.stats["smashes"][:n].clone()
        _, done, _ = sim.step(torch.cat([keys, theirs]))
        smashed |= (sim.stats["smashes"][:n] > prev_s) & (sim.slot[:n] == DENSITY)
        alive &= ~done & ~smashed
        if not alive.any():
            break

    keep = smashed
    obs_all = torch.stack(obs_buf, 0)[:, keep]
    act_all = torch.stack(act_buf, 0)[:, keep]
    msk_all = torch.stack(alive_buf, 0)[:, keep]
    print(f"  DENSITY demos: {int(keep.sum())}/{n} density-smashed, {int(msk_all.sum())} samples", flush=True)
    return obs_all[msk_all], act_all[msk_all]


@torch.no_grad()
def collect_disjoint_anchor(base_policy, league_policies, n=512, ticks=260):
    """Real combat + existing-skill states FILTERED so they never contradict the 6 new skill triggers."""
    sim = ArsenalSim(n)
    sim.reset(torch.ones(n, dtype=torch.bool), varied=True)
    sim.late[:] = 0.1
    kinds = torch.full((n,), T.PLAY)
    drill_list = [P.STUN, P.LUNGE, D.CHARGE, T.SHIELDED, T.DROP]
    chunk = int(n * 0.25) // len(drill_list)
    for i, k in enumerate(drill_list):
        kinds[n - (i + 1) * chunk : n - i * chunk] = k
    playing = n - len(drill_list) * chunk
    S.set_up_drills(sim, kinds, torch.ones(n, dtype=torch.bool))

    obs_list, logits_list = [], []
    opp_chunks = torch.arange(playing).chunk(len(league_policies))
    for t in range(ticks):
        obs = sim.observation()
        mine = obs[:n]
        latent = base_policy.mlp_extractor.forward_actor(mine)
        logits = base_policy.action_net(latent)

        rel = sim.pos[n:] - sim.pos[:n]
        flat = torch.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2)
        # Exclude states that overlap any of our 6 seeded skill triggers!
        conflict = (
            ((sim.pos[n:, 1] > 4.5) & sim.on_ground[:n])                                # GRAPPLE / BLOCK
            | ((sim.health[:n] < 13.0) & (flat > 11.0) & sim.on_ground[:n])             # HEAL
            | (sim.pearl_on[:n] & ((sim.pearl_pos[:n, 1] - sim.pos[:n, 1]) > 1.5))      # CATCH phase 2
            | ((sim.buff[:n] > 0) & (sim.speed_buff[:n] > 0) & (flat > 4.0) & sim.on_ground[:n]
               & (sim.use_kind[n:] == USE_SHIELD))                                      # CATCH phase 1
            | ((sim.slot[:n] == WIND) & (sim.pitch[:n] > 35.0) & sim.on_ground[:n])     # WINDUP
            | (sim.fall[:n] > 5.0)                                                      # DENSITY choice
            | (((sim.buff[:n] <= 0) | (sim.speed_buff[:n] <= 0)) & (flat > 12.0) & sim.on_ground[:n])  # BREW
        )
        keep = ~conflict
        if t % 2 == 0 and keep.any():
            obs_list.append(mine[keep].clone())
            logits_list.append(logits[keep].clone())

        act_a = T.act(base_policy, mine, deterministic=(t % 3 == 0))
        act_b = torch.zeros(n, len(ACTION_DIMS), dtype=torch.long)
        for pol, rows in zip(league_policies, opp_chunks):
            act_b[rows] = T.act(pol, obs[n:][rows], deterministic=(t % 2 == 0))
        for k in drill_list:
            rows = torch.nonzero(kinds == k).flatten()
            act_b[rows] = S.prop(k, sim, rows + n)
        _, done, _ = sim.step(torch.cat([act_a, act_b]))
        if done.any():
            sim.reset(done, varied=True)
            S.set_up_drills(sim, kinds, done)

    obs_t = torch.cat(obs_list, 0)
    log_t = torch.cat(logits_list, 0)
    print(f"  ANCHOR states: {len(obs_t)} disjoint combat+drill samples", flush=True)
    return obs_t, log_t


def multi_ce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    head_weights = [1.0, 1.0, 1.4, 1.0, 1.8, 1.4, 1.4, 1.8, 1.3, 1.6]
    loss = 0.0
    for part, col, w in zip(torch.split(logits, ACTION_DIMS, dim=1), targets.unbind(1), head_weights):
        loss = loss + w * F.cross_entropy(part, col, label_smoothing=0.005)
    return loss / sum(head_weights)


def multi_kl(new_logits: torch.Tensor, ref_logits: torch.Tensor) -> torch.Tensor:
    kl = 0.0
    for p_new, p_ref in zip(torch.split(new_logits, ACTION_DIMS, dim=1),
                            torch.split(ref_logits, ACTION_DIMS, dim=1)):
        log_q = F.log_softmax(p_new, dim=-1)
        p = F.softmax(p_ref, dim=-1)
        log_p = F.log_softmax(p_ref, dim=-1)
        kl = kl + (p * (log_p - log_q)).sum(dim=-1).mean()
    return kl


def main():
    torch.set_num_threads(6)
    torch.manual_seed(42)
    base_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    print(f"Loading base model: {base_path}", flush=True)
    model = PPO.load(str(base_path), device="cpu")
    policy = model.policy

    league_paths = [Path(p) for p in ("pvprl_arsenal_before_super_ppo.zip",
                                      "pvprl_arsenal_pro3.zip",
                                      "pvprl_arsenal_super3.zip") if Path(p).exists()]
    league = [PPO.load(str(p), device="cpu").policy.eval() for p in league_paths]

    print("Collecting all 7 skill demonstrations...", flush=True)
    demos = [
        collect_catch_demos(900),
        collect_grapple_demos(1400),
        collect_heal_demos(600),
        collect_block_demos(600),
        collect_windup_demos(800),
        collect_density_demos(600),
        collect_brew_demos(500),
    ]

    target_n = 15000
    demo_obs, demo_act = [], []
    for o, a in demos:
        idx = torch.randint(0, len(o), (target_n,))
        demo_obs.append(o[idx])
        demo_act.append(a[idx])
    demo_obs = torch.cat(demo_obs, 0)
    demo_act = torch.cat(demo_act, 0)

    print("Collecting disjoint KL-anchor combat states...", flush=True)
    anc_obs, anc_log = collect_disjoint_anchor(policy.eval(), league, n=512, ticks=260)

    policy.train()
    actor_params = list(policy.mlp_extractor.policy_net.parameters()) + list(policy.action_net.parameters())
    epochs = 24
    opt = torch.optim.AdamW(actor_params, lr=8e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-4)

    batch = 1024
    steps_per_epoch = len(demo_obs) // batch
    for ep in range(1, epochs + 1):
        d_perm = torch.randperm(len(demo_obs))
        a_perm = torch.randperm(len(anc_obs))
        bc_sum = kl_sum = 0.0
        for i in range(steps_per_epoch):
            di = d_perm[i * batch : (i + 1) * batch]
            start = (i * batch) % max(len(anc_obs) - batch, 1)
            ai = a_perm[start : start + batch]

            d_logits = policy.action_net(policy.mlp_extractor.forward_actor(demo_obs[di]))
            a_logits = policy.action_net(policy.mlp_extractor.forward_actor(anc_obs[ai]))
            loss_bc = multi_ce(d_logits, demo_act[di])
            loss_kl = multi_kl(a_logits, anc_log[ai])
            loss = loss_bc + 1.0 * loss_kl

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, 2.0)
            opt.step()
            bc_sum += float(loss_bc.detach())
            kl_sum += float(loss_kl.detach())
        sched.step()
        if ep in (1, 4, 8, 12, 16, 20, 24):
            print(f"  epoch {ep:2d}/{epochs} | bc={bc_sum / steps_per_epoch:.4f} | "
                  f"kl={kl_sum / steps_per_epoch:.4f}", flush=True)

    policy.eval()
    model.save(str(out_path))
    print(f"Saved skill-seeded checkpoint: {out_path}", flush=True)


if __name__ == "__main__":
    main()
