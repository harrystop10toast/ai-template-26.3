#!/usr/bin/env python3
"""
Pearl-catch geometry used only for training demos and exams.

An ender pearl is a parabola (gravity 0.03, drag 0.99). A wind charge is a straight
line at speed 1.5 with no gravity. The catch is the intercept of those two paths.
A wind-charge jump first adds upward velocity, so the pearl flies higher.
"""
import torch

from arsenal_sim import (DENSITY, IDLE, PEARL, PITCH_BINS, WIND, YAW_BINS, aim_error,
                         melee_in_reach, view_vector)

YAW_T = torch.tensor(YAW_BINS)
PITCH_T = torch.tensor(PITCH_BINS)


def nearest_bin(bins, delta):
    return (bins[None] - delta[:, None]).abs().argmin(1)


def predict_pearl(pos, vel, ticks):
    p, v = pos.clone(), vel.clone()
    for _ in range(int(ticks)):
        v = v.clone()
        p = p.clone()
        v[:, 1] -= 0.03
        v *= 0.99
        p += v
    return p


def intercept(sim, rows):
    """Look direction that meets the flying pearl, preferring a rising intercept."""
    eye = sim.pos[rows] + torch.tensor([0.0, 1.52, 0.0])
    carried = sim.vel[rows] * torch.stack([
        torch.ones(len(rows)), (~sim.on_ground[rows]).float(), torch.ones(len(rows))], 1)
    best_err = torch.full((len(rows),), 1e9)
    best_yaw = sim.yaw[rows].clone()
    best_pitch = sim.pitch[rows].clone()
    for lead in range(1, 45):
        future = predict_pearl(sim.pearl_pos[rows], sim.pearl_vel[rows], lead)
        need = future - eye - carried * lead
        dist = need.norm(dim=1)
        err = (dist - 1.5 * lead).abs()
        rising = future[:, 1] >= sim.pearl_pos[rows][:, 1] - 0.2
        err = torch.where(rising, err, err + 8.0)
        better = err < best_err
        yaw = torch.rad2deg(torch.atan2(-need[:, 0], need[:, 2]))
        horiz = torch.sqrt(need[:, 0] ** 2 + need[:, 2] ** 2).clamp(min=0.05)
        pitch = -torch.rad2deg(torch.atan2(need[:, 1], horiz))
        best_err = torch.where(better, err, best_err)
        best_yaw = torch.where(better, yaw, best_yaw)
        best_pitch = torch.where(better, pitch, best_pitch)
    return best_yaw, best_pitch, best_err


def idle(n):
    return torch.tensor(IDLE).repeat(n, 1)


def demo_keys(sim, n, state):
    """Scripted catch used only to seed and measure the technique."""
    keys = idle(n)
    rows = torch.arange(n)
    boost = state["boost"]
    pearl_pitch = state["pearl_pitch"]
    boosted = state["boosted"]
    pearl_thrown = state["pearl_thrown"]
    wind_thrown = state["wind_thrown"]
    caught = state["caught"]

    if boost.any():
        need_boost = boost & (~boosted) & (~pearl_thrown)
        if need_boost.any():
            keys[need_boost, 9] = nearest_bin(PITCH_T, 89.0 - sim.pitch[:n][need_boost])
            keys[need_boost, 4] = torch.where(sim.slot[:n][need_boost] != WIND, WIND + 1, 0)
            keys[need_boost, 2] = 1
            keys[need_boost, 0] = 1
            keys[need_boost, 7] = ((sim.pitch[:n][need_boost] > 75.0)
                                   & (sim.wind_cd[:n][need_boost] <= 0)
                                   & (sim.use_cd[:n][need_boost] <= 0)).long()
            state["boosted"] |= need_boost & (~sim.on_ground[:n]) & (sim.vel[:n, 1] > 0.25)

    ready_pearl = (~pearl_thrown) & ((~boost) | state["boosted"])
    need_pearl = ready_pearl & (~sim.pearl_on[:n])
    if need_pearl.any():
        keys[need_pearl, 9] = nearest_bin(PITCH_T, pearl_pitch[need_pearl] - sim.pitch[:n][need_pearl])
        keys[need_pearl, 4] = torch.where(sim.slot[:n][need_pearl] != PEARL, PEARL + 1, 0)
        can = (need_pearl & (sim.pitch[:n] < pearl_pitch + 8.0)
               & (sim.use_cd[:n] <= 0) & (sim.pearl_cd[:n] <= 0))
        keys[need_pearl, 7] = can[need_pearl].long()

    state["pearl_thrown"] |= sim.pearl_on[:n] | (sim.stats["pearl_throws"][:n] > 0)
    need_wind = state["pearl_thrown"] & sim.pearl_on[:n] & (~caught) & (~wind_thrown)
    if need_wind.any():
        idx = torch.nonzero(need_wind).flatten()
        yaw, pitch, _ = intercept(sim, idx)
        keys[idx, 8] = nearest_bin(YAW_T, (yaw - sim.yaw[idx] + 180.0) % 360.0 - 180.0)
        keys[idx, 9] = nearest_bin(PITCH_T, pitch - sim.pitch[idx])
        keys[idx, 4] = torch.where(sim.slot[idx] != WIND, WIND + 1, 0)
        yaw_ok = ((sim.yaw[idx] - yaw + 180.0) % 360.0 - 180.0).abs() < 14.0
        pitch_ok = (sim.pitch[idx] - pitch).abs() < 12.0
        ready = ((sim.use_cd[idx] <= 0) & (sim.wind_cd[idx] <= 0) & (sim.slot[idx] == WIND)
                 & yaw_ok & pitch_ok)
        keys[idx, 7] = ready.long()
        state["wind_thrown"][idx] |= ready

    air = caught & (~sim.on_ground[:n])
    if air.any():
        idx = torch.nonzero(air).flatten()
        rel = sim.pos[n:][idx] - sim.pos[idx]
        yaw_err, pitch_err = aim_error(rel, sim.yaw[idx], sim.pitch[idx])
        keys[idx, 8] = nearest_bin(YAW_T, yaw_err.clamp(-90.0, 90.0))
        keys[idx, 9] = nearest_bin(PITCH_T, pitch_err.clamp(-90.0, 90.0))
        keys[idx, 0] = 2
        keys[idx, 3] = 1
        keys[idx, 4] = torch.where(sim.slot[idx] != DENSITY, DENSITY + 1, 0)
        reach = melee_in_reach(rel, view_vector(sim.yaw[idx], sim.pitch[idx]))
        keys[idx, 6] = (reach & (sim.fall[idx] > 1.5)).long()
    return keys


def new_state(n, boost, pearl_pitch):
    return {
        "boost": boost,
        "pearl_pitch": pearl_pitch,
        "boosted": torch.zeros(n, dtype=torch.bool),
        "pearl_thrown": torch.zeros(n, dtype=torch.bool),
        "wind_thrown": torch.zeros(n, dtype=torch.bool),
        "caught": torch.zeros(n, dtype=torch.bool),
    }


def infer_state(sim, n, boost, pearl_pitch):
    pearl_thrown = sim.pearl_on[:n] | (sim.stats["pearl_throws"][:n] > 0)
    caught = sim.stats["pearl_catches"][:n] > 0
    boosted = (~boost) | pearl_thrown | (~sim.on_ground[:n]) | (sim.stats["wind_launches"][:n] > 0)
    wind_thrown = caught | (pearl_thrown & (sim.wind_on[:n] | (sim.wind_cd[:n] > 0)))
    return {
        "boost": boost,
        "pearl_pitch": pearl_pitch,
        "boosted": boosted,
        "pearl_thrown": pearl_thrown,
        "wind_thrown": wind_thrown,
        "caught": caught,
    }