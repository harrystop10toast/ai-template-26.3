#!/usr/bin/env python3
"""
Ender-pearl intercept geometry.

Used for observation features, rewards, exams, and optional demo collection.
Live play does not call this as an aimer: the policy still chooses look bins
and the use click. A thrown pearl keeps the look from the throw tick; later
turns do not steer it.

Sim pearl flight:
    launch: direction * 1.5 + carried velocity (carried Y only if airborne)
    each tick: vel[1] -= 0.03; vel *= 0.99; pos += vel
Vanilla also adds a small random spread on the throw.
"""
from __future__ import annotations

import math

import torch

from arsenal_sim import EYE, HEIGHT, HALF

PEARL_SPEED = 1.5
PEARL_GRAVITY = 0.03
PEARL_DRAG = 0.99
THROW_EYE = EYE - 0.1          # arsenal_sim launches from pos + (0, EYE - 0.1, 0)
BODY = 0.9                     # aim at the middle of the opponent box
MAX_TOF = 36
SPREAD = 0.04                  # vanilla inaccuracy allowance, in launch-speed units
HIT_MARGIN = 0.3 + SPREAD      # sim box_entry margin plus spread slack


def carried_velocity(vel: torch.Tensor, on_ground: torch.Tensor) -> torch.Tensor:
    return vel * torch.stack([
        torch.ones_like(on_ground, dtype=vel.dtype),
        (~on_ground).to(vel.dtype),
        torch.ones_like(on_ground, dtype=vel.dtype),
    ], 1)


def look_from_dir(direction: torch.Tensor):
    horiz = torch.sqrt(direction[:, 0] ** 2 + direction[:, 2] ** 2).clamp(min=1e-6)
    yaw = torch.rad2deg(torch.atan2(-direction[:, 0], direction[:, 2]))
    pitch = -torch.rad2deg(torch.atan2(direction[:, 1], horiz))
    return yaw, pitch.clamp(-90.0, 90.0)


def dir_from_look(yaw: torch.Tensor, pitch: torch.Tensor) -> torch.Tensor:
    y, p = torch.deg2rad(yaw), torch.deg2rad(pitch)
    return torch.stack([-torch.sin(y) * torch.cos(p), -torch.sin(p),
                        torch.cos(y) * torch.cos(p)], 1)


def predict_opponent(rel: torch.Tensor, opp_vel: torch.Tensor,
                     opp_on_ground: torch.Tensor, ticks: torch.Tensor) -> torch.Tensor:
    """Where the opponent's body will be after `ticks` sim steps."""
    pos = rel.clone()
    vel = opp_vel.clone()
    ground = opp_on_ground.clone()
    # Vectorised fixed-horizon unroll, then pick the requested tick via a mask loop.
    max_t = int(ticks.max().item()) if ticks.numel() else 0
    max_t = max(1, min(MAX_TOF, max_t))
    chosen = pos.clone()
    want = ticks.clamp(1, MAX_TOF).long()
    for t in range(1, max_t + 1):
        pos = pos + vel
        slip = torch.where(ground, 0.546, 0.91)
        pos[:, 1] = pos[:, 1].clamp(min=0.0)
        ground = pos[:, 1] <= 0.0
        vel = vel.clone()
        vel[:, 0] *= slip
        vel[:, 2] *= slip
        vel[:, 1] = torch.where(ground, torch.zeros_like(vel[:, 1]),
                                (vel[:, 1] - 0.08) * 0.98)
        take = want == t
        chosen = torch.where(take[:, None], pos, chosen)
    chosen[:, 1] = chosen[:, 1] + BODY
    return chosen


def pearl_displacement(v0: torch.Tensor, ticks: torch.Tensor) -> torch.Tensor:
    """Closed-form pearl travel after `ticks` gravity-then-drag steps."""
    d = PEARL_DRAG
    g = PEARL_GRAVITY
    n = ticks.clamp(min=1).to(v0.dtype)
    dn = torch.pow(torch.tensor(d, dtype=v0.dtype), n)
    geom = d * (1.0 - dn) / (1.0 - d)                 # sum_{k=1}^n d^k
    disp = v0 * geom[:, None]
    # Gravity is applied before drag each tick: extra drop
    # sum_k g * d * (1 - d^k) / (1 - d) wait, derived below.
    # v_k = d^k v0 - e_y * g * d * (1 - d^k) / (1 - d)
    drop = g * d / (1.0 - d) * (n - geom)
    disp = disp.clone()
    disp[:, 1] = disp[:, 1] - drop
    return disp


def invert_launch(delta: torch.Tensor, ticks: torch.Tensor) -> torch.Tensor:
    """Initial pearl velocity that travels `delta` in `ticks` ticks."""
    d = PEARL_DRAG
    g = PEARL_GRAVITY
    n = ticks.clamp(min=1).to(delta.dtype)
    dn = torch.pow(torch.tensor(d, dtype=delta.dtype), n)
    geom = (d * (1.0 - dn) / (1.0 - d)).clamp(min=1e-4)
    drop = g * d / (1.0 - d) * (n - geom)
    v0 = delta / geom[:, None]
    v0 = v0.clone()
    v0[:, 1] = (delta[:, 1] + drop) / geom
    return v0


def simulate_miss(spawn: torch.Tensor, launch: torch.Tensor, target_at,
                  rel0: torch.Tensor, opp_vel: torch.Tensor,
                  opp_on_ground: torch.Tensor, max_ticks: int = MAX_TOF):
    """Closest distance from the flying pearl to the moving opponent body."""
    pos, vel = spawn.clone(), launch.clone()
    best = torch.full((spawn.shape[0],), 1e6)
    hit_tick = torch.full((spawn.shape[0],), float(max_ticks))
    opp = rel0.clone()
    ov = opp_vel.clone()
    ground = opp_on_ground.clone()
    for t in range(1, max_ticks + 1):
        vel = vel.clone()
        vel[:, 1] -= PEARL_GRAVITY
        vel *= PEARL_DRAG
        pos = pos + vel
        opp = opp + ov
        slip = torch.where(ground, 0.546, 0.91)
        opp[:, 1] = opp[:, 1].clamp(min=0.0)
        ground = opp[:, 1] <= 0.0
        ov = ov.clone()
        ov[:, 0] *= slip
        ov[:, 2] *= slip
        ov[:, 1] = torch.where(ground, torch.zeros_like(ov[:, 1]),
                               (ov[:, 1] - 0.08) * 0.98)
        body = opp.clone()
        body[:, 1] = body[:, 1] + BODY
        gap = (pos - (spawn.new_zeros(spawn.shape) + body)).norm(dim=1)
        # spawn is eye; `opp` is stored as rel from thrower feet, so body is in thrower-feet frame.
        # Convert pearl pos into the same frame: pearl is world-relative to thrower start.
        # We pass spawn/rel in thrower-local coordinates (origin = thrower feet).
        closer = gap < best
        best = torch.where(closer, gap, best)
        hit_tick = torch.where(closer, torch.full_like(hit_tick, float(t)), hit_tick)
        landed = pos[:, 1] <= 0.0
        if landed.all():
            break
    return best, hit_tick


def intercept(rel: torch.Tensor, vel: torch.Tensor, on_ground: torch.Tensor,
              opp_vel: torch.Tensor, opp_on_ground: torch.Tensor,
              yaw: torch.Tensor, pitch: torch.Tensor, iters: int = 8):
    """
    Look angles that send a pearl onto the opponent, plus current intercept error.

    Returns dict with want_yaw, want_pitch, yaw_err, pitch_err, tof, miss
    (miss = closest approach if thrown with the current look).
    """
    n = rel.shape[0]
    spawn = rel.new_zeros(n, 3)
    spawn[:, 1] = THROW_EYE
    carried = carried_velocity(vel, on_ground)
    dist = (rel + rel.new_tensor([0.0, BODY, 0.0]) - spawn).norm(dim=1).clamp(min=0.5)
    tof = (dist / PEARL_SPEED).clamp(1.0, float(MAX_TOF))
    want_yaw = yaw.clone()
    want_pitch = pitch.clone()

    for _ in range(iters):
        target = predict_opponent(rel, opp_vel, opp_on_ground, tof)
        delta = target - spawn
        v0 = invert_launch(delta, tof)
        need = v0 - carried
        speed = need.norm(dim=1, keepdim=True).clamp(min=1e-4)
        direction = need / speed
        # Keep the throw near vanilla launch speed; leftover is carried velocity.
        want_yaw, want_pitch = look_from_dir(direction)
        launch = dir_from_look(want_yaw, want_pitch) * PEARL_SPEED + carried
        miss, hit_tick = simulate_miss(spawn, launch, None, rel, opp_vel, opp_on_ground)
        tof = hit_tick.clamp(1.0, float(MAX_TOF))

    look = dir_from_look(yaw, pitch)
    now_launch = look * PEARL_SPEED + carried
    miss_now, _ = simulate_miss(spawn, now_launch, None, rel, opp_vel, opp_on_ground)
    yaw_err = (want_yaw - yaw + 180.0) % 360.0 - 180.0
    pitch_err = want_pitch - pitch
    return {
        "want_yaw": want_yaw,
        "want_pitch": want_pitch,
        "yaw_err": yaw_err,
        "pitch_err": pitch_err,
        "tof": tof,
        "miss": miss_now,
        "lined": (yaw_err.abs() < 8.0) & (pitch_err.abs() < 7.0) & (miss_now < 1.2),
    }


def intercept_features(s: dict[str, torch.Tensor]) -> torch.Tensor:
    """Appended observation columns. Same values in training and live play."""
    info = intercept(s["rel"], s["vel"], s["on_ground"].bool(),
                     s["opp_vel"], s["opp_on_ground"].bool(),
                     s["yaw"], s["pitch"])
    yaw_err, pitch_err = info["yaw_err"], info["pitch_err"]
    holding = (s["slot"] == 6).float()          # PEARL slot
    return torch.stack([
        yaw_err / 180.0,
        torch.tanh(yaw_err / 5.0),
        torch.tanh(yaw_err / 30.0),
        pitch_err / 90.0,
        torch.tanh(pitch_err / 5.0),
        torch.tanh(pitch_err / 30.0),
        info["tof"] / 20.0,
        (info["miss"] / 8.0).clamp(max=2.0),
        info["lined"].float(),
        holding,
        (~s["opp_on_ground"].bool()).float(),
        (s["pearls"] > 0).float(),
    ], 1).clamp(-10.0, 10.0)
