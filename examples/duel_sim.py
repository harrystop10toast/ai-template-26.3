#!/usr/bin/env python3
"""
Fast simulation of a 1.9+ sword duel on flat ground, many fights at once.

It contains game *rules* only (movement physics, sprint state, cooldown, crits, armor,
knockback, hit immunity, read from the 26.3 code). It contains no tactics: what to press
each tick is entirely up to the policy. The view is turned by the learned aim policy.

The observation is built by `observe()`, which duel_play.py also uses in the real game.
"""
from __future__ import annotations

import math

import torch

from aim_net import HALF_WIDTH, EYE_HEIGHT, MAX_TURN, angles, features

# forward (back, none, forward), strafe (right, none, left), jump, sprint key, attack
ACTION_DIMS = [3, 3, 2, 2, 2]
OBS_SIZE = 30

HEIGHT = 1.8
REACH = 3.0
MAX_HEALTH = 20.0
COOLDOWN_TICKS = 12.5       # sword, attack speed 1.6
WEAPON_DAMAGE = 7.0         # diamond sword
KNOCKBACK_LEVEL = 0         # no enchantments
ARMOR, TOUGHNESS, KB_RESIST = 20.0, 8.0, 0.0      # full diamond
IMMUNE_TICKS = 10


def observe(s: dict[str, torch.Tensor]) -> torch.Tensor:
    """
    Policy input from one player's point of view. All entries are (N,) or (N, 3):
    rel (opponent feet - own feet), yaw, opp_yaw, vel, opp_vel (blocks/tick),
    on_ground, sprinting, charge, health, opp_health, since_hurt, since_hit, last (N, 5),
    opp_on_ground, opp_sprinting, since_opp_swing.
    """
    yaw = torch.deg2rad(s["yaw"])
    fx, fz = -torch.sin(yaw), torch.cos(yaw)           # own forward; left is (fz, -fx)

    def local(v):
        return v[:, 0] * fx + v[:, 2] * fz, v[:, 0] * fz - v[:, 2] * fx

    rel_f, rel_l = local(s["rel"])
    flat = torch.sqrt(rel_f ** 2 + rel_l ** 2).clamp(min=0.1)
    vel_f, vel_l = local(s["vel"])
    opp_f, opp_l = local(s["opp_vel"])
    # Where the opponent is looking, relative to the line from them to me (0 = at me).
    facing = torch.deg2rad(s["opp_yaw"]) - torch.atan2(s["rel"][:, 0], -s["rel"][:, 2])
    columns = [
        rel_f / 5.0, rel_l / 5.0, s["rel"][:, 1], flat / 8.0,
        torch.tanh((flat - REACH) * 2.0),
        vel_f * 3.0, vel_l * 3.0, s["vel"][:, 1] * 3.0,
        opp_f * 3.0, opp_l * 3.0, s["opp_vel"][:, 1] * 3.0,
        s["on_ground"].float(), s["sprinting"].float(),
        s["charge"], (s["charge"] > 0.9).float(),
        s["health"] / MAX_HEALTH, s["opp_health"] / MAX_HEALTH,
        s["since_hurt"].clamp(max=20) / 20.0, s["since_hit"].clamp(max=20) / 20.0,
        torch.cos(facing), torch.sin(facing),
        s["last"][:, 0] - 1.0, s["last"][:, 1] - 1.0,
        s["last"][:, 2].float(), s["last"][:, 3].float(), s["last"][:, 4].float(),
        (s["rel"][:, 1] > 0.15).float(),
        s["opp_on_ground"].float(), s["opp_sprinting"].float(),
        s["since_opp_swing"].clamp(max=20) / 20.0,
    ]
    return torch.stack([c.float() for c in columns], dim=1)


def ray_hits(rel: torch.Tensor, yaw: torch.Tensor, pitch: torch.Tensor) -> torch.Tensor:
    """Vanilla-style pick: does the view ray reach the opponent's box within 3 blocks?"""
    y, p = torch.deg2rad(yaw), torch.deg2rad(pitch)
    direction = torch.stack([-torch.sin(y) * torch.cos(p), -torch.sin(p),
                             torch.cos(y) * torch.cos(p)], 1)
    direction = torch.where(direction.abs() < 1e-6, 1e-6, direction)
    half = torch.tensor([HALF_WIDTH, 0.0, HALF_WIDTH])
    top = torch.tensor([HALF_WIDTH, HEIGHT, HALF_WIDTH])
    eye = torch.tensor([0.0, EYE_HEIGHT, 0.0])
    near = (rel - half - eye) / direction
    far = (rel + top - eye) / direction
    enter = torch.minimum(near, far).amax(1)
    leave = torch.maximum(near, far).amin(1)
    return (leave >= enter.clamp(min=0.0)) & (enter <= REACH)


def reduced_damage(raw: torch.Tensor) -> torch.Tensor:
    points = torch.maximum(torch.full_like(raw, ARMOR / 5.0), ARMOR - 4.0 * raw / (TOUGHNESS + 8.0))
    return raw * (1.0 - points.clamp(max=20.0) / 25.0)


class DuelSim:
    """N arenas with two players each. Player p of arena i is row p * N + i."""

    def __init__(self, arenas: int, aim_model, max_ticks: int = 900):
        self.n = arenas
        m = 2 * arenas
        self.max_ticks = max_ticks
        self.aim = aim_model.policy
        self.other = torch.cat([torch.arange(arenas, m), torch.arange(0, arenas)])
        self.pos, self.vel = torch.zeros(m, 3), torch.zeros(m, 3)
        self.yaw, self.pitch = torch.zeros(m), torch.zeros(m)
        self.on_ground = torch.ones(m, dtype=torch.bool)
        self.sprinting = torch.zeros(m, dtype=torch.bool)       # client: decides speed
        self.kb_ready = torch.zeros(m, dtype=torch.bool)        # server: knockback / no crit
        self.since_swing = torch.zeros(m)
        self.health = torch.zeros(m)
        self.immune = torch.zeros(m)
        self.miss_time = torch.zeros(m)       # vanilla ignores clicks for 10 ticks after a miss
        self.jump_delay = torch.zeros(m)
        self.since_hurt, self.since_hit = torch.zeros(m), torch.zeros(m)
        self.last = torch.zeros(m, 5, dtype=torch.long)
        self.prev_aim = torch.zeros(m, 2)
        self.last_turn = torch.zeros(m, 2)
        self.age = torch.zeros(arenas, dtype=torch.long)
        self.history = torch.zeros(3, m, 3)     # recent positions: a client sees others late
        self.lag = torch.zeros(m, dtype=torch.long)
        self.late = torch.zeros(m)                  # how often this player's input arrives late
        self.since_sprint_hit = torch.zeros(m)
        self.stats = {k: torch.zeros(m) for k in (
            "hits", "crits", "sprint_hits", "swings", "w_taps", "s_taps", "jump_resets",
            "hits_taken_on_ground")}
        self.reset(torch.ones(arenas, dtype=torch.bool))

    def reset(self, arenas: torch.Tensor):
        k = int(arenas.sum())
        if k == 0:
            return
        both = torch.cat([arenas, arenas])
        distance = 3.0 + torch.rand(k) * 4.0
        heading = torch.rand(k) * 2 * math.pi
        offset = torch.stack([torch.cos(heading), torch.zeros(k), torch.sin(heading)], 1)
        offset = offset * (distance / 2.0)[:, None]
        self.pos[both] = torch.cat([-offset, offset])
        self.history[:, both] = self.pos[both]
        self.vel[both] = 0.0
        first = torch.rad2deg(torch.atan2(offset[:, 2], offset[:, 0])) - 90.0
        self.yaw[both] = torch.cat([first, first + 180.0]) + (torch.rand(2 * k) - 0.5) * 60.0
        self.pitch[both] = 0.0
        self.on_ground[both], self.sprinting[both], self.kb_ready[both] = True, False, False
        self.since_swing[both] = COOLDOWN_TICKS
        # Fights sometimes start uneven, so the policy sees every health situation.
        self.health[both] = torch.where(torch.rand(2 * k) < 0.7, MAX_HEALTH,
                                        2.0 + torch.rand(2 * k) * 18.0)
        self.immune[both], self.jump_delay[both] = 0.0, 0.0
        self.miss_time[both] = 0.0
        self.since_hurt[both], self.since_hit[both] = 100.0, 100.0
        self.last[both] = torch.tensor([1, 1, 0, 0, 0])
        self.last_turn[both] = 0.0
        self.lag[both] = torch.randint(0, 3, (2 * k,))
        self.late[both] = torch.rand(2 * k) * 0.25
        self.since_sprint_hit[both] = 100.0
        self.age[arenas] = 0
        for value in self.stats.values():
            value[both] = 0.0
        yaw_err, pitch_err, _ = angles(self._seen_rel()[both], self.yaw[both], self.pitch[both])
        self.prev_aim[both] = torch.stack([yaw_err, pitch_err], 1)

    def _seen(self) -> torch.Tensor:
        """Opponent position as each player's client currently shows it."""
        return self.history[self.lag, self.other]

    def _seen_rel(self) -> torch.Tensor:
        return self._seen() - self.pos

    def observation(self) -> torch.Tensor:
        older = self.history[(self.lag + 1).clamp(max=2), self.other]
        opp_vel = torch.where((self.lag < 2)[:, None], self._seen() - older, self.vel[self.other])
        return observe({
            "rel": self._seen_rel(), "yaw": self.yaw, "opp_yaw": self.yaw[self.other],
            "vel": self.vel, "opp_vel": opp_vel, "on_ground": self.on_ground,
            "sprinting": self.sprinting,
            "charge": ((self.since_swing + 0.5) / COOLDOWN_TICKS).clamp(0, 1),
            "health": self.health, "opp_health": self.health[self.other],
            "since_hurt": self.since_hurt, "since_hit": self.since_hit, "last": self.last,
            "opp_on_ground": self.on_ground[self.other],
            "opp_sprinting": self.sprinting[self.other],
            "since_opp_swing": self.since_swing[self.other] + self.lag,
        })

    @torch.no_grad()
    def _turn(self):
        rel = self._seen_rel()
        yaw_err, pitch_err, flat = angles(rel, self.yaw, self.pitch)
        x = features(yaw_err, pitch_err, flat, self.prev_aim[:, 0], self.prev_aim[:, 1],
                     self.last_turn)
        command = self.aim.action_net(self.aim.mlp_extractor.forward_actor(x)).clamp(-1, 1)
        self.prev_aim = torch.stack([yaw_err, pitch_err], 1)
        self.last_turn = command * MAX_TURN * (torch.rand(len(flat), 1) > 0.03)
        self.yaw = self.yaw + self.last_turn[:, 0]
        self.pitch = (self.pitch + self.last_turn[:, 1]).clamp(-90, 90)

    def _move(self, action: torch.Tensor):
        forward, strafe = action[:, 0] - 1, action[:, 1] - 1
        jump, sprint_key = action[:, 2] == 1, action[:, 3] == 1
        # Sprint starts with forward + sprint key and lasts while forward is held.
        stopping = self.sprinting & (forward <= 0)
        starting = ~self.sprinting & (forward > 0) & sprint_key
        self.sprinting = (self.sprinting | starting) & ~stopping
        self.kb_ready = (self.kb_ready | starting) & ~stopping

        yaw = torch.deg2rad(self.yaw)
        fx, fz = -torch.sin(yaw), torch.cos(yaw)
        f, s = forward.float() * 0.98, strafe.float() * 0.98
        norm = torch.sqrt(f * f + s * s).clamp(min=1.0)
        f, s = f / norm, s / norm
        accel = torch.where(self.on_ground, 0.1, 0.02) * torch.where(self.sprinting, 1.3, 1.0)
        self.vel[:, 0] += (f * fx + s * fz) * accel
        self.vel[:, 2] += (f * fz - s * fx) * accel
        self.jump_delay = (self.jump_delay - 1).clamp(min=0)
        jumping = jump & self.on_ground & (self.jump_delay == 0)
        self.vel[:, 1] = torch.where(jumping, 0.42, self.vel[:, 1])
        boost = (jumping & self.sprinting).float() * 0.2
        self.vel[:, 0] += fx * boost
        self.vel[:, 2] += fz * boost
        self.jump_delay = torch.where(jumping, 10.0, torch.where(jump, self.jump_delay, 0.0))

        slip = torch.where(self.on_ground, 0.546, 0.91)
        self.pos = self.pos + self.vel
        self.on_ground = self.pos[:, 1] <= 0.0
        self.pos[:, 1] = self.pos[:, 1].clamp(min=0.0)
        self.vel[:, 1] = torch.where(self.on_ground, 0.0, self.vel[:, 1])
        self.vel[:, 0] *= slip
        self.vel[:, 2] *= slip
        self.vel[:, 1] = (self.vel[:, 1] - 0.08) * 0.98

        # Players cannot stand inside each other.
        gap = self.pos - self.pos[self.other]
        flat = torch.sqrt(gap[:, 0] ** 2 + gap[:, 2] ** 2)
        push = ((0.6 - flat).clamp(min=0.0) * 0.1 / flat.clamp(min=0.05))[:, None]
        self.vel += gap * push * torch.tensor([1.0, 0.0, 1.0])

    def _knockback(self, rows, strength, away_x, away_z):
        """LivingEntity.knockback: halve the old velocity, then push."""
        strength = strength * (1.0 - KB_RESIST)
        self.vel[rows, 0] = self.vel[rows, 0] / 2 + away_x * strength
        self.vel[rows, 2] = self.vel[rows, 2] / 2 + away_z * strength
        self.vel[rows, 1] = torch.where(
            self.on_ground[rows],
            (self.vel[rows, 1] / 2 + strength).clamp(max=0.4), self.vel[rows, 1])

    def _attack(self, wants: torch.Tensor) -> torch.Tensor:
        """Resolves swings. Returns the damage each player dealt this tick."""
        dealt = torch.zeros(2 * self.n)
        charge = ((self.since_swing + 0.5) / COOLDOWN_TICKS).clamp(0, 1)
        wants = wants & (self.miss_time <= 0)
        aimed = ray_hits(self._seen_rel(), self.yaw, self.pitch)
        lands = wants & aimed & (self.immune[self.other] <= 0)
        self.miss_time = torch.where(wants & ~aimed, 10.0, self.miss_time)
        self.stats["swings"] += wants.float()
        # Any swing, hit or miss, restarts the cooldown.
        self.since_swing = torch.where(wants, 0.0, self.since_swing)
        if not lands.any():
            return dealt
        a = torch.nonzero(lands).flatten()
        t = self.other[a]
        full = charge[a] > 0.9
        sprint_hit = full & self.kb_ready[a]
        crit = (full & ~self.on_ground[a] & (self.vel[a, 1] < 0) & ~self.kb_ready[a])
        raw = WEAPON_DAMAGE * (0.2 + 0.8 * charge[a] ** 2) * torch.where(crit, 1.5, 1.0)
        damage = torch.minimum(reduced_damage(raw), self.health[t])
        dealt[a] = damage
        self.health[t] -= damage
        self.immune[t] = IMMUNE_TICKS
        self.since_hurt[t], self.since_hit[a] = 0.0, 0.0
        self.stats["hits"][a] += 1
        self.stats["crits"][a] += crit.float()
        self.stats["sprint_hits"][a] += sprint_hit.float()

        away = self.pos[t] - self.pos[a]
        away = away / torch.sqrt(away[:, 0] ** 2 + away[:, 2] ** 2).clamp(min=0.05)[:, None]
        self._knockback(t, 0.4, away[:, 0], away[:, 2])
        extra = 0.5 * (KNOCKBACK_LEVEL + sprint_hit.float())
        pushing = extra > 0
        if pushing.any():
            by, hit = a[pushing], t[pushing]
            yaw = torch.deg2rad(self.yaw[by])
            self._knockback(hit, extra[pushing], -torch.sin(yaw), torch.cos(yaw))
            self.vel[by, 0] *= 0.6
            self.vel[by, 2] *= 0.6
            # The client re-sprints at once but never tells the server, so sprint
            # knockback stays off until forward is released (w-tap / s-tap).
            self.kb_ready[by] = False
        self.since_sprint_hit[a[sprint_hit]] = 0.0
        return dealt

    def step(self, action: torch.Tensor):
        """
        action: (2N, 5) integers. Returns (damage dealt by each player, done, winner) where
        winner is +1 / -1 / 0 from player 0's side.
        """
        self.since_swing += 1
        self.immune -= 1
        self.miss_time -= 1
        self.since_hurt += 1
        self.since_hit += 1
        self.since_sprint_hit += 1
        # A reply that misses its tick leaves last tick's keys held.
        late = torch.rand(2 * self.n) < self.late
        keys = torch.where(late[:, None], self.last, action)
        keys[:, 4] = torch.where(late, 0, action[:, 4])
        self._turn()
        dealt = self._attack(keys[:, 4] == 1)

        # Technique counters (measurement only; none of this is rewarded).
        hurt = self.since_hurt == 0
        jumping = (keys[:, 2] == 1) & self.on_ground & (self.jump_delay <= 1)
        self.stats["jump_resets"] += (hurt & jumping).float()
        self.stats["hits_taken_on_ground"] += (hurt & self.on_ground).float()
        just_after = self.since_sprint_hit <= 4
        released = (keys[:, 0] < 2) & (self.last[:, 0] == 2)
        self.stats["w_taps"] += (just_after & released & (keys[:, 0] == 1)).float()
        self.stats["s_taps"] += (just_after & released & (keys[:, 0] == 0)).float()

        self._move(keys)
        self.history = torch.cat([self.pos[None].clone(), self.history[:-1]])
        self.last = keys.clone()
        self.age += 1

        n = self.n
        dead = self.health <= 0.0
        apart = (self.pos[:n] - self.pos[n:]).norm(dim=1) > 24.0
        done = dead[:n] | dead[n:] | (self.age >= self.max_ticks) | apart
        winner = dead[n:].float() - dead[:n].float()
        return dealt, done, winner
