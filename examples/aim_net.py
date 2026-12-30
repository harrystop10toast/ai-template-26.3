#!/usr/bin/env python3
"""
A small aim policy that turns the view while the combat policy moves and attacks.

The discrete combat policy gets one action per tick, so every look action costs it a
movement or attack tick, and its 0.5 / 12 / 24 degree steps cannot track a moving target.
This second PPO policy outputs a continuous yaw/pitch turn every tick instead.

Nothing tells it how to aim. It starts from random weights and is rewarded when its view
ray is on the target's hitbox. Stage 1 practises in a lightweight simulation of target
motion (a few minutes); stage 2 continues inside Minecraft with train_aim.py.

    ./venv/bin/python3 examples/aim_net.py
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnv

MAX_TURN = 30.0          # degrees per tick, on either axis
EYE_HEIGHT = 1.62
TARGET_HEIGHT = 1.95
REFERENCE_HEIGHT = 1.25  # the point the angle observations are measured from
HALF_WIDTH = 0.3
OBS_SIZE = 9


def wrap(deg: torch.Tensor) -> torch.Tensor:
    return (deg + 180.0) % 360.0 - 180.0


def angles(rel: torch.Tensor, yaw: torch.Tensor, pitch: torch.Tensor):
    """rel = target feet - own feet, (N, 3). Returns yaw error, pitch error, flat distance."""
    x, y, z = rel[:, 0], rel[:, 1], rel[:, 2]
    flat = torch.sqrt(x * x + z * z).clamp(min=0.3)
    yaw_err = wrap(torch.rad2deg(torch.atan2(z, x)) - 90.0 - yaw)
    pitch_err = -torch.rad2deg(torch.atan2(y + REFERENCE_HEIGHT - EYE_HEIGHT, flat)) - pitch
    return yaw_err, pitch_err, flat


def features(yaw_err, pitch_err, flat, prev_yaw_err, prev_pitch_err, last_turn):
    """Shared by training and play so the two can never disagree."""
    # How far the target itself moved across the view last tick, with our own turn removed.
    yaw_drift = wrap(yaw_err - prev_yaw_err + last_turn[:, 0])
    pitch_drift = pitch_err - prev_pitch_err + last_turn[:, 1]
    return torch.stack([
        yaw_err / 30.0, torch.tanh(yaw_err / 5.0),
        pitch_err / 30.0, torch.tanh(pitch_err / 5.0),
        yaw_drift.clamp(-40, 40) / 10.0, pitch_drift.clamp(-40, 40) / 10.0,
        last_turn[:, 0] / MAX_TURN, last_turn[:, 1] / MAX_TURN,
        1.0 / flat.clamp(min=1.0),
    ], dim=1)


def score(rel, pitch, yaw_err, pitch_err, flat) -> torch.Tensor:
    """Reward per tick: mostly "is the view ray on the hitbox", plus a faint pull towards it
    so that random exploration has something to follow before its first on-target tick."""
    half = torch.rad2deg(torch.atan(HALF_WIDTH / flat))
    ray_height = EYE_HEIGHT - flat * torch.tan(torch.deg2rad(pitch.clamp(-89, 89)))
    on_box = ((yaw_err.abs() <= half) & (ray_height >= rel[:, 1])
              & (ray_height <= rel[:, 1] + TARGET_HEIGHT))
    closeness = torch.exp(-yaw_err.abs() / 20.0) + torch.exp(-pitch_err.abs() / 20.0)
    return on_box.float() + 0.25 * closeness


class Aimer:
    """Runs a trained aim policy on the mod's observations."""

    def __init__(self, path: str | None = None, max_distance: float = 24.0):
        self.model = PPO.load(path, device="cpu") if path else None
        self.max_distance = max_distance
        self.reset()

    def reset(self):
        self._previous = None
        self._target = None
        self._last_turn = torch.zeros(1, 2)

    def observe(self, obs: dict) -> np.ndarray | None:
        """Aim observation for this tick, or None when there is nothing to aim at."""
        enemy, me = obs["enemy"], obs["self"]
        if (not enemy["present"] or enemy["health"] <= 0
                or enemy["distance"] > self.max_distance or not enemy["lineOfSight"]):
            self.reset()
            return None
        if self._target != enemy["id"]:
            self.reset()
            self._target = enemy["id"]
        rel = enemy["relPos"]
        yaw_err, pitch_err, flat = angles(
            torch.tensor([[rel["x"], rel["y"], rel["z"]]], dtype=torch.float32),
            torch.tensor([me["yaw"]], dtype=torch.float32),
            torch.tensor([me["pitch"]], dtype=torch.float32))
        prev_yaw, prev_pitch = self._previous or (yaw_err, pitch_err)
        out = features(yaw_err, pitch_err, flat, prev_yaw, prev_pitch, self._last_turn)
        self._previous = (yaw_err, pitch_err)
        return out[0].numpy()

    def apply(self, action: np.ndarray) -> tuple[float, float]:
        """Turns a policy output in [-1, 1] into degrees and remembers it."""
        self._last_turn = torch.from_numpy(
            np.clip(action, -1.0, 1.0).astype(np.float32) * MAX_TURN).reshape(1, 2)
        return float(self._last_turn[0, 0]), float(self._last_turn[0, 1])

    def turn(self, obs: dict) -> tuple[float, float] | None:
        features_now = self.observe(obs)
        if features_now is None:
            return None
        action, _ = self.model.predict(features_now, deterministic=True)
        return self.apply(action)


def _random_velocity(n: int) -> torch.Tensor:
    """Horizontal blocks/tick: standing, walking or sprinting in any direction."""
    heading = torch.rand(n) * 2 * math.pi
    speed = torch.rand(n) * 0.30 * (torch.rand(n) > 0.15)
    return torch.stack([torch.cos(heading) * speed, torch.zeros(n), torch.sin(heading) * speed], 1)


class AimSim(VecEnv):
    """Many duels at once: targets strafe, chase, jump and get knocked back."""

    EPISODE_TICKS = 60

    def __init__(self, n: int = 256):
        super().__init__(n, spaces.Box(-np.inf, np.inf, (OBS_SIZE,), np.float32),
                         spaces.Box(-1.0, 1.0, (2,), np.float32))
        self.render_mode = None
        self.rel = torch.zeros(n, 3)
        self.yaw, self.pitch = torch.zeros(n), torch.zeros(n)
        self.target_v, self.own_v = torch.zeros(n, 3), torch.zeros(n, 3)
        self.vertical = torch.zeros(n)
        self.last_turn = torch.zeros(n, 2)
        self.prev = torch.zeros(n, 2)
        self.age = torch.zeros(n, dtype=torch.long)

    def _spawn(self, mask: torch.Tensor):
        n = int(mask.sum())
        if n == 0:
            return
        distance = 1.0 + torch.rand(n) ** 2 * 11.0
        heading = torch.rand(n) * 2 * math.pi
        rel = torch.stack([torch.cos(heading) * distance, torch.zeros(n),
                           torch.sin(heading) * distance], 1)
        yaw_err, pitch_err, _ = angles(rel, torch.zeros(n), torch.zeros(n))
        # Half start roughly on target (tracking), half need a flick.
        spread = torch.where(torch.rand(n) < 0.5, 8.0, 180.0)
        self.rel[mask] = rel
        self.yaw[mask] = yaw_err + (torch.rand(n) * 2 - 1) * spread
        self.pitch[mask] = (pitch_err + (torch.rand(n) * 2 - 1)
                            * spread.clamp(max=50.0)).clamp(-90, 90)
        self.target_v[mask], self.own_v[mask] = _random_velocity(n), _random_velocity(n)
        self.vertical[mask] = 0.0
        self.last_turn[mask] = 0.0
        self.age[mask] = 0
        yaw_err, pitch_err, _ = angles(rel, self.yaw[mask], self.pitch[mask])
        self.prev[mask] = torch.stack([yaw_err, pitch_err], 1)

    def _observe(self) -> np.ndarray:
        yaw_err, pitch_err, flat = angles(self.rel, self.yaw, self.pitch)
        out = features(yaw_err, pitch_err, flat, self.prev[:, 0], self.prev[:, 1], self.last_turn)
        self.prev = torch.stack([yaw_err, pitch_err], 1)
        return out.numpy()

    def reset(self):
        self._spawn(torch.ones(self.num_envs, dtype=torch.bool))
        return self._observe()

    def step_async(self, actions):
        self.actions = torch.from_numpy(np.clip(actions, -1.0, 1.0).astype(np.float32))

    def step_wait(self):
        n = self.num_envs
        # Sometimes a packet is late and no turn happens that tick.
        turn = self.actions * MAX_TURN * (torch.rand(n, 1) > 0.04)
        self.yaw = self.yaw + turn[:, 0]
        self.pitch = (self.pitch + turn[:, 1]).clamp(-90, 90)
        self.last_turn = turn

        change = (torch.rand(n) < 0.08)[:, None]
        self.target_v = torch.where(change, _random_velocity(n), self.target_v)
        change = (torch.rand(n) < 0.08)[:, None]
        self.own_v = torch.where(change, _random_velocity(n), self.own_v)
        grounded = self.rel[:, 1] <= 0.0
        knocked = torch.rand(n) < 0.02
        jumped = grounded & (torch.rand(n) < 0.04)
        self.vertical = torch.where(knocked, 0.36, torch.where(
            jumped, 0.42, (self.vertical - 0.08) * 0.98))
        flat = torch.sqrt(self.rel[:, 0] ** 2 + self.rel[:, 2] ** 2).clamp(min=0.3)
        outward = self.rel * torch.tensor([1.0, 0.0, 1.0]) / flat[:, None]
        self.target_v = torch.where(knocked[:, None], outward * 0.4, self.target_v)
        # Keep fights in range: whoever drifts too far or overlaps turns around.
        bounce = ((flat > 14.0) | (flat < 0.8))[:, None]
        direction = torch.where((flat > 14.0)[:, None], -outward, outward)
        self.target_v = torch.where(bounce, direction * 0.25, self.target_v)
        self.own_v = torch.where(bounce, 0.0, self.own_v)
        self.rel = self.rel + self.target_v - self.own_v
        self.rel[:, 1] = (self.rel[:, 1] + self.vertical).clamp(min=0.0)

        yaw_err, pitch_err, flat = angles(self.rel, self.yaw, self.pitch)
        reward = score(self.rel, self.pitch, yaw_err, pitch_err, flat).numpy()
        obs = self._observe()
        self.age += 1
        done = self.age >= self.EPISODE_TICKS
        infos = [{} for _ in range(n)]
        if done.any():
            for i in torch.nonzero(done).flatten().tolist():
                infos[i] = {"terminal_observation": obs[i].copy(), "TimeLimit.truncated": True}
            self._spawn(done)
            yaw_err, pitch_err, flat = angles(self.rel[done], self.yaw[done], self.pitch[done])
            obs[done.numpy()] = features(yaw_err, pitch_err, flat, yaw_err, pitch_err,
                                         self.last_turn[done]).numpy()
        return obs, reward, done.numpy(), infos

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name, None)] * len(self._get_indices(indices))

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError(method_name)

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._get_indices(indices))


def on_target_fraction(model: PPO, ticks: int = 600) -> float:
    env = AimSim(512)
    obs, total = env.reset(), 0.0
    for _ in range(ticks):
        action, _ = model.predict(obs, deterministic=True)
        env.step_async(action)
        obs, reward, _, _ = env.step_wait()
        # The closeness bonus is at most 0.5, so a reward of 1 or more means on the hitbox.
        total += float((reward >= 1.0).mean())
    return total / ticks


class Progress(BaseCallback):
    def __init__(self, every: int):
        super().__init__()
        self.every, self.next = every, every

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next:
            self.next += self.every
            std = float(self.model.policy.log_std.exp().mean()) * MAX_TURN
            print(f"{self.num_timesteps} steps: on target "
                  f"{on_target_fraction(self.model, 120):.3f}, exploration {std:.1f} deg",
                  flush=True)
        return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="pvprl_turn_ppo.zip")
    ap.add_argument("--steps", type=int, default=8_000_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(4)
    model = PPO(
        "MlpPolicy", AimSim(256), n_steps=32, batch_size=1024, n_epochs=8,
        gamma=0.8, gae_lambda=0.9, ent_coef=0.0,
        learning_rate=lambda remaining: 1e-4 + 1.4e-3 * remaining,
        policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]), log_std_init=-1.2),
        device="cpu", seed=args.seed, verbose=0)
    print(f"untrained: on target {on_target_fraction(model):.3f}", flush=True)
    model.learn(args.steps, callback=Progress(args.steps // 8))
    print(f"trained: on target {on_target_fraction(model):.3f}")
    model.save(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
