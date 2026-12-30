#!/usr/bin/env python3
"""
Keep training the aim policy inside Minecraft, on real hitboxes, latency and knockback.

The combat policy plays (frozen) while the aim policy learns by trial and error, rewarded
only for where its own view ray ends up. Needs the game running with /pvprl start.

    ./venv/bin/python3 examples/aim_net.py       # stage 1, once: simulation
    ./venv/bin/python3 examples/train_aim.py     # stage 2: in the game
"""
import argparse
import math
import pickle
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from aim_net import OBS_SIZE, Aimer, angles, score
from pvprl_gym_env import PvpRlEnv, StrafingCurriculum


class GameAimEnv(gym.Env):
    """Action: view turn in [-1, 1]². The combat policy supplies everything else."""

    def __init__(self, combat_model: Path, url: str, max_steps: int = 600):
        self.combat = StrafingCurriculum(PvpRlEnv(url=url, max_steps=max_steps))
        self.policy = PPO.load(str(combat_model), device="cpu")
        with combat_model.with_suffix(".vecnormalize.pkl").open("rb") as stats_file:
            self.stats = pickle.load(stats_file)
        self.aimer = Aimer()
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_SIZE,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self._combat_obs = None
        self._raw = None
        self._on_target = self._ticks = 0

    def _observe(self) -> np.ndarray:
        out = self.aimer.observe(self._raw)
        return np.zeros(OBS_SIZE, np.float32) if out is None else out

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.aimer.reset()
        self._combat_obs, info = self.combat.reset()
        self._raw = info["raw"]
        self._on_target = self._ticks = 0
        return self._observe(), {}

    def step(self, action):
        raw = self._raw
        env = self.combat.env
        # The env attaches whatever env.aimer returns to the next action message.
        turn = self.aimer.apply(action)
        env.aimer = _Fixed(turn if raw["enemy"]["present"] else None)
        move, _ = self.policy.predict(
            self.stats.normalize_obs(self._combat_obs), deterministic=False)
        self._combat_obs, _, terminated, truncated, info = self.combat.step(int(move))
        self._raw = info["raw"]
        obs = self._observe()
        reward = 0.0
        enemy, me = self._raw["enemy"], self._raw["self"]
        if enemy["present"] and enemy["health"] > 0:
            rel = torch.tensor([[enemy["relPos"][k] for k in "xyz"]], dtype=torch.float32)
            pitch = torch.tensor([me["pitch"]], dtype=torch.float32)
            yaw_err, pitch_err, flat = angles(
                rel, torch.tensor([me["yaw"]], dtype=torch.float32), pitch)
            reward = float(score(rel, pitch, yaw_err, pitch_err, flat)[0])
            self._ticks += 1
            self._on_target += reward >= 1.0
        if terminated or truncated:
            info["on_target"] = self._on_target / max(1, self._ticks)
        else:
            info["on_target"] = math.nan
        return obs, reward, terminated, truncated, info

    def close(self):
        self.combat.close()


class _Fixed:
    """Hands the env a turn that was already decided by the learner."""

    def __init__(self, turn):
        self._turn = turn

    def turn(self, _obs):
        return self._turn

    def reset(self):
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--init-from", type=Path, default=Path("pvprl_turn_ppo.zip"))
    ap.add_argument("--model", type=Path, default=Path("pvprl_turn_game_ppo.zip"),
                    help="saved here; resumed from here if it already exists")
    ap.add_argument("--combat-model", type=Path, default=Path("pvprl_sword_only_strafe_ppo.zip"))
    ap.add_argument("--steps", type=int, default=30_000)
    ap.add_argument("--url", default="ws://127.0.0.1:8765")
    args = ap.parse_args()

    env = Monitor(GameAimEnv(args.combat_model, args.url), info_keywords=("on_target",))
    source = args.model if args.model.exists() else args.init_from
    print(f"training from {source}")
    model = PPO.load(str(source), env=env, device="cpu", custom_objects={
        "n_steps": 1024, "batch_size": 256, "n_epochs": 4, "learning_rate": 1e-4},
        tensorboard_log="pvprl_tb")
    with torch.no_grad():
        # About a degree of exploration: enough to keep learning without ruining fights.
        model.policy.log_std.fill_(math.log(1.0 / 30.0))
    autosave = CheckpointCallback(save_freq=5000, save_path="./checkpoints",
                                  name_prefix=args.model.stem)
    try:
        model.learn(args.steps, callback=autosave, tb_log_name="aim_in_game", log_interval=4,
                    reset_num_timesteps=False)
    except KeyboardInterrupt:
        print("interrupted — saving before exit")
    finally:
        model.save(str(args.model))
        print(f"saved {args.model}")
        env.close()


if __name__ == "__main__":
    main()
