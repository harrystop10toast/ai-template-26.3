#!/usr/bin/env python3
"""
Learn sword-duel movement and timing by self-play: the policy fights copies of itself,
starting from random button presses, and is rewarded only for damage and winning.

    ./venv/bin/python3 examples/train_duel.py --steps 100000000
    ./venv/bin/python3 examples/train_duel.py --evaluate

The hand-written opponents at the bottom are a yardstick for evaluation only. The learner
never trains against them or copies them.
"""
from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnv

from duel_sim import ACTION_DIMS, OBS_SIZE, DuelSim


@torch.no_grad()
def act(policy, obs: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
    logits = policy.action_net(policy.mlp_extractor.forward_actor(obs))
    parts = torch.split(logits, ACTION_DIMS, dim=1)
    if deterministic:
        return torch.stack([p.argmax(1) for p in parts], 1)
    return torch.stack([torch.multinomial(p.softmax(1), 1)[:, 0] for p in parts], 1)


class SelfPlay(VecEnv):
    """The learner is player 0 of every arena; player 1 runs a saved earlier self."""

    def __init__(self, arenas: int, aim_model):
        super().__init__(arenas, spaces.Box(-np.inf, np.inf, (OBS_SIZE,), np.float32),
                         spaces.MultiDiscrete(ACTION_DIMS))
        self.render_mode = None
        self.sim = DuelSim(arenas, aim_model)
        self.pool: list = []
        self.opponents: list = []      # (policy, arena indices)
        self.wins = self.losses = self.fights = 0
        self.record: list = []         # per saved self: [learner losses, fights]

    def add_snapshot(self, policy):
        self.pool.append(copy.deepcopy(policy).eval())
        self.record.append([1.0, 2.0])
        if len(self.pool) > 60:
            del self.pool[1], self.record[1]      # keep the very first as an anchor
        # Half the arenas fight the newest self. The rest favour whichever earlier selves
        # still beat the learner, so a weakness cannot be forgotten.
        weights = [(lost / played) ** 2 + 0.01 for lost, played in self.record]
        older = random.choices(range(len(self.pool)), weights, k=5)
        chosen = [len(self.pool) - 1] * 5 + older
        chunks = torch.arange(self.num_envs).chunk(len(chosen))
        self.opponents = [(self.pool[i], rows, self.record[i]) for i, rows in zip(chosen, chunks)]

    def reset(self):
        self.sim.reset(torch.ones(self.num_envs, dtype=torch.bool))
        self._obs = self.sim.observation()
        return self._obs[:self.num_envs].numpy().copy()

    def step_async(self, actions):
        self.actions = torch.from_numpy(actions.astype(np.int64))

    def step_wait(self):
        n, sim = self.num_envs, self.sim
        theirs = torch.empty(n, 5, dtype=torch.long)
        for policy, rows, _ in self.opponents:
            theirs[rows] = act(policy, self._obs[n:][rows])
        dealt, done, winner = sim.step(torch.cat([self.actions, theirs]))
        apart = (sim.pos[:n] - sim.pos[n:]).norm(dim=1)
        # Damage traded, plus the result. A small cost for running out of the fight keeps
        # "never engage" from being a safe draw.
        reward = (dealt[:n] - dealt[n:]) / 2.0 + 5.0 * winner * done.float()
        reward -= 0.002 + 0.004 * (apart > 8.0).float()
        for _, rows, record in self.opponents:
            record[0] += int(((winner[rows] < 0) & done[rows]).sum())
            record[1] += int(done[rows].sum())
        self.wins += int(((winner > 0) & done).sum())
        self.losses += int(((winner < 0) & done).sum())
        self.fights += int(done.sum())

        self._obs = sim.observation()
        infos = [{} for _ in range(n)]
        if done.any():
            timeout = done & (winner == 0)
            for i in torch.nonzero(timeout).flatten().tolist():
                infos[i] = {"terminal_observation": self._obs[i].numpy().copy(),
                            "TimeLimit.truncated": True}
            sim.reset(done)
            self._obs = sim.observation()
        return (self._obs[:n].numpy().copy(), reward.numpy(), done.numpy(), infos)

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


class League(BaseCallback):
    def __init__(self, env: SelfPlay, path: Path, snapshot_every: int, report_every: int,
                 aim_model):
        super().__init__()
        self.env, self.path, self.aim_model = env, path, aim_model
        self.snapshot_every, self.report_every = snapshot_every, report_every
        self.next_snapshot, self.next_report = snapshot_every, report_every

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_snapshot:
            self.next_snapshot += self.snapshot_every
            self.env.add_snapshot(self.model.policy)
        if self.num_timesteps >= self.next_report:
            self.next_report += self.report_every
            self.model.save(str(self.path))
            results = evaluate(self.model.policy, self.aim_model, arenas=200)
            line = "  ".join(f"{k}: {v['win']:.0%}" for k, v in results.items())
            sample = results["wtapper"]
            print(f"{self.num_timesteps / 1e6:.0f}M steps | win rate vs {line} | "
                  f"per fight: {sample['hits']:.0f} hits, {sample['crits']:.1f} crits, "
                  f"{sample['sprint_hits']:.1f} sprint hits, {sample['w_taps']:.1f} w-taps, "
                  f"{sample['s_taps']:.1f} s-taps, {sample['jump_resets']:.1f} jump resets",
                  flush=True)
        return True


# ── Evaluation yardsticks ─────────────────────────────────────────────────────
def scripted(kind: str, obs: torch.Tensor, tick: torch.Tensor) -> torch.Tensor:
    n = len(obs)
    reach = obs[:, 4] < 0.3           # roughly within 3.1 blocks
    charged = obs[:, 14] > 0.5
    action = torch.tensor([2, 1, 0, 1, 0]).repeat(n, 1)     # run at them
    action[:, 4] = (reach & charged).long()
    if kind in ("strafer", "wtapper"):
        action[:, 1] = torch.where((tick // 14) % 2 == 0, 0, 2)
    if kind == "wtapper":
        # Let go of forward just after landing a hit so the next one knocks back again.
        action[obs[:, 18] < 3 / 20, 0] = 1
    return action


@torch.no_grad()
def evaluate(policy, aim_model, arenas: int = 500, kinds=("rusher", "strafer", "wtapper")):
    results = {}
    n = arenas
    for kind in kinds:
        sim = DuelSim(n, aim_model)
        finished = torch.zeros(n, dtype=torch.bool)
        outcome = torch.zeros(n)
        stats = {k: torch.zeros(n) for k in sim.stats}
        sim.health[:] = 20.0
        for _ in range(sim.max_ticks):
            obs = sim.observation()
            mine = act(policy, obs[:n])
            theirs = scripted(kind, obs[n:], sim.age)
            _, done, winner = sim.step(torch.cat([mine, theirs]))
            new = done & ~finished
            outcome[new] = winner[new]
            for key in stats:
                stats[key][new] = sim.stats[key][:n][new]
            finished |= done
            if finished.all():
                break
        results[kind] = {"win": float((outcome > 0).float().mean()),
                         "loss": float((outcome < 0).float().mean()),
                         **{k: float(v.mean()) for k, v in stats.items()}}
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=Path("pvprl_duel_diamond_ppo.zip"))
    ap.add_argument("--aim-net", type=Path, default=Path("pvprl_turn_ppo.zip"))
    ap.add_argument("--steps", type=int, default=250_000_000)
    ap.add_argument("--arenas", type=int, default=1024)
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--learning-rate", type=float, default=7e-4)
    ap.add_argument("--entropy", type=float, default=0.01)
    args = ap.parse_args()
    torch.set_num_threads(4)
    aim = PPO.load(str(args.aim_net), device="cpu")

    if args.evaluate:
        model = PPO.load(str(args.model), device="cpu")
        for kind, r in evaluate(model.policy, aim, arenas=1000).items():
            print(kind, {k: round(v, 3) for k, v in r.items()})
        return

    env = SelfPlay(args.arenas, aim)
    if args.model.exists() and not args.fresh:
        print(f"resuming from {args.model}")
        model = PPO.load(str(args.model), env=env, device="cpu", custom_objects={
            "learning_rate": args.learning_rate, "ent_coef": args.entropy})
    else:
        model = PPO(
            "MlpPolicy", env, n_steps=64, batch_size=8192, n_epochs=4, gamma=0.995,
            gae_lambda=0.95, ent_coef=args.entropy, learning_rate=args.learning_rate, device="cpu", verbose=0,
            policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])))
    env.add_snapshot(model.policy)
    league = League(env, args.model, snapshot_every=2_000_000, report_every=5_000_000,
                    aim_model=aim)
    try:
        model.learn(args.steps, callback=league, reset_num_timesteps=False)
    except KeyboardInterrupt:
        print("interrupted — saving before exit")
    model.save(str(args.model))
    print(f"saved {args.model}")


if __name__ == "__main__":
    main()
