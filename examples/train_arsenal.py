#!/usr/bin/env python3
"""
Train the spear / mace policy by self-play in arsenal_sim.

    ./venv/bin/python3 examples/train_arsenal.py                 # continues if a model exists
    ./venv/bin/python3 examples/train_arsenal.py --evaluate
"""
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

from arsenal_sim import (ACTION_DIMS, APPLE, AXE, DENSITY, BREACH, IDLE, PITCH_BINS, POTION, SPEAR,
                         SWORD, USE_APPLE, USE_SHIELD, WIND, YAW_BINS, ArsenalSim, SHIELD, aim_error,
                         observe)

# Practice drills: arenas where the other side is a simple prop, set up so that some part of
# the kit pays off. They only shape the situations met; the learner still presses every key.
PLAY, SHIELDED, RUNNER, DROP, LAUNCH, WINDUP, APPROACH, BREW, TANK = range(9)
DYNAMIC = 12            # a full fight against opponents.dynamic (set up by train_drills)
FULL_KINDS = {PLAY, TANK, DYNAMIC}
DRILL_SHARES = {SHIELDED: 0.06, RUNNER: 0.04, DROP: 0.05, LAUNCH: 0.05, WINDUP: 0.05,
                APPROACH: 0.04, BREW: 0.05, TANK: 0.13}

# Hits that human players rate as strong combos. Each pays a small bonus on top of its
# damage, only when it lands, scaled by --bonus (set to 0 for the last training stage).
COMBOS = {"stun_slams": 1.0, "smashes": 0.6, "charge_hits": 0.4, "lunge_swaps": 0.4,
          "reach_swaps": 0.3, "big_smashes": 0.6, "buffs": 0.6}


def look_at(sim: ArsenalSim, rows, keys, turn_away: bool = False, most: float = 30.0):
    """Sets the turn bins of a prop so that it faces the other fighter (or away)."""
    rel = sim.pos[sim.other][rows] - sim.pos[rows]
    yaw_err, pitch_err = aim_error(rel, sim.yaw[rows], sim.pitch[rows])
    if turn_away:
        yaw_err = yaw_err % 360.0 - 180.0
    keys[:, 8] = (torch.tensor(YAW_BINS)[None] - yaw_err[:, None].clamp(-most, most)).abs().argmin(1)
    keys[:, 9] = (torch.tensor(PITCH_BINS)[None] - pitch_err[:, None].clamp(-most, most)).abs().argmin(1)


def tank(sim: ArsenalSim, rows) -> torch.Tensor:
    """
    A programmed sparring partner that is hard to kill: keeps its effects up, turtles behind
    the shield, eats when hurt, breaks shields with the axe and hits back on a full charge.
    Only ever the opponent; the learner is given none of this.
    """
    keys = torch.tensor(IDLE).repeat(len(rows), 1)
    look_at(sim, rows, keys, most=90.0)
    other = sim.other[rows]
    rel = sim.pos[other] - sim.pos[rows]
    flat = torch.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2)
    health, use = sim.health[rows], sim.use_kind[rows]
    enemy_guards = (sim.use_kind[other] == USE_SHIELD) & (flat < 3.5)
    weapon = torch.where(enemy_guards, AXE, SWORD)
    ready = sim.ticker[rows] >= torch.where(enemy_guards, 20.0, 13.0)
    turn = sim.age[rows % sim.n] % 34 >= 14                  # 14 ticks of guard, 20 to strike
    # Never drops the shield while the other is coming down from above.
    diving = ~sim.on_ground[other] & (rel[:, 1] > 1.0)
    armed = turn & (flat < 5.0) & ~diving
    swing = armed & ready & (flat < 3.0) & (rel[:, 1].abs() < 2.0)
    keys[:, 4] = torch.where(armed, weapon, SHIELD) + 1
    keys[:, 6] = swing.long()
    keys[:, 7] = (~armed).long()                                   # otherwise shield up
    # Closes in, circles up close, backs off while badly hurt.
    keys[:, 0] = torch.where(flat > 2.6, 2, 1)
    keys[:, 0] = torch.where((health < 8.0) & (flat < 6.0), 0, keys[:, 0])
    keys[:, 3] = ((flat > 4.0) & (health >= 8.0)).long()
    keys[:, 1] = torch.where(flat < 5.0, torch.where((sim.age[rows % sim.n] // 30) % 2 == 0, 0, 2), 1)
    keys[:, 2] = (swing & (torch.rand(len(rows)) < 0.5)).long()    # jumps into some hits (crits)

    # Eating takes the shield down, so only with room to do it.
    eat = (sim.apples[rows] > 0) & ~diving & (((health < 14.0) & (flat > 8.0))
                                               | ((health < 6.0) & (flat > 4.0))
                                               | ((use == USE_APPLE) & (flat > 4.0)))
    # With the shield knocked out: get out of the way of the follow-up.
    broken = sim.shield_cd[rows] > 0
    keys[:, 0] = torch.where(broken, 0, keys[:, 0])
    keys[:, 1] = torch.where(broken, torch.where(rows % 2 == 0, 0, 2), keys[:, 1])
    keys[:, 4] = torch.where(eat, APPLE + 1, keys[:, 4])
    keys[:, 6] = torch.where(eat, 0, keys[:, 6])
    keys[:, 7] = torch.where(eat, 1, keys[:, 7])

    brew(sim, rows, keys, (flat > 10.0) & ~diving & ~eat)
    return keys


def brew(sim: ArsenalSim, rows, keys, room):
    """A prop keeping its effects up: borrow a bottle, throw it at its feet, put the slot back."""
    strength = (sim.buff[rows] < 40.0) & (sim.potions[rows] > 0)
    speed = (sim.speed_buff[rows] < 40.0) & (sim.speed_potions[rows] > 0)
    want = (strength | speed) & ~sim.brew_on[rows] & room
    borrowed, full = sim.fetched[rows] >= 0, sim.full[rows]
    fetch = want & ~borrowed
    stow = borrowed & (~full | ~want)
    keys[:, 5] = torch.where(fetch, torch.where(strength, 1, 2), stow.long())
    holding = (sim.slot[rows] == POTION) & full
    keys[:, 9] = torch.where(want, len(PITCH_BINS) - 1, keys[:, 9])          # look down
    keys[:, 6] = torch.where(want, 0, keys[:, 6])
    keys[:, 7] = torch.where(want, (holding & (sim.pitch[rows] > 60.0)).long(), keys[:, 7])


def prop(kind: int, sim: ArsenalSim, rows) -> torch.Tensor:
    if kind == TANK:
        return tank(sim, rows)
    keys = torch.tensor(IDLE).repeat(len(rows), 1)
    look_at(sim, rows, keys, turn_away=kind == RUNNER)
    keys[:, 4] = SWORD + 1
    if kind == SHIELDED:
        keys[:, 4], keys[:, 7] = SHIELD + 1, 1
    elif kind == RUNNER:
        keys[:, 0], keys[:, 3] = 2, 1
    elif kind in (APPROACH, BREW):  # walks straight in, swinging once it is close
        rel = sim.pos[sim.other][rows] - sim.pos[rows]
        flat = torch.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2)
        keys[:, 0], keys[:, 3] = 2, int(kind == APPROACH)
        keys[:, 6] = ((sim.ticker[rows] >= 13) & (flat < 3.0)).long()
    return keys


def set_up_drills(sim: ArsenalSim, kinds: torch.Tensor, arenas: torch.Tensor):
    """Moves freshly reset drill arenas into their starting situation."""
    n = sim.n
    for kind in DRILL_SHARES:
        a = torch.nonzero(arenas & (kinds == kind)).flatten()
        k = len(a)
        if k == 0:
            continue
        b = a + n
        heading = torch.rand(k) * 2 * torch.pi
        way = torch.stack([torch.cos(heading), torch.zeros(k), torch.sin(heading)], 1)
        near, spread = {SHIELDED: (2.0, 4.0), RUNNER: (10.0, 20.0), DROP: (0.0, 3.0),
                        LAUNCH: (0.5, 3.0), WINDUP: (1.0, 2.5), APPROACH: (9.0, 9.0),
                        BREW: (15.0, 10.0), TANK: (3.0, 12.0)}[kind]
        distance = near + torch.rand(k) * spread
        sim.pos[a], sim.pos[b] = torch.zeros(k, 3), way * distance[:, None]
        sim.on_ground[a], sim.on_ground[b] = True, True
        facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
        sim.yaw[a] = facing + (torch.rand(k) - 0.5) * 60.0
        sim.yaw[b] = facing + (0.0 if kind == RUNNER else 180.0)
        sim.health[a], sim.health[b] = 20.0, 20.0
        if kind == DROP:
            sim.pos[a, 1] = 5.0 + torch.rand(k) * 20.0
            sim.on_ground[a] = False
            sim.pitch[a] = torch.rand(k) * 80.0
            held = torch.randint(0, 5, (k,))
            held = torch.where(torch.rand(k) < 0.6, torch.randint(DENSITY, BREACH + 1, (k,)), held)
            sim.hold(a, held)
        if kind == LAUNCH:          # just thrown upward, as after a wind charge
            sim.pos[a, 1] = 0.5 + torch.rand(k) * 2.0
            sim.vel[a, 1] = 0.4 + torch.rand(k) * 1.0
            sim.on_ground[a] = False
            sim.impulse_y[a] = 0.0
            held = torch.randint(DENSITY, BREACH + 1, (k,))
            held = torch.where(torch.rand(k) < 0.3, torch.randint(0, 6, (k,)), held)
            sim.hold(a, held)
        elif kind == WINDUP:        # wind charge in hand, looking down at varied angles
            sim.hold(a, WIND)
            sim.pitch[a] = 40.0 + torch.rand(k) * 50.0
        elif kind == APPROACH:
            held = torch.where(torch.rand(k) < 0.7, SPEAR, SWORD)
            sim.hold(a, held)
        elif kind == BREW:          # time and room to drink up before the other arrives
            sim.hold(a, torch.randint(0, 6, (k,)))
            drawn = a[torch.rand(k) < 0.5]               # half already have a potion in hand
            sim.fetched[drawn] = sim.sel[drawn]
            sim.slot[drawn], sim.attr_slot[drawn] = POTION, POTION
            sim.borrowed[drawn] = torch.randint(1, 3, (len(drawn),))
            sim.full[drawn] = True
            sim.speed_buff[a], sim.speed_buff[b] = 0.0, 0.0
            sim.pitch[a] = torch.rand(k) * 90.0
            sim.buff[a], sim.buff[b] = 0.0, 0.0
        elif kind == TANK:          # already drunk up and fed, shield raised
            sim.buff[b], sim.absorption[b], sim.regen[b] = 1800.0, 8.0, 1200.0
            sim.speed_buff[b] = 1800.0
            sim.hold(b, SHIELD)
            sim.use_kind[b], sim.use_ticks[b] = USE_SHIELD, 5.0
        sim.history[:, a], sim.history[:, b] = sim.pos[a], sim.pos[b]


@torch.no_grad()
def act(policy, obs: torch.Tensor, deterministic: bool = False, temperature: float = 1.0) -> torch.Tensor:
    in_dim = policy.observation_space.shape[0]
    if obs.shape[1] > in_dim:
        # Older policies ignore features appended after the dim they trained on.
        obs = obs[:, :in_dim]
    elif obs.shape[1] < in_dim:
        raise RuntimeError(
            f"observation has {obs.shape[1]} features, policy expects {in_dim}")
    latent = policy.mlp_extractor.forward_actor(obs)
    logits = policy.action_net(latent)
    columns = []
    for part in torch.split(logits, ACTION_DIMS, dim=1):
        if deterministic or temperature <= 0.0:
            columns.append(part.argmax(1))
        else:
            scaled = part / temperature if temperature != 1.0 else part
            gumbel = -torch.log(-torch.log(torch.rand_like(scaled).clamp(1e-9, 1 - 1e-7)))
            columns.append((scaled + gumbel).argmax(1))
    return torch.stack(columns, dim=1)


def scripted(kind: str, obs: torch.Tensor, sim: ArsenalSim, rows: slice) -> torch.Tensor:
    """Fixed opponents for measuring the policy (training also spars with the tank)."""
    if kind == "tank":
        return tank(sim, torch.arange(sim.m)[rows])
    if kind == "dynamic":
        from opponents import dynamic
        return dynamic(sim, torch.arange(sim.m)[rows])
    n = len(sim.age)
    keys = torch.tensor(IDLE).repeat(n, 1)
    pos, other = sim.pos, sim.pos[sim.other]
    rel = other[rows] - pos[rows]
    yaw_err, pitch_err = aim_error(rel, sim.yaw[rows], sim.pitch[rows])
    from arsenal_sim import PITCH_BINS, YAW_BINS
    keys[:, 8] = (torch.tensor(YAW_BINS)[None] - yaw_err[:, None].clamp(-30, 30)).abs().argmin(1)
    keys[:, 9] = (torch.tensor(PITCH_BINS)[None] - pitch_err[:, None].clamp(-30, 30)).abs().argmin(1)
    flat = torch.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2)
    keys[:, 0], keys[:, 3] = 2, 1
    ready = sim.ticker[rows] >= 13
    if kind == "sword":
        keys[:, 4] = SWORD + 1
        keys[:, 6] = (ready & (flat < 3.2)).long()
    else:                                  # keeps the spear's reach and jabs
        keys[:, 4] = SPEAR + 1
        keys[:, 0] = torch.where(flat > 3.8, 2, torch.where(flat < 2.8, 0, 1))
        keys[:, 6] = ((sim.ticker[rows] >= 23) & (flat > 2.2) & (flat < 4.4)).long()
    return keys


class SelfPlay(VecEnv):
    """The learner plays side 0 of every arena; side 1 is played by saved copies of itself."""

    def __init__(self, arenas: int, bonus: float = 0.0, league: tuple = ()):
        self.bonus, self.league = bonus, league
        self.sim = ArsenalSim(arenas)
        size = self.sim.observation().shape[1]
        super().__init__(arenas, spaces.Box(-20.0, 20.0, (size,), np.float32),
                         spaces.MultiDiscrete(ACTION_DIMS))
        self.kinds = torch.full((arenas,), PLAY)
        start = arenas
        for kind, share in DRILL_SHARES.items():
            end = start - int(arenas * share)
            self.kinds[end:start] = kind
            start = end
        self.playing = start                  # arenas [0, playing) are real self-play
        self.pool: list = []
        self.record: list = []
        self.returns = torch.zeros(arenas)
        self.wins = self.losses = self.fights = 0
        self.totals = {k: 0.0 for k in ArsenalSim.STATS}
        self.drill_totals = {k: 0.0 for k in ArsenalSim.STATS}
        self.drills = self.tank_wins = self.tank_fights = self.dyn_wins = self.dyn_fights = 0

    def add_snapshot(self, policy):
        self.pool.append(copy.deepcopy(policy).eval())
        self.record.append([1.0, 2.0])
        if len(self.pool) > 40:
            keep = max(len(self.league), 1)          # the named opponents stay in
            del self.pool[keep], self.record[keep]
        weights = [(lost / played) ** 2 + 0.01 for lost, played in self.record]
        older = random.choices(range(len(self.pool)), weights, k=3)
        chosen = [len(self.pool) - 1] * 3 + older
        chunks = torch.arange(self.playing).chunk(len(chosen))
        self.opponents = [(self.pool[i], rows, self.record[i]) for i, rows in zip(chosen, chunks)]

    def reset(self):
        everyone = torch.ones(self.num_envs, dtype=torch.bool)
        self.sim.reset(everyone)
        set_up_drills(self.sim, self.kinds, everyone)
        self.returns.zero_()
        self._obs = self.sim.observation()
        return self._obs[:self.num_envs].numpy()

    def step_async(self, actions):
        self._actions = torch.from_numpy(np.asarray(actions)).long()

    def step_wait(self):
        sim, n = self.sim, self.num_envs
        theirs = torch.zeros(n, len(ACTION_DIMS), dtype=torch.long)
        for policy, rows, _ in self.opponents:
            theirs[rows] = act(policy, self._obs[n:][rows])
        for kind in DRILL_SHARES:
            rows = torch.nonzero(self.kinds == kind).flatten()
            theirs[rows] = prop(kind, sim, rows + n)
        combos = {k: sim.stats[k][:n].clone() for k in COMBOS}
        far = (sim.pos[n:] - sim.pos[:n]).norm(dim=1)
        dealt, done, winner = sim.step(torch.cat([self._actions, theirs]))

        timeout = done & (winner == 0)
        rel = sim.pos[n:] - sim.pos[:n]
        yaw_err, pitch_err = aim_error(rel, sim.yaw[:n], sim.pitch[:n])
        # Drills are short; full fights (PLAY, TANK, DYNAMIC, and specialist archetypes) run to max_ticks.
        drill = torch.ones(n, dtype=torch.bool)
        for fk in FULL_KINDS:
            drill &= (self.kinds != fk)
        done = done | (drill & (sim.age >= 300))
        timeout = done & (winner == 0)
        # Damage and winning are the goal. A faint hint for looking at the opponent lets
        # aim get started; running out the clock costs nearly as much as losing.
        aim = torch.exp(-(yaw_err.abs() + pitch_err.abs()) / 30.0)
        reward = ((dealt[:n] - dealt[n:]) / 10.0 + 5.0 * winner * done
                  - 4.0 * timeout.float() + 0.004 * aim - 0.002
                  - 0.003 * (rel.norm(dim=1) > 10).float())
        for k, worth in COMBOS.items():
            reward += self.bonus * worth * (sim.stats[k][:n] - combos[k]).clamp(max=1.0)
        # Catching a runner: closing the distance is what matters there.
        closed = (far - rel.norm(dim=1)).clamp(-2.0, 2.0)
        reward += 0.03 * torch.where(self.kinds == RUNNER, closed, 0.0)
        for _, rows, record in self.opponents:
            record[0] += int(((winner[rows] < 0) & done[rows]).sum())
            record[1] += int(done[rows].sum())
        real = done & (self.kinds == PLAY)
        tanked = done & (self.kinds == TANK)
        self.tank_wins += int(((winner > 0) & tanked).sum())
        self.tank_fights += int(tanked.sum())
        moving = done & (self.kinds == DYNAMIC)
        self.dyn_wins += int(((winner > 0) & moving).sum())
        self.dyn_fights += int(moving.sum())
        self.wins += int(((winner > 0) & real).sum())
        self.losses += int(((winner < 0) & real).sum())
        self.fights += int(real.sum())
        if done.any():
            for k, v in sim.stats.items():
                self.totals[k] += float(v[:n][real].sum())
                self.drill_totals[k] += float(v[:n][done & drill].sum())
            self.drills += int((done & drill).sum())

        infos = [{} for _ in range(n)]
        obs = sim.observation()
        if done.any():
            for i in torch.nonzero(done).flatten().tolist():
                infos[i]["terminal_observation"] = obs[i].numpy().copy()
                infos[i]["TimeLimit.truncated"] = False
            sim.reset(done)
            set_up_drills(sim, self.kinds, done)
            obs = sim.observation()
        self._obs = obs
        return obs[:n].numpy(), reward.numpy().astype(np.float32), done.numpy().copy(), infos

    def close(self): pass
    def get_attr(self, attr_name, indices=None): return [None] * self.num_envs
    def set_attr(self, attr_name, value, indices=None): pass
    def env_method(self, method_name, *a, indices=None, **k): return [None] * self.num_envs
    def env_is_wrapped(self, wrapper_class, indices=None): return [False] * self.num_envs


@torch.no_grad()
def evaluate(policy, arenas: int = 500, kinds=("sword", "spear", "tank", "dynamic")) -> dict:
    results = {}
    for kind in kinds:
        sim = ArsenalSim(arenas)
        sim.reset(torch.ones(arenas, dtype=torch.bool), varied=False)
        sim.late[:] = 0.1
        if kind == "tank":
            set_up_drills(sim, torch.full((arenas,), TANK), torch.ones(arenas, dtype=torch.bool))
        done_all = torch.zeros(arenas, dtype=torch.bool)
        outcome = torch.zeros(arenas)
        stats = {k: torch.zeros(arenas) for k in sim.STATS}
        for _ in range(sim.max_ticks):
            obs = sim.observation()
            theirs = scripted(kind, obs[arenas:], sim, slice(arenas, None))
            _, done, winner = sim.step(torch.cat([act(policy, obs[:arenas]), theirs]))
            new = done & ~done_all
            outcome[new] = winner[new]
            for k in stats:
                stats[k][new] = sim.stats[k][:arenas][new]
            done_all |= done
            if done_all.all():
                break
        results[kind] = {
            "win": float((outcome > 0).float().mean()), "loss": float((outcome < 0).float().mean()),
            **{k: float(v.mean()) for k, v in stats.items()},
        }
    return results


class League(BaseCallback):
    def __init__(self, env: SelfPlay, path: Path):
        super().__init__()
        self.env, self.path = env, path
        self.next_snapshot = self.next_report = 0

    def _on_training_start(self):
        for path in self.env.league:           # earlier versions to keep practising against
            self.env.add_snapshot(PPO.load(path, device="cpu").policy)
        self.env.add_snapshot(self.model.policy)
        self.next_snapshot = self.model.num_timesteps + 3_000_000
        self.next_report = self.model.num_timesteps + 5_000_000

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_snapshot:
            self.env.add_snapshot(self.model.policy)
            self.next_snapshot = self.num_timesteps + 3_000_000
        if self.num_timesteps >= self.next_report:
            self.next_report = self.num_timesteps + 5_000_000
            e, fights = self.env, max(self.env.fights, 1)
            rates = {k: v / fights for k, v in e.totals.items()}
            fixed = evaluate(self.model.policy, arenas=200)
            print(f"{self.num_timesteps / 1e6:.0f}M | vs past self {e.wins / fights:.0%}-"
                  f"{e.losses / fights:.0%} | vs sword {fixed['sword']['win']:.0%} vs spear "
                  f"{fixed['spear']['win']:.0%} vs tank {e.tank_wins / max(e.tank_fights, 1):.0%} "
                  f"vs dynamic {e.dyn_wins / max(e.dyn_fights, 1):.0%} | "
                  + " ".join(f"{k} {v:.2f}" for k, v in rates.items())
                  + " | drills: " + " ".join(
                      f"{k} {v / max(e.drills, 1):.2f}" for k, v in e.drill_totals.items()),
                  flush=True)
            e.drills, e.drill_totals = 0, {k: 0.0 for k in e.drill_totals}
            e.wins = e.losses = e.fights = e.tank_wins = e.tank_fights = 0
            e.dyn_wins = e.dyn_fights = 0
            e.totals = {k: 0.0 for k in e.totals}
            self.model.save(str(self.path))
        return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=Path("pvprl_arsenal_ppo.zip"))
    ap.add_argument("--steps", type=int, default=600_000_000)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--arenas", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--learning-rate", type=float, default=5e-4)
    ap.add_argument("--entropy", type=float, default=0.008)
    ap.add_argument("--bonus", type=float, default=0.0)
    ap.add_argument("--league", nargs="*", default=[])
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    if args.evaluate:
        policy = PPO.load(str(args.model), device="cpu").policy
        for kind, result in evaluate(policy, arenas=1000).items():
            print(kind, {k: round(v, 3) for k, v in result.items()})
        return

    env = SelfPlay(args.arenas, args.bonus, tuple(args.league))
    if args.model.exists() and not args.fresh:
        model = PPO.load(str(args.model), env=env, device="cpu", custom_objects={
            "learning_rate": args.learning_rate, "ent_coef": args.entropy})
    else:
        model = PPO("MlpPolicy", env, device="cpu", n_steps=64, batch_size=16384, n_epochs=3,
                    gamma=0.995, gae_lambda=0.95, ent_coef=args.entropy,
                    learning_rate=args.learning_rate,
                    policy_kwargs={"net_arch": [256, 256]})
        with torch.no_grad():
            # Start out mostly not clicking or switching, so single actions can show effect.
            offsets = np.cumsum([0] + ACTION_DIMS)
            model.policy.action_net.bias[offsets[4]] += 3.5        # keep the held item
            model.policy.action_net.bias[offsets[5]] += 2.0        # no offhand swap
            model.policy.action_net.bias[offsets[8] + 5] += 1.0    # hold the view
            model.policy.action_net.bias[offsets[9] + 5] += 1.5
    model.learn(args.steps, callback=League(env, args.model), reset_num_timesteps=False)
    model.save(str(args.model))


if __name__ == "__main__":
    main()
