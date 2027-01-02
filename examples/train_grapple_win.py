#!/usr/bin/env python3
"""
PPO from the champion, against the champion, with learned pearl grapples.

The learner starts as an exact copy of the champion with one extra output, the grapple gate
(grapple.py). It fights mostly the frozen champion, plus snapshots of itself and a few older
checkpoints so that it keeps fighting well in general. Nothing is scripted: the policy presses
every key and decides which throws are grapples. A small bonus marks grapples that land.

The simulation runs on the CPU and the networks on the GPU (MPS) when there is one. Writes
OUT.zip (a normal checkpoint), OUT.state.pt (to resume) and numbered snapshots. It never
writes the champion files.

    ./venv/bin/python3 examples/train_grapple_win.py --champion CHAMPION.zip --aim AIM.pt \
        --out pvprl_arsenal_grapplewin.zip
"""
from __future__ import annotations

import argparse
import copy
import os
import random
import time
from pathlib import Path

import torch
from stable_baselines3 import PPO
from torch import nn

from arsenal_sim import ACTION_DIMS, ArsenalSim, aim_error
from grapple import AimNet, Fighter, make_aimer
from h2h_grapple import duel, line

SIZES = list(ACTION_DIMS) + [2]            # the last head is the grapple gate
GATE, YAW, PITCH = len(ACTION_DIMS), 8, 9
HEADS = len(SIZES)


def mlp(inputs: int, width: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh())


class Net(nn.Module):
    """The champion's actor and critic, with the gate beside the action head."""

    def __init__(self, inputs: int, width: int):
        super().__init__()
        self.inputs = inputs            # older checkpoints see a prefix of the observation
        self.pi, self.vf = mlp(inputs, width), mlp(inputs, width)
        self.action, self.gate = nn.Linear(width, sum(ACTION_DIMS)), nn.Linear(width, 2)
        self.value = nn.Linear(width, 1)

    @classmethod
    def from_champion(cls, policy, gate_bias: float) -> "Net":
        width = policy.action_net.in_features
        net = cls(policy.observation_space.shape[0], width)
        net.pi.load_state_dict(policy.mlp_extractor.policy_net.state_dict())
        net.vf.load_state_dict(policy.mlp_extractor.value_net.state_dict())
        net.action.load_state_dict(policy.action_net.state_dict())
        net.value.load_state_dict(policy.value_net.state_dict())
        with torch.no_grad():
            net.gate.weight.zero_()
            net.gate.bias.copy_(torch.tensor([0.0, gate_bias]))
        return net

    def logits(self, obs):
        latent = self.pi(obs[:, :self.inputs])
        return torch.cat([self.action(latent), self.gate(latent)], 1)

    def values(self, obs):
        return self.value(self.vf(obs[:, :self.inputs])).squeeze(1)


def sample(logits: torch.Tensor, temperature=None) -> torch.Tensor:
    """One choice per head. `temperature` is a number or one per row; 0 is argmax."""
    noise = -torch.log(-torch.log(torch.rand_like(logits).clamp(1e-6, 1 - 1e-6)))
    noisy = logits + noise * (1.0 if temperature is None else temperature)
    return torch.stack([part.argmax(1) for part in torch.split(noisy, SIZES, dim=1)], 1)


def log_prob_entropy(logits, keys, used):
    """Sum over heads, counting a head only where its choice had an effect."""
    logp, entropy = 0.0, 0.0
    for h, part in enumerate(torch.split(logits, SIZES, dim=1)):
        log_p = part.log_softmax(1)
        logp = logp + log_p.gather(1, keys[:, h:h + 1]).squeeze(1) * used[:, h]
        entropy = entropy - (log_p.exp() * log_p).sum(1) * used[:, h]
    return logp, entropy


class Opponent:
    def __init__(self, name: str, net: Net, gated: bool, temps=(1.0, 0.5, 0.3, 0.0)):
        self.name, self.net, self.gated, self.temps = name, net.eval(), gated, temps
        self.wins = self.losses = self.fights = 0


class League:
    """Arenas are split into fixed groups, one per opponent."""

    def __init__(self, champion: Net, older: list[Net], learner: Net, arenas: int, device,
                 shares=(0.60, 0.30, 0.10)):
        self.device = device
        entries = [(Opponent("champion", champion, False), shares[0])]
        for i in range(3):
            entries.append((Opponent(f"self{i}", copy.deepcopy(learner), True, (1.0, 1.0, 0.5, 0.3)),
                            shares[1] / 3))
        for i, net in enumerate(older):
            entries.append((Opponent(f"older{i}", net, False), shares[2] / max(len(older), 1)))
        self.opponents = [e[0] for e in entries]
        edges = [0]
        for _, share in entries[:-1]:
            edges.append(edges[-1] + int(round(share * arenas)))
        edges.append(arenas)
        self.rows = [torch.arange(edges[i], edges[i + 1]) for i in range(len(entries))]
        self.temperature = torch.zeros(arenas)
        self.next_slot = 0
        self.retemper(torch.ones(arenas, dtype=torch.bool))

    def retemper(self, arenas: torch.Tensor):
        for opponent, rows in zip(self.opponents, self.rows):
            chosen = rows[arenas[rows]]
            choices = torch.tensor(opponent.temps)
            self.temperature[chosen] = choices[torch.randint(0, len(choices), (len(chosen),))]

    def snapshot(self, learner: Net):
        """The oldest self-copy becomes the learner as it is now."""
        self.opponents[1 + self.next_slot].net.load_state_dict(learner.state_dict())
        self.next_slot = (self.next_slot + 1) % 3


def export(champion_zip: str, net: Net, aim_state: dict, path: Path):
    model = PPO.load(champion_zip, device="cpu")
    policy = model.policy
    cpu = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    part = lambda prefix: {k[len(prefix):]: v for k, v in cpu.items() if k.startswith(prefix)}
    policy.mlp_extractor.policy_net.load_state_dict(part("pi."))
    policy.mlp_extractor.value_net.load_state_dict(part("vf."))
    policy.action_net.load_state_dict(part("action."))
    policy.value_net.load_state_dict(part("value."))
    model.grapple_head, model.grapple_aim = part("gate."), aim_state
    tmp = path.with_name(path.stem + ".tmp.zip")
    model.save(str(tmp))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--champion", required=True)
    ap.add_argument("--aim", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--older", nargs="*", default=[])
    ap.add_argument("--steps", type=float, default=2e9)
    ap.add_argument("--arenas", type=int, default=8192)
    ap.add_argument("--horizon", type=int, default=48)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--entropy", type=float, default=0.005)
    ap.add_argument("--hit-bonus", type=float, default=0.25)
    ap.add_argument("--miss-cost", type=float, default=0.10)
    ap.add_argument("--follow-bonus", type=float, default=0.20)
    ap.add_argument("--gate-bias", type=float, default=-1.0)
    ap.add_argument("--champion-share", type=float, default=0.60)
    ap.add_argument("--eval-every", type=int, default=150, help="updates between head-to-heads")
    ap.add_argument("--threads", type=int, default=5)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    gamma, lam, clip = 0.996, 0.95, 0.2
    n, horizon = args.arenas, args.horizon

    champion_fighter = Fighter.load(args.champion)
    champion = Net.from_champion(champion_fighter.policy, -20.0).to(device)
    older = [Net.from_champion(Fighter.load(p).policy, -20.0).to(device) for p in args.older]
    aim_state = torch.load(args.aim)
    aim_net = AimNet()
    aim_net.load_state_dict(aim_state)

    net = Net.from_champion(champion_fighter.policy, args.gate_bias).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    state_path = args.out.with_suffix(".state.pt")
    steps, update, snapshots = 0, 0, None
    if state_path.exists():
        saved = torch.load(state_path, map_location="cpu", weights_only=False)
        net.load_state_dict(saved["net"])
        opt.load_state_dict(saved["opt"])
        steps, update, snapshots = saved["steps"], saved["update"], saved["snapshots"]
        print(f"resumed at {steps / 1e6:.0f}M steps", flush=True)
    for group in opt.param_groups:
        group["lr"] = args.lr

    rest = 1.0 - args.champion_share
    shares = (args.champion_share, rest * (0.75 if older else 1.0), rest * 0.25 if older else 0.0)
    league = League(champion, older, net, n, device, shares)
    if snapshots:
        for opponent, weights in zip(league.opponents[1:4], snapshots):
            opponent.net.load_state_dict(weights)

    sim = ArsenalSim(n)
    sim.lag_low, sim.lag_high = 1, 4     # the live game shows the opponent about 2 ticks late
    sim.aimer = make_aimer(aim_net)
    everyone = torch.ones(n, dtype=torch.bool)
    sim.reset(everyone)
    sim.late[:] = torch.rand(sim.m) * 0.2
    # Spread episode ages so fights do not all end together.
    sim.age[:] = torch.randint(0, sim.max_ticks // 2, (n,))
    obs = sim.observation()
    inputs = obs.shape[1]

    O = torch.zeros(horizon, n, inputs, device=device)
    K = torch.zeros(horizon, n, HEADS, dtype=torch.long, device=device)
    used = torch.ones(horizon, n, HEADS)
    reward = torch.zeros(horizon, n)
    finished = torch.zeros(horizon, n)
    since_grapple = torch.full((n,), 1000.0)
    tally = dict.fromkeys(("grapples", "hits", "follows", "throws"), 0.0)
    opp_rows = [r + n for r in league.rows]
    started, start_steps = time.time(), steps

    while steps < args.steps:
        with torch.no_grad():
            for t in range(horizon):
                on_device = obs.to(device)
                O[t] = on_device[:n]
                picks = [sample(net.logits(O[t]))]
                temps = league.temperature.to(device)[:, None]
                for opponent, rows in zip(league.opponents, league.rows):
                    if len(rows) == 0:
                        continue
                    logits = opponent.net.logits(on_device[n:][rows.to(device)])
                    picks.append(sample(logits, temps[rows.to(device)]))
                chosen = torch.cat(picks)
                K[t] = chosen[:n]
                chosen = chosen.cpu()
                keys = torch.empty(sim.m, HEADS, dtype=torch.long)
                keys[:n] = chosen[:n]
                at = n
                for opponent, rows in zip(league.opponents, opp_rows):
                    count = len(rows)
                    keys[rows] = chosen[at:at + count]
                    if not opponent.gated:
                        keys[rows, GATE] = 0
                    at += count

                throws = sim.stats["pearl_throws"][:n].clone()
                melee = sim.stats["melee_hits"][:n].clone()
                dealt, done, winner = sim.step(keys[:, :GATE], keys[:, GATE].bool())

                rel = sim.pos[n:] - sim.pos[:n]
                yaw_err, pitch_err = aim_error(rel, sim.yaw[:n], sim.pitch[:n])
                aim = torch.exp(-(yaw_err.abs() + pitch_err.abs()) / 30.0)
                timeout = done & (winner == 0)
                hit, miss = sim.grapple_hit[:n], sim.grapple_miss[:n]
                since_grapple = torch.where(hit, 0.0, since_grapple + 1)
                follow = (sim.stats["melee_hits"][:n] > melee) & (since_grapple <= 30)
                since_grapple = torch.where(follow, 1000.0, since_grapple)
                reward[t] = ((dealt[:n] - dealt[n:]) / 10.0 + 5.0 * winner * done
                             - 4.0 * timeout.float() + 0.004 * aim - 0.002
                             - 0.003 * (rel.norm(dim=1) > 10).float()
                             + args.hit_bonus * hit.float() - args.miss_cost * miss.float()
                             + args.follow_bonus * follow.float())
                finished[t] = done.float()
                used[t] = 1.0
                used[t, :, GATE] = sim.steerable[:n].float()
                used[t, :, YAW] = used[t, :, PITCH] = (~sim.steered[:n]).float()
                tally["throws"] += float((sim.stats["pearl_throws"][:n] - throws).sum())
                tally["grapples"] += float((sim.steered[:n] & (sim.stats["pearl_throws"][:n] > throws)).sum())
                tally["hits"] += float(hit.sum())
                tally["follows"] += float(follow.sum())

                if done.any():
                    for opponent, rows in zip(league.opponents, league.rows):
                        ended = done[rows]
                        opponent.fights += int(ended.sum())
                        opponent.wins += int((ended & (winner[rows] > 0)).sum())
                        opponent.losses += int((ended & (winner[rows] < 0)).sum())
                    since_grapple[done] = 1000.0
                    sim.reset(done)
                    both = torch.cat([done, done])
                    sim.late[both] = torch.rand(int(both.sum())) * 0.2
                    league.retemper(done)
                obs = sim.observation()

            flat_obs = O.reshape(-1, inputs)
            values = torch.cat([net.values(c) for c in flat_obs.split(65536)]).reshape(horizon, n)
            values = values.cpu()
            following = net.values(obs[:n].to(device)).cpu()
            advantage = torch.zeros(horizon, n)
            running = torch.zeros(n)
            for t in reversed(range(horizon)):
                alive = 1.0 - finished[t]
                delta = reward[t] + gamma * following * alive - values[t]
                running = delta + gamma * lam * alive * running
                advantage[t] = running
                following = values[t]
            returns = advantage + values

            flat_keys = K.reshape(-1, HEADS)
            flat_used = used.reshape(-1, HEADS).to(device)
            adv = advantage.reshape(-1).to(device)
            ret = returns.reshape(-1).to(device)
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
            old_logp = torch.cat([
                log_prob_entropy(net.logits(o), k, u)[0] for o, k, u in
                zip(flat_obs.split(65536), flat_keys.split(65536), flat_used.split(65536))])

        total = len(adv)
        batch = 32768
        kl_seen = 0.0
        for epoch in range(3):
            order = torch.randperm(total, device=device)
            kl_sum = 0.0
            for i in range(total // batch):
                rows = order[i * batch:(i + 1) * batch]
                o = flat_obs[rows]
                logp, entropy = log_prob_entropy(net.logits(o), flat_keys[rows], flat_used[rows])
                ratio = (logp - old_logp[rows]).exp()
                a = adv[rows]
                policy_loss = -torch.min(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a).mean()
                value_loss = (net.values(o) - ret[rows]).pow(2).mean()
                loss = policy_loss + 0.5 * value_loss - args.entropy * entropy.mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
                kl_sum += ((ratio - 1) - (logp - old_logp[rows])).mean().detach()
            kl_seen = float(kl_sum) / max(total // batch, 1)
            if kl_seen > 0.03:
                break

        steps += horizon * n
        update += 1
        if update % 10 == 0:
            speed = (steps - start_steps) / (time.time() - started)
            groups = {}
            for o in league.opponents:
                g = groups.setdefault(o.name.rstrip("0123456789"), [0, 0, 0])
                g[0] += o.wins
                g[1] += o.losses
                g[2] += o.fights
                o.wins = o.losses = o.fights = 0
            record = " | ".join(f"{k} {w / max(f, 1):.0%}-{l / max(f, 1):.0%}"
                                for k, (w, l, f) in groups.items())
            grapples = max(tally["grapples"], 1)
            print(f"{time.strftime('%H:%M:%S')} {steps / 1e6:.0f}M ({speed / 1000:.0f}k/s) | {record} | "
                  f"grapple share of throws {tally['grapples'] / max(tally['throws'], 1):.0%}, "
                  f"hit {tally['hits'] / grapples:.0%}, melee after {tally['follows'] / grapples:.0%} "
                  f"| kl {kl_seen:.4f}", flush=True)
            tally = dict.fromkeys(tally, 0.0)
        if update % 40 == 0:
            league.snapshot(net)
        if update % 25 == 0:
            torch.save({"net": {k: v.cpu() for k, v in net.state_dict().items()},
                        "opt": opt.state_dict(), "steps": steps, "update": update,
                        "snapshots": [{k: v.cpu() for k, v in o.net.state_dict().items()}
                                      for o in league.opponents[1:4]]},
                       str(state_path) + ".tmp")
            os.replace(str(state_path) + ".tmp", state_path)
        if update % args.eval_every == 0 or update == 20:
            export(args.champion, net, aim_state, args.out)
            export(args.champion, net, aim_state,
                   args.out.with_name(f"{args.out.stem}_{steps // 1_000_000:05d}M.zip"))
            mine = Fighter.load(args.out)
            threads = torch.get_num_threads()
            for temperature, side in ((1.0, 0), (0.3, 1), (0.0, 0)):
                r = duel(mine, champion_fighter, 1500, temperature, side, seed=random.randrange(10**6))
                print(f"EVAL {steps / 1e6:.0f}M temp {temperature} side {side}: {line(r)}", flush=True)
            torch.set_num_threads(threads)

    export(args.champion, net, aim_state, args.out)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
