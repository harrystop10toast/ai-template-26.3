#!/usr/bin/env python3
"""
Teach fight-state pearl look without rewriting the rest of the kit.

Only the slot, use, yaw and pitch heads move. Movement, attack, swaps and the
feature trunk stay on the seed that already fights. Live play still lets the
policy choose every key.

    ./venv/bin/python3 examples/tune_fight_look.py SEED.zip OUT.zip
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from stable_baselines3 import PPO

import train_arsenal as T
from arsenal_sim import ACTION_DIMS, IDLE, PEARL, PITCH_BINS, YAW_BINS, ArsenalSim
from pearl_intercept import intercept
from seed_fight_grapple import collect_fight_demos, collect_placed_fight_demos
from seed_grapple import collect_intercept_demos
from seed_skills import nearest_bin

# slot, use, yaw, pitch
HEADS = (4, 7, 8, 9)
OFFSETS = [0]
for d in ACTION_DIMS:
    OFFSETS.append(OFFSETS[-1] + d)


def head_ce(logits, targets):
    loss = 0.0
    parts = torch.split(logits, ACTION_DIMS, dim=1)
    for h in HEADS:
        loss = loss + F.cross_entropy(parts[h], targets[:, h])
    return loss / len(HEADS)


def head_kl(new_logits, ref_logits):
    kl = 0.0
    for p_new, p_ref in zip(torch.split(new_logits, ACTION_DIMS, dim=1),
                            torch.split(ref_logits, ACTION_DIMS, dim=1)):
        log_q = F.log_softmax(p_new, dim=-1)
        p = F.softmax(p_ref, dim=-1)
        log_p = F.log_softmax(p_ref, dim=-1)
        kl = kl + (p * (log_p - log_q)).sum(dim=-1).mean()
    return kl


@torch.no_grad()
def collect_seed_states(seed, opp, n=320, ticks=220):
    sim = ArsenalSim(n)
    sim.reset(torch.ones(n, dtype=torch.bool), varied=True)
    sim.late[:] = 0.1
    melee_obs, melee_log = [], []
    air_obs = []
    for _ in range(ticks):
        obs = sim.observation()
        mine = obs[:n]
        logits = seed.action_net(seed.mlp_extractor.forward_actor(mine))
        high = (~sim.on_ground[n:]) | (sim.pos[n:, 1] > 3.0)
        if (~high).any():
            melee_obs.append(mine[~high].clone())
            melee_log.append(logits[~high].clone())
        if high.any():
            air_obs.append(mine[high].clone())
        left = T.act(seed, mine, temperature=0.3)
        right = T.act(opp, obs[n:], temperature=0.3)
        _, done, _ = sim.step(torch.cat([left, right]))
        if done.any():
            sim.reset(done, varied=True)
    print(f"  melee states {sum(len(x) for x in melee_obs)} air states {sum(len(x) for x in air_obs)}",
          flush=True)
    air = torch.cat(air_obs, 0) if air_obs else mine[:0]
    return torch.cat(melee_obs, 0), torch.cat(melee_log, 0), air


def mask_action_grads(action_net):
    keep = torch.zeros_like(action_net.weight)
    bias_keep = torch.zeros_like(action_net.bias)
    for h in HEADS:
        keep[OFFSETS[h]:OFFSETS[h + 1]] = 1.0
        bias_keep[OFFSETS[h]:OFFSETS[h + 1]] = 1.0
    if action_net.weight.grad is not None:
        action_net.weight.grad.mul_(keep)
    if action_net.bias.grad is not None:
        action_net.bias.grad.mul_(bias_keep)


def main():
    torch.set_num_threads(4)
    torch.manual_seed(11)
    seed_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    model = PPO.load(str(seed_path), device="cpu")
    policy = model.policy
    seed = PPO.load(str(seed_path), device="cpu").policy.eval()
    champ = PPO.load("pvprl_arsenal_before_fight_grapple.zip", device="cpu").policy.eval()

    print("Collecting look demonstrations...", flush=True)
    demos = [
        collect_intercept_demos(700, hard=False),
        collect_intercept_demos(700, hard=True),
        collect_intercept_demos(700, exam_like=True),
        collect_fight_demos(seed, champ, n=280, ticks=180, launches=True),
        collect_placed_fight_demos(360, hard=False),
        collect_placed_fight_demos(360, hard=True),
    ]
    demo_obs, demo_act = [], []
    for o, a in demos:
        take = min(len(o), 6000)
        idx = torch.randint(0, len(o), (take,))
        demo_obs.append(o[idx])
        demo_act.append(a[idx])
    demo_obs = torch.cat(demo_obs, 0)
    demo_act = torch.cat(demo_act, 0)
    melee_obs, melee_log, air_obs = collect_seed_states(seed, champ)
    air_log = seed.action_net(seed.mlp_extractor.forward_actor(air_obs)).detach()

    for p in policy.mlp_extractor.parameters():
        p.requires_grad_(False)
    policy.train()
    opt = torch.optim.AdamW(policy.action_net.parameters(), lr=8.0e-4, weight_decay=0.0)
    batch = 1024
    epochs = 18
    steps = max(len(demo_obs) // batch, 1)
    for ep in range(1, epochs + 1):
        dp = torch.randperm(len(demo_obs))
        mp = torch.randperm(len(melee_obs))
        ap = torch.randperm(len(air_obs))
        bc_sum = kl_sum = 0.0
        for i in range(steps):
            di = dp[i * batch:(i + 1) * batch]
            m_start = (i * batch) % max(len(melee_obs) - batch, 1)
            a_start = (i * batch) % max(len(air_obs) - batch, 1)
            mi = mp[m_start:m_start + batch]
            ai = ap[a_start:a_start + batch]
            d_logits = policy.action_net(policy.mlp_extractor.forward_actor(demo_obs[di]))
            m_logits = policy.action_net(policy.mlp_extractor.forward_actor(melee_obs[mi]))
            a_logits = policy.action_net(policy.mlp_extractor.forward_actor(air_obs[ai]))
            loss_bc = head_ce(d_logits, demo_act[di])
            # Melee look stays with the seed. Airborne look may move toward the intercept.
            loss = 1.2 * loss_bc + 1.6 * head_kl(m_logits, melee_log[mi]) + 0.15 * head_kl(a_logits, air_log[ai])
            opt.zero_grad()
            loss.backward()
            mask_action_grads(policy.action_net)
            opt.step()
            bc_sum += float(loss_bc.detach())
            kl_sum += float(head_kl(m_logits, melee_log[mi]).detach())
        if ep in (1, 6, 12, 18):
            print(f"  epoch {ep:2d}/{epochs} | look_bc={bc_sum / steps:.4f} | melee_kl={kl_sum / steps:.4f}",
                  flush=True)

    policy.eval()
    model.save(str(out_path))
    print(f"Saved look-tuned checkpoint: {out_path}", flush=True)


if __name__ == "__main__":
    main()
