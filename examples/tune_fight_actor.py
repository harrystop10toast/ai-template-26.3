#!/usr/bin/env python3
"""
Adapt the actor trunk for fight grapples while keeping seed melee.

Grapple demos supervise slot, use and look only. Grounded fight states stay
close to the seed on every action head. Live play is still the raw policy.

    ./venv/bin/python3 examples/tune_fight_actor.py SEED.zip OUT.zip
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from stable_baselines3 import PPO

from seed_fight_grapple import collect_fight_demos, collect_placed_fight_demos
from seed_grapple import collect_intercept_demos
from seed_skills import multi_kl
from tune_fight_look import HEADS, collect_seed_states, head_ce

ACTION_DIMS_MOVE = (0, 1, 2, 3, 5, 6)  # walk, jump, sprint, swap, attack


def move_kl(new_logits, ref_logits):
    from arsenal_sim import ACTION_DIMS
    kl = 0.0
    parts_n = torch.split(new_logits, ACTION_DIMS, dim=1)
    parts_r = torch.split(ref_logits, ACTION_DIMS, dim=1)
    for h in ACTION_DIMS_MOVE:
        log_q = F.log_softmax(parts_n[h], dim=-1)
        p = F.softmax(parts_r[h], dim=-1)
        log_p = F.log_softmax(parts_r[h], dim=-1)
        kl = kl + (p * (log_p - log_q)).sum(dim=-1).mean()
    return kl


def main():
    torch.set_num_threads(4)
    torch.manual_seed(13)
    seed_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    model = PPO.load(str(seed_path), device="cpu")
    policy = model.policy
    seed = PPO.load(str(seed_path), device="cpu").policy.eval()
    champ = PPO.load("pvprl_arsenal_before_fight_grapple.zip", device="cpu").policy.eval()

    print("Collecting actor demonstrations...", flush=True)
    demos = [
        collect_intercept_demos(600, hard=False),
        collect_intercept_demos(600, exam_like=True),
        collect_fight_demos(seed, champ, n=300, ticks=190, launches=True),
        collect_fight_demos(seed, seed, n=220, ticks=170, launches=True),
        collect_placed_fight_demos(400, hard=True),
    ]
    demo_obs, demo_act = [], []
    for o, a in demos:
        take = min(len(o), 7000)
        idx = torch.randint(0, len(o), (take,))
        demo_obs.append(o[idx]); demo_act.append(a[idx])
    demo_obs = torch.cat(demo_obs, 0)
    demo_act = torch.cat(demo_act, 0)
    melee_obs, melee_log, air_obs = collect_seed_states(seed, champ)
    with torch.no_grad():
        air_log = seed.action_net(seed.mlp_extractor.forward_actor(air_obs))

    policy.train()
    params = (list(policy.mlp_extractor.policy_net.parameters())
              + list(policy.action_net.parameters()))
    opt = torch.optim.AdamW(params, lr=1.5e-4, weight_decay=1e-4)
    batch = 1024
    epochs = 16
    steps = max(len(demo_obs) // batch, 1)
    for ep in range(1, epochs + 1):
        dp = torch.randperm(len(demo_obs))
        mp = torch.randperm(len(melee_obs))
        ap = torch.randperm(len(air_obs))
        bc_sum = kl_sum = 0.0
        for i in range(steps):
            di = dp[i * batch:(i + 1) * batch]
            mi = mp[(i * batch) % max(len(melee_obs) - batch, 1):][:batch]
            ai = ap[(i * batch) % max(len(air_obs) - batch, 1):][:batch]
            d_logits = policy.action_net(policy.mlp_extractor.forward_actor(demo_obs[di]))
            m_logits = policy.action_net(policy.mlp_extractor.forward_actor(melee_obs[mi]))
            a_logits = policy.action_net(policy.mlp_extractor.forward_actor(air_obs[ai]))
            loss_bc = head_ce(d_logits, demo_act[di])
            loss_melee = multi_kl(m_logits, melee_log[mi])
            # On airborne fight states keep seed movement; look may follow the demos.
            loss_move = move_kl(a_logits, air_log[ai])
            loss = 1.15 * loss_bc + 1.8 * loss_melee + 0.7 * loss_move
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.5)
            opt.step()
            bc_sum += float(loss_bc.detach())
            kl_sum += float(loss_melee.detach())
        if ep in (1, 4, 8, 12, 16):
            print(f"  epoch {ep:2d}/{epochs} | look_bc={bc_sum / steps:.4f} | melee_kl={kl_sum / steps:.4f}",
                  flush=True)

    policy.eval()
    model.save(str(out_path))
    print(f"Saved actor-tuned checkpoint: {out_path}", flush=True)


if __name__ == "__main__":
    main()
