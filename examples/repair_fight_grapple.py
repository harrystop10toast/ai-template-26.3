#!/usr/bin/env python3
"""
Restore ordinary fighting on a grapple seed without scripting live play.

The grappler already looks up and lands pearls in fights. This pass keeps that
airborne look and puts seed melee back on grounded states.

    ./venv/bin/python3 examples/repair_fight_grapple.py GRAPPLE.zip MELEE.zip OUT.zip
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from stable_baselines3 import PPO

import train_arsenal as T
from arsenal_sim import ACTION_DIMS, ArsenalSim
from seed_skills import multi_ce, multi_kl


@torch.no_grad()
def collect(policy, opp, n=320, ticks=220, airborne=False):
    sim = ArsenalSim(n)
    sim.reset(torch.ones(n, dtype=torch.bool), varied=True)
    sim.late[:] = 0.1
    obs_list, act_list, logits_list = [], [], []
    for _ in range(ticks):
        obs = sim.observation()
        mine = obs[:n]
        logits = policy.action_net(policy.mlp_extractor.forward_actor(mine))
        keys = T.act(policy, mine, temperature=0.3)
        high = (~sim.on_ground[n:]) | (sim.pos[n:, 1] > 3.0)
        keep = high if airborne else ~high
        if keep.any():
            obs_list.append(mine[keep].clone())
            act_list.append(keys[keep].clone())
            logits_list.append(logits[keep].clone())
        right = T.act(opp, obs[n:], temperature=0.3)
        _, done, _ = sim.step(torch.cat([keys, right]))
        if done.any():
            sim.reset(done, varied=True)
    print(f"  {'air' if airborne else 'ground'} states: {sum(len(x) for x in obs_list)}",
          flush=True)
    return torch.cat(obs_list, 0), torch.cat(act_list, 0), torch.cat(logits_list, 0)


def main():
    torch.set_num_threads(4)
    torch.manual_seed(7)
    grape_path, melee_path, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    model = PPO.load(str(grape_path), device="cpu")
    policy = model.policy
    grape = PPO.load(str(grape_path), device="cpu").policy.eval()
    melee = PPO.load(str(melee_path), device="cpu").policy.eval()
    champ = PPO.load("pvprl_arsenal_before_fight_grapple.zip", device="cpu").policy.eval()

    print("Collecting repair states...", flush=True)
    air_obs, _, air_log = collect(grape, champ, airborne=True)
    gnd_obs, gnd_act, gnd_log = collect(melee, champ, airborne=False)

    policy.train()
    params = (list(policy.mlp_extractor.policy_net.parameters())
              + list(policy.action_net.parameters()))
    opt = torch.optim.AdamW(params, lr=2.0e-4, weight_decay=1e-4)
    batch = 1024
    epochs = 14
    steps = max(len(gnd_obs) // batch, 1)
    for ep in range(1, epochs + 1):
        gp = torch.randperm(len(gnd_obs))
        ap = torch.randperm(len(air_obs))
        kl_g = kl_a = bc = 0.0
        for i in range(steps):
            gi = gp[i * batch:(i + 1) * batch]
            start = (i * batch) % max(len(air_obs) - batch, 1)
            ai = ap[start:start + batch]
            g_logits = policy.action_net(policy.mlp_extractor.forward_actor(gnd_obs[gi]))
            a_logits = policy.action_net(policy.mlp_extractor.forward_actor(air_obs[ai]))
            loss_g = multi_kl(g_logits, gnd_log[gi])
            loss_a = multi_kl(a_logits, air_log[ai])
            loss_bc = multi_ce(g_logits, gnd_act[gi])
            # Grounded fight stays with the melee seed; airborne look stays with the grappler.
            loss = 1.6 * loss_g + 0.5 * loss_bc + 1.3 * loss_a
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            kl_g += float(loss_g.detach())
            kl_a += float(loss_a.detach())
            bc += float(loss_bc.detach())
        if ep in (1, 4, 8, 14):
            print(f"  epoch {ep:2d}/{epochs} | ground_kl={kl_g / steps:.4f} | "
                  f"air_kl={kl_a / steps:.4f} | melee_bc={bc / steps:.4f}", flush=True)

    policy.eval()
    model.save(str(out_path))
    print(f"Saved repaired checkpoint: {out_path}", flush=True)


if __name__ == "__main__":
    main()
