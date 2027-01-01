#!/usr/bin/env python3
"""
Warm-start aerial pearl grapples into a spear / mace PPO copy.

A teacher aims with time-of-flight and gravity only while collecting demonstrations.
The saved checkpoint is still a plain policy: live play does not call this file.

    ./venv/bin/python3 examples/seed_pearl.py BASE.zip OUT.zip
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from stable_baselines3 import PPO

import train_arsenal as T
from arsenal_sim import (ACTION_DIMS, IDLE, PEARL, PITCH_BINS, SWORD, YAW_BINS, ArsenalSim,
                         aim_error, melee_in_reach, view_vector)
from seed_skills import (collect_disjoint_anchor, collect_grapple_demos, multi_ce, multi_kl,
                         nearest_bin)

YAW_T = torch.tensor(YAW_BINS)
PITCH_T = torch.tensor(PITCH_BINS)


def collect_moving_grapple_demos(n=1400):
    """Same lead throw as the still-airborne drill, against a strafing airborne opponent."""
    sim = ArsenalSim(n)
    sim.reset(torch.ones(n, dtype=torch.bool), varied=False)
    sim.late[:] = 0.0
    heading = torch.rand(n) * 2 * torch.pi
    way = torch.stack([torch.cos(heading), torch.zeros(n), torch.sin(heading)], 1)
    side = torch.stack([-way[:, 2], torch.zeros(n), way[:, 0]], 1)
    flat_d = 4.0 + torch.rand(n) * 9.0
    sim.pos[:n] = 0.0
    sim.pos[n:] = way * flat_d[:, None]
    sim.pos[n:, 1] = 7.0 + torch.rand(n) * 16.0
    sim.vel[:] = 0.0
    sim.vel[n:, 1] = 0.15 + torch.rand(n) * 0.9
    sim.vel[n:] += side * ((torch.rand(n) - 0.5) * 0.7)[:, None]
    sim.on_ground[:n], sim.on_ground[n:] = True, False
    sim.impulse_y[n:] = 0.0
    facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
    sim.yaw[:n] = facing + (torch.rand(n) - 0.5) * 70.0
    sim.yaw[n:] = facing + 180.0
    sim.pitch[:n], sim.pitch[n:] = 20.0 + torch.rand(n) * 50.0, 30.0
    sim.health[:] = 20.0
    sim.hold(torch.arange(n), torch.randint(0, 6, (n,)))
    sim.history[:, :n], sim.history[:, n:] = sim.pos[:n], sim.pos[n:]

    obs_buf, act_buf, alive_buf = [], [], []
    alive = torch.ones(n, dtype=torch.bool)
    tp_hit = torch.zeros(n, dtype=torch.bool)
    melee_done = torch.zeros(n, dtype=torch.bool)

    for _ in range(90):
        obs = sim.observation()[:n]
        keys = torch.tensor(IDLE).repeat(n, 1)
        theirs = torch.tensor(IDLE).repeat(n, 1)
        T.look_at(sim, torch.arange(n, 2 * n), theirs, most=30.0)
        theirs[:, 1] = torch.where((sim.age % 16) < 8, 0, 2)
        theirs[:, 0] = 1

        rel = sim.pos[n:] - sim.pos[:n]
        dist = rel.norm(dim=1).clamp(min=1.0)
        tof = (dist / 1.46).clamp(1.0, 22.0)
        pred = rel.clone()
        pred[:, 0] += sim.vel[n:, 0] * tof
        pred[:, 2] += sim.vel[n:, 2] * tof
        pred_y = (sim.pos[n:, 1] + sim.vel[n:, 1] * tof - 0.038 * tof * tof).clamp(min=0.5)
        pred[:, 1] = pred_y - sim.pos[:n, 1] + 0.014 * tof * tof

        y_lead, p_lead = aim_error(pred, sim.yaw[:n], sim.pitch[:n])
        y_dir, p_dir = aim_error(rel, sim.yaw[:n], sim.pitch[:n])

        aiming_throw = ~tp_hit & ~sim.pearl_on[:n] & (sim.pos[n:, 1] > 4.0) & (sim.pearl_cd[:n] <= 0)
        in_flight = ~tp_hit & sim.pearl_on[:n]
        after_tp = tp_hit & ~melee_done

        keys[aiming_throw, 8] = nearest_bin(YAW_T, y_lead[aiming_throw].clamp(-90, 90))
        keys[aiming_throw, 9] = nearest_bin(PITCH_T, p_lead[aiming_throw].clamp(-90, 90))
        keys[aiming_throw, 4] = torch.where(sim.slot[:n][aiming_throw] != PEARL, PEARL + 1, 0)
        aligned = (y_lead.abs() < 3.5) & (p_lead.abs() < 3.5) & (sim.slot[:n] == PEARL)
        keys[aiming_throw, 7] = aligned[aiming_throw].long()

        keys[in_flight, 8] = nearest_bin(YAW_T, y_dir[in_flight].clamp(-90, 90))
        keys[in_flight, 9] = nearest_bin(PITCH_T, p_dir[in_flight].clamp(-90, 90))
        keys[in_flight, 4] = torch.where(sim.slot[:n][in_flight] != SWORD, SWORD + 1, 0)

        keys[after_tp, 8] = nearest_bin(YAW_T, y_dir[after_tp].clamp(-90, 90))
        keys[after_tp, 9] = nearest_bin(PITCH_T, p_dir[after_tp].clamp(-90, 90))
        keys[after_tp, 0] = 2
        keys[after_tp, 3] = 1
        keys[after_tp, 4] = torch.where(sim.slot[:n][after_tp] != SWORD, SWORD + 1, 0)
        reach = melee_in_reach(rel, view_vector(sim.yaw[:n], sim.pitch[:n]))
        keys[after_tp, 6] = reach[after_tp].long()

        rec = alive & (aiming_throw | in_flight | after_tp)
        obs_buf.append(obs.clone())
        act_buf.append(keys.clone())
        alive_buf.append(rec.clone())

        was_on = sim.pearl_on[:n].clone()
        prev_h = sim.stats["melee_hits"][:n].clone()
        opp_y_pre = sim.pos[n:, 1].clone()
        _, done, _ = sim.step(torch.cat([keys, theirs]))
        landed_tp = (was_on & ~sim.pearl_on[:n] & (sim.pos[:n, 1] > 3.0)
                     & ((sim.pos[n:] - sim.pos[:n]).norm(dim=1) < 4.5))
        tp_hit |= landed_tp
        melee_done |= (sim.stats["melee_hits"][:n] > prev_h) & tp_hit & (opp_y_pre > 4.0)
        alive &= ~done & ~melee_done
        if not alive.any():
            break

    keep = melee_done
    obs_all = torch.stack(obs_buf, 0)[:, keep]
    act_all = torch.stack(act_buf, 0)[:, keep]
    msk_all = torch.stack(alive_buf, 0)[:, keep]
    print(f"  MOVING GRAPPLE demos: {int(tp_hit.sum())}/{n} tp-hit ({int(keep.sum())} midair-hit), "
          f"{int(msk_all.sum())} samples", flush=True)
    return obs_all[msk_all], act_all[msk_all]


def main():
    torch.set_num_threads(3)
    torch.manual_seed(42)
    base_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    print(f"Loading base model: {base_path}", flush=True)
    model = PPO.load(str(base_path), device="cpu")
    policy = model.policy

    league_paths = [Path(p) for p in ("pvprl_arsenal_pro3.zip",
                                      "pvprl_arsenal_super3.zip",
                                      "pvprl_arsenal_gm5_final.zip") if Path(p).exists()]
    league = [PPO.load(str(p), device="cpu").policy.eval() for p in league_paths]

    print("Collecting pearl grapple demonstrations...", flush=True)
    demos = [collect_grapple_demos(1600), collect_moving_grapple_demos(1600)]
    target_n = 12000
    demo_obs, demo_act = [], []
    for o, a in demos:
        if len(o) == 0:
            raise SystemExit("no successful grapple demonstrations")
        idx = torch.randint(0, len(o), (target_n,))
        demo_obs.append(o[idx])
        demo_act.append(a[idx])
    demo_obs = torch.cat(demo_obs, 0)
    demo_act = torch.cat(demo_act, 0)

    print("Collecting combat states that should keep the current fight...", flush=True)
    anc_obs, anc_log = collect_disjoint_anchor(policy.eval(), league, n=384, ticks=220)

    policy.train()
    actor_params = (list(policy.mlp_extractor.policy_net.parameters())
                    + list(policy.action_net.parameters()))
    epochs = 20
    opt = torch.optim.AdamW(actor_params, lr=6e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.2e-4)

    batch = 1024
    steps_per_epoch = len(demo_obs) // batch
    for ep in range(1, epochs + 1):
        d_perm = torch.randperm(len(demo_obs))
        a_perm = torch.randperm(len(anc_obs))
        bc_sum = kl_sum = 0.0
        for i in range(steps_per_epoch):
            di = d_perm[i * batch:(i + 1) * batch]
            start = (i * batch) % max(len(anc_obs) - batch, 1)
            ai = a_perm[start:start + batch]
            d_logits = policy.action_net(policy.mlp_extractor.forward_actor(demo_obs[di]))
            a_logits = policy.action_net(policy.mlp_extractor.forward_actor(anc_obs[ai]))
            loss_bc = multi_ce(d_logits, demo_act[di])
            loss_kl = multi_kl(a_logits, anc_log[ai])
            loss = loss_bc + 1.2 * loss_kl
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, 2.0)
            opt.step()
            bc_sum += float(loss_bc.detach())
            kl_sum += float(loss_kl.detach())
        sched.step()
        if ep in (1, 4, 8, 12, 16, 20):
            print(f"  epoch {ep:2d}/{epochs} | bc={bc_sum / steps_per_epoch:.4f} | "
                  f"kl={kl_sum / steps_per_epoch:.4f}", flush=True)

    policy.eval()
    model.save(str(out_path))
    print(f"Saved pearl-seeded checkpoint: {out_path}", flush=True)


if __name__ == "__main__":
    main()
