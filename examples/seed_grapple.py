#!/usr/bin/env python3
"""
Warm-start aerial pearl grapples into a grown spear / mace PPO copy.

A teacher aims with drag/gravity intercept only while collecting demonstrations.
The saved checkpoint is still a plain policy: live play does not call this file.

    ./venv/bin/python3 examples/seed_grapple.py BASE.zip OUT.zip
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from stable_baselines3 import PPO

import train_arsenal as T
from arsenal_sim import (ACTION_DIMS, IDLE, PEARL, PITCH_BINS, SWORD, YAW_BINS, ArsenalSim,
                         aim_error, melee_in_reach, view_vector)
from pearl_intercept import intercept
from seed_skills import collect_disjoint_anchor, multi_ce, multi_kl, nearest_bin

YAW_T = torch.tensor(YAW_BINS)
PITCH_T = torch.tensor(PITCH_BINS)


def collect_intercept_demos(n=1600, hard=False, exam_like=False, high=False):
    sim = ArsenalSim(n)
    sim.reset(torch.ones(n, dtype=torch.bool), varied=False)
    sim.late[:] = 0.0
    heading = torch.rand(n) * 2 * torch.pi
    way = torch.stack([torch.cos(heading), torch.zeros(n), torch.sin(heading)], 1)
    side = torch.stack([-way[:, 2], torch.zeros(n), way[:, 0]], 1)
    if high:
        flat = 3.0 + torch.rand(n) * 10.0
        opp_high = 16.0 + torch.rand(n) * 16.0
        yaw_span, pitch0, strafe = 50.0, 0.0, 0.20
        vy = torch.rand(n) * 1.0
        pearl_hand = 0.50
    elif exam_like:
        flat = 3.0 + torch.rand(n) * 7.0
        opp_high = 8.0 + torch.rand(n) * 16.0
        yaw_span, pitch0, strafe = 40.0, 0.0, 0.12
        vy = 0.2 + torch.rand(n) * 0.8
        pearl_hand = 0.45
    elif hard:
        flat = 4.0 + torch.rand(n) * 8.0
        opp_high = 8.0 + torch.rand(n) * 12.0
        yaw_span, pitch0, strafe = 80.0, 15.0, 0.40
        vy = 0.15 + torch.rand(n) * 0.80
        pearl_hand = 0.55
    else:
        flat = 3.0 + torch.rand(n) * 4.0
        opp_high = 6.5 + torch.rand(n) * 6.0
        yaw_span, pitch0, strafe = 30.0, -10.0, 0.08
        vy = 0.15 + torch.rand(n) * 0.40
        pearl_hand = 0.80
    sim.pos[:n] = 0.0
    sim.pos[n:] = way * flat[:, None]
    sim.pos[n:, 1] = opp_high
    sim.vel[:] = 0.0
    sim.vel[n:, 1] = vy
    sim.vel[n:] += side * ((torch.rand(n) - 0.5) * strafe)[:, None]
    sim.on_ground[:n], sim.on_ground[n:] = True, False
    sim.impulse_y[n:] = 0.0
    facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
    sim.yaw[:n] = facing + (torch.rand(n) - 0.5) * yaw_span
    sim.yaw[n:] = facing + 180.0
    sim.pitch[:n], sim.pitch[n:] = pitch0, 20.0
    sim.health[:] = 20.0
    if exam_like or high:
        sim.hold(torch.arange(n), torch.where(torch.rand(n) < pearl_hand, torch.full((n,), PEARL),
                                             torch.full((n,), SWORD)))
    else:
        sim.hold(torch.arange(n), torch.where(torch.rand(n) < pearl_hand, torch.full((n,), PEARL),
                                             torch.randint(0, 6, (n,))))
    sim.hold(torch.arange(n, 2 * n), SWORD)
    sim.history[:, :n], sim.history[:, n:] = sim.pos[:n], sim.pos[n:]

    obs_buf, act_buf, alive_buf = [], [], []
    alive = torch.ones(n, dtype=torch.bool)
    tp_hit = torch.zeros(n, dtype=torch.bool)

    for _ in range(80):
        obs = sim.observation()[:n]
        keys = torch.tensor(IDLE).repeat(n, 1)
        theirs = torch.tensor(IDLE).repeat(n, 1)
        T.look_at(sim, torch.arange(n, 2 * n), theirs, most=25.0)
        if hard:
            theirs[:, 1] = torch.where((sim.age % 16) < 8, 0, 2)

        rel = sim.pos[n:] - sim.pos[:n]
        info = intercept(rel, sim.vel[:n], sim.on_ground[:n], sim.vel[n:],
                         sim.on_ground[n:], sim.yaw[:n], sim.pitch[:n])
        y_dir, p_dir = aim_error(rel, sim.yaw[:n], sim.pitch[:n])

        aiming = ~tp_hit & ~sim.pearl_on[:n] & (sim.pos[n:, 1] > 4.0) & (sim.pearl_cd[:n] <= 0)
        in_flight = ~tp_hit & sim.pearl_on[:n]
        after_tp = tp_hit

        keys[aiming, 8] = nearest_bin(YAW_T, info["yaw_err"][aiming].clamp(-90, 90))
        keys[aiming, 9] = nearest_bin(PITCH_T, info["pitch_err"][aiming].clamp(-90, 90))
        keys[aiming, 4] = torch.where(sim.slot[:n][aiming] != PEARL, PEARL + 1, 0)
        aligned = ((info["yaw_err"].abs() < 3.0) & (info["pitch_err"].abs() < 3.0)
                   & (sim.slot[:n] == PEARL) & (info["miss"] < 0.9))
        keys[aiming, 7] = aligned[aiming].long()

        keys[in_flight, 8] = nearest_bin(YAW_T, y_dir[in_flight].clamp(-90, 90))
        keys[in_flight, 9] = nearest_bin(PITCH_T, p_dir[in_flight].clamp(-90, 90))
        keys[in_flight, 4] = torch.where(sim.slot[:n][in_flight] != SWORD, SWORD + 1, 0)

        keys[after_tp, 8] = nearest_bin(YAW_T, y_dir[after_tp].clamp(-90, 90))
        keys[after_tp, 9] = nearest_bin(PITCH_T, p_dir[after_tp].clamp(-90, 90))
        keys[after_tp, 4] = torch.where(sim.slot[:n][after_tp] != SWORD, SWORD + 1, 0)
        reach = melee_in_reach(rel, view_vector(sim.yaw[:n], sim.pitch[:n]))
        keys[after_tp, 6] = reach[after_tp].long()

        rec = alive & (aiming | in_flight | after_tp)
        obs_buf.append(obs.clone())
        act_buf.append(keys.clone())
        alive_buf.append(rec.clone())

        was_on = sim.pearl_on[:n].clone()
        _, done, _ = sim.step(torch.cat([keys, theirs]))
        landed = (was_on & ~sim.pearl_on[:n] & (sim.pos[:n, 1] > 3.0)
                  & ((sim.pos[n:] - sim.pos[:n]).norm(dim=1) < 4.5))
        tp_hit |= landed
        alive &= ~done
        if not alive.any():
            break

    keep = tp_hit
    if not keep.any():
        raise SystemExit("no successful intercept demonstrations")
    obs_all = torch.stack(obs_buf, 0)[:, keep]
    act_all = torch.stack(act_buf, 0)[:, keep]
    msk_all = torch.stack(alive_buf, 0)[:, keep]
    tag = "HIGH" if high else ("EXAM" if exam_like else ("HARD" if hard else "EASY"))
    print(f"  {tag} GRAPPLE demos: {int(tp_hit.sum())}/{n} hits, "
          f"{int(msk_all.sum())} samples", flush=True)
    return obs_all[msk_all], act_all[msk_all]


def main():
    torch.set_num_threads(3)
    torch.manual_seed(42)
    base_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    print(f"Loading base model: {base_path}", flush=True)
    model = PPO.load(str(base_path), device="cpu")
    policy = model.policy

    print("Collecting intercept grapple demonstrations...", flush=True)
    demos = [collect_intercept_demos(1200, hard=False),
             collect_intercept_demos(1200, hard=True),
             collect_intercept_demos(1200, exam_like=True),
             collect_intercept_demos(1400, high=True)]
    target_n = 11000
    demo_obs, demo_act = [], []
    for o, a in demos:
        idx = torch.randint(0, len(o), (target_n,))
        demo_obs.append(o[idx])
        demo_act.append(a[idx])
    demo_obs = torch.cat(demo_obs, 0)
    demo_act = torch.cat(demo_act, 0)

    print("Collecting combat states that should keep the current fight...", flush=True)
    league = [policy.eval()]
    anc_obs, anc_log = collect_disjoint_anchor(policy.eval(), league, n=320, ticks=180)

    policy.train()
    actor_params = (list(policy.mlp_extractor.policy_net.parameters())
                    + list(policy.action_net.parameters()))
    epochs = 24
    opt = torch.optim.AdamW(actor_params, lr=6e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.0e-4)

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
            # Yaw/pitch heads need to move; keep a firm KL on the rest of the fight.
            # Extra look-head imitation: yaw then pitch are the last two MultiDiscrete parts.
            look_bc = 0.0
            for part, col in zip(torch.split(d_logits, ACTION_DIMS, dim=1)[-2:],
                                 demo_act[di][:, -2:].unbind(1)):
                look_bc = look_bc + torch.nn.functional.cross_entropy(part, col)
            loss = 1.2 * loss_bc + 0.8 * look_bc + 0.55 * loss_kl
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, 2.0)
            opt.step()
            bc_sum += float(loss_bc.detach())
            kl_sum += float(loss_kl.detach())
        sched.step()
        if ep in (1, 6, 12, 18, 24):
            print(f"  epoch {ep:2d}/{epochs} | bc={bc_sum / steps_per_epoch:.4f} | "
                  f"kl={kl_sum / steps_per_epoch:.4f}", flush=True)

    policy.eval()
    model.save(str(out_path))
    print(f"Saved grapple-seeded checkpoint: {out_path}", flush=True)


if __name__ == "__main__":
    main()
