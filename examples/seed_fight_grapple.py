#!/usr/bin/env python3
"""
Seed full-fight pearl grapples into a 134-input policy.

A teacher aims with drag/gravity intercept only while collecting demonstrations.
The saved checkpoint is still a plain policy: live play does not call this file.

Demos come from fight-like states: varied resets, ping 1-4, pearl not always
already selected, and an opponent launched by knockback, wind, mace, or a
placed airborne start. A champion melee anchor keeps ordinary fighting.

    ./venv/bin/python3 examples/seed_fight_grapple.py SEED.zip OUT.zip [CHAMPION.zip]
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
from seed_grapple import collect_intercept_demos
from seed_skills import multi_ce, multi_kl, nearest_bin

YAW_T = torch.tensor(YAW_BINS)
PITCH_T = torch.tensor(PITCH_BINS)


def _seen_lead(sim, n, yaw, pitch):
    o = sim.other
    max_h = sim.history.shape[0] - 1
    seen = sim.history[sim.lag, o]
    older = sim.history[(sim.lag + 1).clamp(max=max_h), o]
    opp_vel = torch.where((sim.lag < max_h)[:, None], seen - older, sim.vel[o])
    rel = seen[:n] - sim.pos[:n]
    return intercept(rel, sim.vel[:n], sim.on_ground[:n], opp_vel[:n],
                     sim.on_ground[o][:n], yaw, pitch), rel


def _launch_airborne(sim, rows):
    """Knockback / wind / mace-like launch so the opponent is not only a placed start."""
    k = len(rows)
    if k == 0:
        return
    kind = torch.randint(0, 3, (k,))
    sim.on_ground[rows] = False
    sim.impulse_y[rows] = 0.0
    # 0: melee knockback pop, 1: wind-charge lift, 2: mace smash bounce
    vy = torch.where(kind == 0, 0.32 + torch.rand(k) * 0.28,
                     torch.where(kind == 1, 0.70 + torch.rand(k) * 0.55,
                                 0.45 + torch.rand(k) * 0.90))
    sim.vel[rows, 1] = vy
    sim.vel[rows, 0] += (torch.rand(k) - 0.5) * 0.55
    sim.vel[rows, 2] += (torch.rand(k) - 0.5) * 0.55
    sim.pos[rows, 1] = torch.maximum(sim.pos[rows, 1], 0.05 + torch.rand(k) * 0.4)


def _teacher_keys(sim, n, tp_hit):
    keys = torch.tensor(IDLE).repeat(n, 1)
    info, rel = _seen_lead(sim, n, sim.yaw[:n], sim.pitch[:n])
    y_dir, p_dir = aim_error(rel, sim.yaw[:n], sim.pitch[:n])
    aiming = ~tp_hit & ~sim.pearl_on[:n] & (sim.pos[n:, 1] > 3.0) & (sim.pearl_cd[:n] <= 0) & (sim.pearls[:n] > 0)
    in_flight = ~tp_hit & sim.pearl_on[:n]
    after_tp = tp_hit

    keys[aiming, 8] = nearest_bin(YAW_T, info["yaw_err"][aiming].clamp(-90, 90))
    keys[aiming, 9] = nearest_bin(PITCH_T, info["pitch_err"][aiming].clamp(-90, 90))
    keys[aiming, 4] = torch.where(sim.slot[:n][aiming] != PEARL, PEARL + 1, 0)
    aligned = ((info["yaw_err"].abs() < 3.5) & (info["pitch_err"].abs() < 3.5)
               & (sim.slot[:n] == PEARL) & (info["miss"] < 1.0))
    keys[aiming, 7] = aligned[aiming].long()

    keys[in_flight, 8] = nearest_bin(YAW_T, y_dir[in_flight].clamp(-90, 90))
    keys[in_flight, 9] = nearest_bin(PITCH_T, p_dir[in_flight].clamp(-90, 90))
    keys[in_flight, 4] = torch.where(sim.slot[:n][in_flight] != SWORD, SWORD + 1, 0)

    keys[after_tp, 8] = nearest_bin(YAW_T, y_dir[after_tp].clamp(-90, 90))
    keys[after_tp, 9] = nearest_bin(PITCH_T, p_dir[after_tp].clamp(-90, 90))
    keys[after_tp, 4] = torch.where(sim.slot[:n][after_tp] != SWORD, SWORD + 1, 0)
    reach = melee_in_reach(rel, view_vector(sim.yaw[:n], sim.pitch[:n]))
    keys[after_tp, 6] = reach[after_tp].long()
    rec = aiming | in_flight | after_tp
    return keys, rec


def collect_fight_demos(self_policy, opp_policy, n=360, ticks=220, launches=True):
    sim = ArsenalSim(n)
    sim.lag_low, sim.lag_high = 1, 5          # ping 1-4 ticks
    sim.reset(torch.ones(n, dtype=torch.bool), varied=True)
    sim.late[:] = 0.05 + torch.rand(sim.m) * 0.15
    # Pearl is not always already selected.
    hold = torch.randint(0, 6, (n,))
    sim.hold(torch.arange(n), hold)

    obs_buf, act_buf, alive_buf = [], [], []
    alive = torch.ones(n, dtype=torch.bool)
    tp_hit = torch.zeros(n, dtype=torch.bool)
    launched = torch.zeros(n, dtype=torch.bool)
    teacher_on = torch.zeros(n, dtype=torch.bool)
    hits0 = sim.stats["pearl_player_hits"][:n].clone()

    hits_kept = 0
    for t in range(ticks):
        # After a short melee, launch grounded opponents so grapples are met in fight context.
        if launches and t in (36, 72, 108, 144):
            grounded = alive & ~launched & sim.on_ground[n:] & (sim.health[n:] > 0)
            rows = torch.nonzero(grounded).flatten() + n
            _launch_airborne(sim, rows)
            launched[grounded] = True
        obs = sim.observation()
        mine = T.act(self_policy, obs[:n], temperature=0.3)
        theirs = T.act(opp_policy, obs[n:], temperature=0.3)
        high = alive & ~tp_hit & ((~sim.on_ground[n:]) | (sim.pos[n:, 1] > 3.0))
        teacher_on |= high
        keys, rec = _teacher_keys(sim, n, tp_hit)
        use = teacher_on & alive
        # Keep the learned fight keys. The teacher only supplies look, pearl slot, and throw.
        left = mine.clone()
        aiming = use & ~tp_hit & ~sim.pearl_on[:n]
        left[aiming, 4] = keys[aiming, 4]
        left[aiming, 7] = keys[aiming, 7]
        left[aiming, 8] = keys[aiming, 8]
        left[aiming, 9] = keys[aiming, 9]
        rec = aiming
        obs_buf.append(obs[:n].clone())
        act_buf.append(left.clone())
        alive_buf.append(rec.clone())

        _, done, _ = sim.step(torch.cat([left, theirs]))
        landed = sim.stats["pearl_player_hits"][:n] > hits0
        hits_kept += int((landed & alive).sum())
        tp_hit |= landed
        hits0 = sim.stats["pearl_player_hits"][:n].clone()
        if done.any():
            reset = done
            sim.reset(reset, varied=True)
            k = int(reset.sum())
            sim.late[:n][reset] = 0.05 + torch.rand(k) * 0.15
            sim.late[n:][reset] = 0.05 + torch.rand(k) * 0.15
            ids = torch.nonzero(reset).flatten()
            if len(ids):
                sim.hold(ids, torch.randint(0, 6, (len(ids),)))
            # Finished arenas stop contributing; the reset fight is a new episode.
            alive = alive & ~done
            teacher_on = teacher_on & ~done
            tp_hit = tp_hit & ~done
            launched = launched & ~done
            hits0 = sim.stats["pearl_player_hits"][:n].clone()
        if not alive.any() and t > 80:
            break

    keep_ticks = torch.stack(alive_buf, 0)
    if not keep_ticks.any():
        raise SystemExit("no fight-state grapple demonstrations")
    obs_all = torch.stack(obs_buf, 0)
    act_all = torch.stack(act_buf, 0)
    print(f"  FIGHT GRAPPLE demos: {hits_kept} player hits, "
          f"{int(keep_ticks.sum())} samples", flush=True)
    return obs_all[keep_ticks], act_all[keep_ticks]


def collect_placed_fight_demos(n=400, hard=False):
    """Airborne start, but from a fight reset: random slot, ping, and look."""
    sim = ArsenalSim(n)
    sim.lag_low, sim.lag_high = 1, 5
    sim.reset(torch.ones(n, dtype=torch.bool), varied=True)
    sim.late[:] = 0.05 + torch.rand(sim.m) * 0.15
    heading = torch.rand(n) * 2 * torch.pi
    way = torch.stack([torch.cos(heading), torch.zeros(n), torch.sin(heading)], 1)
    side = torch.stack([-way[:, 2], torch.zeros(n), way[:, 0]], 1)
    if hard:
        flat = 4.0 + torch.rand(n) * 9.0
        high = 7.0 + torch.rand(n) * 16.0
        yaw_span, strafe = 110.0, 0.50
        vy = 0.10 + torch.rand(n) * 0.90
    else:
        flat = 3.0 + torch.rand(n) * 6.0
        high = 6.0 + torch.rand(n) * 10.0
        yaw_span, strafe = 50.0, 0.20
        vy = 0.15 + torch.rand(n) * 0.55
    sim.pos[:n] = 0.0
    sim.pos[n:] = way * flat[:, None]
    sim.pos[n:, 1] = high
    sim.vel[:] = 0.0
    sim.vel[:n, 0] = (torch.rand(n) - 0.5) * 0.25
    sim.vel[:n, 2] = (torch.rand(n) - 0.5) * 0.25
    sim.vel[n:, 1] = vy
    sim.vel[n:] += side * ((torch.rand(n) - 0.5) * strafe)[:, None]
    sim.on_ground[:n] = torch.rand(n) < 0.55
    sim.on_ground[n:] = False
    facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
    sim.yaw[:n] = facing + (torch.rand(n) - 0.5) * yaw_span
    sim.yaw[n:] = facing + 180.0
    sim.pitch[:n] = (torch.rand(n) - 0.5) * 70.0
    sim.pitch[n:] = 10.0
    sim.hold(torch.arange(n), torch.randint(0, 6, (n,)))
    sim.hold(torch.arange(n, 2 * n), SWORD)
    sim.history[:, :n], sim.history[:, n:] = sim.pos[:n], sim.pos[n:]

    obs_buf, act_buf, alive_buf = [], [], []
    alive = torch.ones(n, dtype=torch.bool)
    tp_hit = torch.zeros(n, dtype=torch.bool)
    hits0 = sim.stats["pearl_player_hits"][:n].clone()
    for _ in range(70):
        obs = sim.observation()
        keys, rec = _teacher_keys(sim, n, tp_hit)
        theirs = torch.tensor(IDLE).repeat(n, 1)
        T.look_at(sim, torch.arange(n, 2 * n), theirs, most=25.0)
        if hard:
            theirs[:, 1] = torch.where((sim.age % 16) < 8, 0, 2)
        rec = rec & alive
        obs_buf.append(obs[:n].clone())
        act_buf.append(keys.clone())
        alive_buf.append(rec.clone())
        _, done, _ = sim.step(torch.cat([keys, theirs]))
        tp_hit |= sim.stats["pearl_player_hits"][:n] > hits0
        hits0 = sim.stats["pearl_player_hits"][:n].clone()
        alive &= ~done
        if not alive.any():
            break
    keep = tp_hit
    if not keep.any():
        raise SystemExit("no placed fight-like intercept demonstrations")
    obs_all = torch.stack(obs_buf, 0)[:, keep]
    act_all = torch.stack(act_buf, 0)[:, keep]
    msk = torch.stack(alive_buf, 0)[:, keep]
    tag = "HARDPLACE" if hard else "EASYPLACE"
    print(f"  {tag} demos: {int(tp_hit.sum())}/{n} player hits, {int(msk.sum())} samples",
          flush=True)
    return obs_all[msk], act_all[msk]


@torch.no_grad()
def collect_champion_anchor(champ, n=400, ticks=260):
    """Champion melee kept as a disjoint KL set so ordinary fighting is not cloned away."""
    sim = ArsenalSim(n)
    sim.reset(torch.ones(n, dtype=torch.bool), varied=True)
    sim.late[:] = 0.1
    obs_list, logits_list = [], []
    in_dim = champ.observation_space.shape[0]
    for t in range(ticks):
        obs = sim.observation()
        mine = obs[:n]
        sliced = mine[:, :in_dim] if mine.shape[1] > in_dim else mine
        logits = champ.action_net(champ.mlp_extractor.forward_actor(sliced))
        melee = (sim.pos[n:, 1] <= 3.0) & sim.on_ground[n:]
        if t % 2 == 0 and melee.any():
            obs_list.append(mine[melee].clone())
            logits_list.append(logits[melee].clone())
        left = T.act(champ, mine, temperature=0.3)
        right = T.act(champ, obs[n:], temperature=0.3)
        _, done, _ = sim.step(torch.cat([left, right]))
        if done.any():
            sim.reset(done, varied=True)
    obs_t = torch.cat(obs_list, 0)
    log_t = torch.cat(logits_list, 0)
    print(f"  CHAMPION melee anchor: {len(obs_t)} samples", flush=True)
    return obs_t, log_t


@torch.no_grad()
def collect_seed_melee(seed, opp, n=360, ticks=240):
    """Seed fight actions while the opponent is grounded. These keep melee look intact."""
    sim = ArsenalSim(n)
    sim.lag_low, sim.lag_high = 1, 5
    sim.reset(torch.ones(n, dtype=torch.bool), varied=True)
    sim.late[:] = 0.1
    obs_list, act_list, logits_list = [], [], []
    for t in range(ticks):
        obs = sim.observation()
        mine = obs[:n]
        logits = seed.action_net(seed.mlp_extractor.forward_actor(mine))
        keys = T.act(seed, mine, temperature=0.3)
        melee = (sim.pos[n:, 1] <= 3.0) & sim.on_ground[n:]
        if melee.any():
            obs_list.append(mine[melee].clone())
            act_list.append(keys[melee].clone())
            logits_list.append(logits[melee].clone())
        right = T.act(opp, obs[n:], temperature=0.3)
        _, done, _ = sim.step(torch.cat([keys, right]))
        if done.any():
            sim.reset(done, varied=True)
    obs_t = torch.cat(obs_list, 0)
    act_t = torch.cat(act_list, 0)
    log_t = torch.cat(logits_list, 0)
    print(f"  SEED melee: {len(obs_t)} samples", flush=True)
    return obs_t, act_t, log_t


@torch.no_grad()
def collect_seed_grapple_anchor(seed, n=240, ticks=90):
    """Isolated and airborne states: stay close to the seed that already looks up."""
    sim = ArsenalSim(n)
    sim.reset(torch.ones(n, dtype=torch.bool), varied=False)
    sim.late[:] = 0.1
    heading = torch.rand(n) * 2 * torch.pi
    way = torch.stack([torch.cos(heading), torch.zeros(n), torch.sin(heading)], 1)
    flat = 3.0 + torch.rand(n) * 8.0
    sim.pos[:n] = 0.0
    sim.pos[n:] = way * flat[:, None]
    sim.pos[n:, 1] = 7.0 + torch.rand(n) * 14.0
    sim.vel[n:, 1] = 0.15 + torch.rand(n) * 0.7
    sim.on_ground[:n], sim.on_ground[n:] = True, False
    facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
    sim.yaw[:n] = facing + (torch.rand(n) - 0.5) * 80.0
    sim.pitch[:n] = (torch.rand(n) - 0.5) * 40.0
    sim.hold(torch.arange(n), PEARL)
    sim.hold(torch.arange(n, 2 * n), SWORD)
    sim.history[:, :n], sim.history[:, n:] = sim.pos[:n], sim.pos[n:]
    obs_list, logits_list = [], []
    for _ in range(ticks):
        obs = sim.observation()
        mine = obs[:n]
        logits = seed.action_net(seed.mlp_extractor.forward_actor(mine))
        high = (~sim.on_ground[n:]) | (sim.pos[n:, 1] > 3.0)
        if high.any():
            obs_list.append(mine[high].clone())
            logits_list.append(logits[high].clone())
        left = T.act(seed, mine, temperature=0.3)
        theirs = torch.tensor(IDLE).repeat(n, 1)
        T.look_at(sim, torch.arange(n, 2 * n), theirs, most=20.0)
        _, done, _ = sim.step(torch.cat([left, theirs]))
        if done.any():
            break
    obs_t = torch.cat(obs_list, 0)
    log_t = torch.cat(logits_list, 0)
    print(f"  SEED grapple anchor: {len(obs_t)} samples", flush=True)
    return obs_t, log_t


def _pad_champ_logits(champ_logits, student_logits):
    """Champion has the same action heads; logits already match MultiDiscrete size."""
    return champ_logits


def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    seed_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    champ_path = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("pvprl_arsenal_before_fight_grapple.zip")
    print(f"Loading seed {seed_path} and champion {champ_path}", flush=True)
    model = PPO.load(str(seed_path), device="cpu")
    policy = model.policy
    champ = PPO.load(str(champ_path), device="cpu").policy.eval()
    seed_ref = PPO.load(str(seed_path), device="cpu").policy.eval()

    print("Collecting isolated intercept demonstrations...", flush=True)
    isolated = [collect_intercept_demos(900, hard=False),
                collect_intercept_demos(900, hard=True),
                collect_intercept_demos(900, exam_like=True),
                collect_intercept_demos(1000, high=True)]
    print("Collecting fight-like intercept demonstrations...", flush=True)
    fights = [collect_fight_demos(seed_ref, champ, n=320, ticks=200, launches=True),
              collect_fight_demos(seed_ref, seed_ref, n=240, ticks=180, launches=True),
              collect_placed_fight_demos(500, hard=False),
              collect_placed_fight_demos(500, hard=True)]

    demo_obs, demo_act = [], []
    for o, a in isolated:
        idx = torch.randint(0, len(o), (5500,))
        demo_obs.append(o[idx])
        demo_act.append(a[idx])
    for o, a in fights:
        take = min(len(o), 8000)
        idx = torch.randint(0, len(o), (take,))
        demo_obs.append(o[idx])
        demo_act.append(a[idx])
    demo_obs = torch.cat(demo_obs, 0)
    demo_act = torch.cat(demo_act, 0)
    print(f"  combined demos: {len(demo_obs)}", flush=True)

    print("Collecting anchors...", flush=True)
    anc_obs, anc_log = collect_champion_anchor(champ)
    melee_obs, melee_act, melee_log = collect_seed_melee(seed_ref, champ)
    seed_obs, seed_log = collect_seed_grapple_anchor(seed_ref)
    # Mix grounded seed melee into the BC set so look-up does not replace ordinary aim.
    melee_n = min(len(melee_obs), max(len(demo_obs) // 2, 8000))
    pick = torch.randint(0, len(melee_obs), (melee_n,))
    demo_obs = torch.cat([demo_obs, melee_obs[pick]], 0)
    demo_act = torch.cat([demo_act, melee_act[pick]], 0)
    print(f"  demos with melee mix: {len(demo_obs)}", flush=True)

    policy.train()
    actor_params = (list(policy.mlp_extractor.policy_net.parameters())
                    + list(policy.action_net.parameters()))
    epochs = 16
    opt = torch.optim.AdamW(actor_params, lr=2.5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=6.0e-5)

    batch = 1024
    steps_per_epoch = max(len(demo_obs) // batch, 1)
    for ep in range(1, epochs + 1):
        d_perm = torch.randperm(len(demo_obs))
        a_perm = torch.randperm(len(anc_obs))
        m_perm = torch.randperm(len(melee_obs))
        s_perm = torch.randperm(len(seed_obs))
        bc_sum = kl_sum = seed_sum = 0.0
        for i in range(steps_per_epoch):
            di = d_perm[i * batch:(i + 1) * batch]
            a_start = (i * batch) % max(len(anc_obs) - batch, 1)
            m_start = (i * batch) % max(len(melee_obs) - batch, 1)
            s_start = (i * batch) % max(len(seed_obs) - batch, 1)
            ai = a_perm[a_start:a_start + batch]
            mi = m_perm[m_start:m_start + batch]
            si = s_perm[s_start:s_start + batch]
            d_logits = policy.action_net(policy.mlp_extractor.forward_actor(demo_obs[di]))
            a_logits = policy.action_net(policy.mlp_extractor.forward_actor(anc_obs[ai]))
            m_logits = policy.action_net(policy.mlp_extractor.forward_actor(melee_obs[mi]))
            s_logits = policy.action_net(policy.mlp_extractor.forward_actor(seed_obs[si]))
            loss_bc = multi_ce(d_logits, demo_act[di])
            loss_kl = multi_kl(a_logits, anc_log[ai])
            loss_melee = multi_kl(m_logits, melee_log[mi])
            loss_seed = multi_kl(s_logits, seed_log[si])
            look_bc = 0.0
            for part, col in zip(torch.split(d_logits, ACTION_DIMS, dim=1)[-2:],
                                 demo_act[di][:, -2:].unbind(1)):
                look_bc = look_bc + torch.nn.functional.cross_entropy(part, col)
            # Keep seed melee and isolated look-up; only fight grapples should move.
            loss = (0.70 * loss_bc + 0.45 * look_bc + 0.55 * loss_kl
                    + 1.40 * loss_melee + 0.90 * loss_seed)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, 2.0)
            opt.step()
            bc_sum += float(loss_bc.detach())
            kl_sum += float(loss_melee.detach())
            seed_sum += float(loss_seed.detach())
        sched.step()
        if ep in (1, 4, 8, 12, 16):
            print(f"  epoch {ep:2d}/{epochs} | bc={bc_sum / steps_per_epoch:.4f} | "
                  f"melee={kl_sum / steps_per_epoch:.4f} | seed={seed_sum / steps_per_epoch:.4f}",
                  flush=True)

    policy.eval()
    model.save(str(out_path))
    print(f"Saved fight-grapple checkpoint: {out_path}", flush=True)


if __name__ == "__main__":
    main()
