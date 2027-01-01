#!/usr/bin/env python3
"""
Disjoint KL-anchored potting seeding for pvprl_arsenal_gm3.

Teaches the policy clean, high-duration self-potting without corrupting any buffed combat:
  1. Only pot when Strength II or Speed II is missing (<40 ticks).
  2. If opponent is close (<9 blocks), disengage to safe distance (>=9 blocks) FIRST.
  3. Slow down on the ground, look straight down (+89 deg), splash Strength II & Speed II
     directly at feet for maximum (~1800 tick) duration, stow the borrowed slot, and fight.
  4. Never splash near the opponent or waste potions when already buffed.

    ./venv/bin/python3 examples/seed_potting.py BASE.zip OUT.zip
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from stable_baselines3 import PPO

import train_arsenal as T
from arsenal_sim import (ACTION_DIMS, IDLE, PEARL, PITCH_BINS, POTION, SPEAR, SWORD, WIND,
                         YAW_BINS, ArsenalSim, aim_error)

YAW_T = torch.tensor(YAW_BINS)
PITCH_T = torch.tensor(PITCH_BINS)


def nearest_bin(bins: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    return (bins[None] - delta[:, None]).abs().argmin(1)


def collect_potting_demos(n=1200):
    """
    Two clean scenarios:
      - Safe start (55%): 10..24 blocks from opponent, unbuffed (start of fight / after retreat).
        Immediately stops moving, snaps pitch straight down (+89 deg), pots Strength II + Speed II
        at feet (1800/1800 ticks!), and stows the borrowed slot.
      - Close post-totem (45%): 2..7 blocks from opponent, unbuffed (just popped totem!).
        Turns/sprints away (or backpedals + lunges/pearls away) to >=10 blocks FIRST, then
        stops, snaps pitch straight down (+89 deg), double-pots Strength II + Speed II, stows.
    """
    sim = ArsenalSim(n)
    sim.reset(torch.ones(n, dtype=torch.bool), varied=False)
    sim.late[:] = 0.0
    heading = torch.rand(n) * 2 * torch.pi
    way = torch.stack([torch.cos(heading), torch.zeros(n), torch.sin(heading)], 1)
    close_case = torch.rand(n) < 0.45
    dist_init = torch.where(close_case, 2.5 + torch.rand(n) * 4.5, 10.5 + torch.rand(n) * 14.0)
    sim.pos[:n] = 0.0
    sim.pos[n:] = way * dist_init[:, None]
    sim.vel[:] = 0.0
    sim.on_ground[:] = True
    facing = torch.rad2deg(torch.atan2(-way[:, 0], way[:, 2]))
    sim.yaw[:n] = facing + (torch.rand(n) - 0.5) * 40.0
    sim.yaw[n:] = facing + 180.0
    sim.pitch[:] = 0.0
    sim.health[:n] = torch.where(close_case, 8.0 + torch.rand(n) * 12.0, 20.0)
    sim.health[n:] = 20.0
    sim.totem[:n] = ~close_case
    # Mix both-missing (70%), only-speed-missing (20%), only-strength-missing (10%)
    u = torch.rand(n)
    sim.buff[:n] = torch.where(u < 0.20, 1200.0 + torch.rand(n) * 600.0, 0.0)
    sim.speed_buff[:n] = torch.where((u >= 0.20) & (u < 0.30), 1200.0 + torch.rand(n) * 600.0, 0.0)
    sim.buff[n:], sim.speed_buff[n:] = 0.0, 0.0
    sim.hold(torch.arange(n), torch.randint(0, 5, (n,)))
    sim.history[:, :n], sim.history[:, n:] = sim.pos[:n], sim.pos[n:]

    obs_buf, act_buf, alive_buf = [], [], []
    alive = torch.ones(n, dtype=torch.bool)
    done_both = torch.zeros(n, dtype=torch.bool)
    opp_got_buff = torch.zeros(n, dtype=torch.bool)
    disengaging = close_case.clone()

    for t in range(110):
        obs = sim.observation()[:n]
        keys = torch.tensor(IDLE).repeat(n, 1)
        # Opponent walks slowly in (half) or stands/approaches like real start of duel.
        theirs = torch.tensor(IDLE).repeat(n, 1)
        T.look_at(sim, torch.arange(n, 2 * n), theirs, most=30.0)
        rel_o = sim.pos[:n] - sim.pos[n:]
        flat_o = torch.sqrt(rel_o[:, 0] ** 2 + rel_o[:, 2] ** 2)
        theirs[:, 0] = torch.where(flat_o > 11.0, 2, 1)
        theirs[:, 4] = SWORD + 1

        rel = sim.pos[n:] - sim.pos[:n]
        flat = torch.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2)
        # Hysteresis: if we were too close, retreat until flat >= 10.5; if safe, stay potting if >= 8.0.
        disengaging = (disengaging & (flat < 10.5)) | (~disengaging & (flat < 7.5))

        need_str = (sim.buff[:n] < 40.0) & (sim.potions[:n] > 0)
        need_spd = (sim.speed_buff[:n] < 40.0) & (sim.speed_potions[:n] > 0)
        want_pot = (need_str | need_spd) & ~done_both

        # Phase A: Disengage to safe distance (turn away, sprint + spear lunge if food >= 7).
        retreat = alive & want_pot & disengaging
        if retreat.any():
            # If we have a borrowed slot out, stow it while running.
            has_borrowed = sim.fetched[:n] >= 0
            keys[retreat, 5] = torch.where(has_borrowed[retreat], 1, 0)
            y_away, _ = aim_error(-rel[retreat], sim.yaw[:n][retreat], sim.pitch[:n][retreat])
            keys[retreat, 8] = nearest_bin(YAW_T, y_away.clamp(-90, 90))
            keys[retreat, 9] = nearest_bin(PITCH_T, -5.0 - sim.pitch[:n][retreat])
            keys[retreat, 0] = 2        # forward (away from opponent!)
            keys[retreat, 3] = 1        # sprint
            # Jump-sprint or spear lunge when facing away to rapidly create >10b gap!
            facing_away = y_away.abs() < 25.0
            can_lunge = (sim.food[:n][retreat] >= 10.0) & facing_away & (sim.ticker[:n][retreat] >= 20.0)
            keys[retreat, 4] = torch.where(can_lunge, SPEAR + 1, 0)
            keys[retreat, 6] = (can_lunge & (sim.slot[:n][retreat] == SPEAR)).long()
            keys[retreat, 2] = (facing_away & ~can_lunge).long()

        # Phase B: Safe distance (>=8b) -> slow/stop on ground, snap straight down (+89.5 deg),
        # fetch -> throw -> stow for Strength II, then Speed II!
        potting = alive & want_pot & ~disengaging
        if potting.any():
            # Stop horizontal drift so the splash lands dead-center on hitbox (1800/1800 ticks!)
            keys[potting, 0] = 1
            keys[potting, 1] = 1
            keys[potting, 2] = 0
            keys[potting, 3] = 0
            borrowed = sim.fetched[:n] >= 0
            full = sim.full[:n]
            busy = sim.busy[:n] > 0
            in_air_brew = sim.brew_on[:n]

            # Decide swap key: stow if empty OR wrong potion; fetch str (1) then spd (2).
            need_stow = borrowed & (~full | ((sim.borrowed[:n] == 1) & ~need_str)
                                    | ((sim.borrowed[:n] == 2) & ~need_spd))
            can_swap = ~busy & ~in_air_brew
            fetch_str = can_swap & ~borrowed & need_str
            fetch_spd = can_swap & ~borrowed & ~need_str & need_spd
            stow_now = can_swap & need_stow
            swap_cmd = torch.where(stow_now, 1, torch.where(fetch_str, 1, torch.where(fetch_spd, 2, 0)))
            keys[potting, 5] = swap_cmd[potting]

            # Make sure selected slot is the borrowed potion slot while holding a full bottle.
            hold_pot = borrowed & full
            need_sel = hold_pot & (sim.sel[:n] != sim.fetched[:n])
            keys[potting, 4] = torch.where(need_sel[potting], sim.fetched[:n][potting] + 1, 0)

            # Snap pitch straight down (+89.5 deg) so bottle hits feet in 3 ticks for 1800/1800 duration!
            p_down = nearest_bin(PITCH_T, 89.5 - sim.pitch[:n])
            keys[potting, 9] = p_down[potting]
            ready_throw = (hold_pot & (sim.slot[:n] == POTION) & ~busy & ~in_air_brew
                           & sim.on_ground[:n] & (sim.pitch[:n] >= 84.0)
                           & (sim.vel[:n, [0, 2]].norm(dim=1) < 0.25))
            keys[potting, 7] = ready_throw[potting].long()

        # Final stow step after both buffs are active.
        stowing_last = alive & ~want_pot & (sim.fetched[:n] >= 0)
        if stowing_last.any():
            keys[stowing_last, 5] = torch.where(sim.busy[:n][stowing_last] <= 0, 1, 0)

        rec = alive & (retreat | potting | stowing_last)
        obs_buf.append(obs.clone())
        act_buf.append(keys.clone())
        alive_buf.append(rec.clone())

        _, done, _ = sim.step(torch.cat([keys, theirs]))
        opp_got_buff |= (sim.buff[n:] > 0) | (sim.speed_buff[n:] > 0)
        done_both |= ((sim.buff[:n] >= 1650.0) & (sim.speed_buff[:n] >= 1650.0)
                      & (sim.fetched[:n] < 0) & ~opp_got_buff)
        alive &= ~done & ~done_both
        if not alive.any():
            break

    keep = done_both & ~opp_got_buff
    obs_all = torch.stack(obs_buf, 0)[:, keep]
    act_all = torch.stack(act_buf, 0)[:, keep]
    msk_all = torch.stack(alive_buf, 0)[:, keep]
    print(f"  POTTING demos: {int(keep.sum())}/{n} clean 1650+ dual-buffed (0 opp buff), "
          f"{int(msk_all.sum())} samples", flush=True)
    return obs_all[msk_all], act_all[msk_all]


@torch.no_grad()
def collect_buffed_combat_anchor(base_policy, league_policies, n=512, ticks=260):
    """
    Real gm3 combat states where the bot is ALREADY buffed (both Strength II & Speed II active,
    slot cleanly stowed) so KL anchor preserves 100% of gm3's combat lethality, breach/reach
    swaps, shield blocks, golden apples, and lunges — with ZERO conflict against potting!
    """
    sim = ArsenalSim(n)
    sim.reset(torch.ones(n, dtype=torch.bool), varied=True)
    sim.late[:] = 0.1
    # Start 85% of anchor arenas already dual-buffed so we collect rich pure-combat states.
    sim.buff[:n] = 100.0 + torch.rand(n) * 1700.0
    sim.speed_buff[:n] = 100.0 + torch.rand(n) * 1700.0
    sim.buff[n:] = 100.0 + torch.rand(n) * 1700.0
    sim.speed_buff[n:] = 100.0 + torch.rand(n) * 1700.0

    obs_list, logits_list = [], []
    opp_chunks = torch.arange(n).chunk(len(league_policies))
    for t in range(ticks):
        obs = sim.observation()
        mine = obs[:n]
        latent = base_policy.mlp_extractor.forward_actor(mine)
        logits = base_policy.action_net(latent)

        # Keep ONLY states where BOTH buffs are active (>40t) and no potion is out!
        # Also explicitly discourage random potion fetches while already buffed by anchoring those states.
        keep = (sim.buff[:n] >= 40.0) & (sim.speed_buff[:n] >= 40.0) & (sim.fetched[:n] < 0)
        if t % 2 == 0 and keep.any():
            # Suppress stray potion swaps when already buffed, AND stray apple switches when
            # already full health & full saturation!
            clean_logits = logits[keep].clone()
            swap_off = sum(ACTION_DIMS[:5])
            slot_off = sum(ACTION_DIMS[:4])
            clean_logits[:, swap_off + 1] = -8.0
            clean_logits[:, swap_off + 2] = -8.0
            full_hp_sat = (sim.health[:n][keep] >= 18.0) & (sim.food[:n][keep] >= 14.0)
            if full_hp_sat.any():
                # slot action index APPLE + 1 = 8
                clean_logits[full_hp_sat, slot_off + 8] = -8.0
            obs_list.append(mine[keep].clone())
            logits_list.append(clean_logits)

        act_a = T.act(base_policy, mine, deterministic=(t % 2 == 0))
        act_b = torch.zeros(n, len(ACTION_DIMS), dtype=torch.long)
        for pol, rows in zip(league_policies, opp_chunks):
            act_b[rows] = T.act(pol, obs[n:][rows], deterministic=(t % 2 == 0))
        _, done, _ = sim.step(torch.cat([act_a, act_b]))
        if done.any():
            sim.reset(done, varied=True)
            rows_d = torch.nonzero(done).flatten()
            sim.buff[rows_d] = 100.0 + torch.rand(len(rows_d)) * 1700.0
            sim.speed_buff[rows_d] = 100.0 + torch.rand(len(rows_d)) * 1700.0

    obs_t = torch.cat(obs_list, 0)
    log_t = torch.cat(logits_list, 0)
    print(f"  ANCHOR states: {len(obs_t)} clean buffed-combat samples", flush=True)
    return obs_t, log_t


def multi_ce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    head_weights = [1.2, 1.0, 1.1, 1.1, 1.5, 2.2, 1.2, 1.8, 1.3, 1.8]
    loss = 0.0
    for part, col, w in zip(torch.split(logits, ACTION_DIMS, dim=1), targets.unbind(1), head_weights):
        loss = loss + w * F.cross_entropy(part, col, label_smoothing=0.005)
    return loss / sum(head_weights)


def multi_kl(new_logits: torch.Tensor, ref_logits: torch.Tensor) -> torch.Tensor:
    kl = 0.0
    for p_new, p_ref in zip(torch.split(new_logits, ACTION_DIMS, dim=1),
                            torch.split(ref_logits, ACTION_DIMS, dim=1)):
        log_q = F.log_softmax(p_new, dim=-1)
        p = F.softmax(p_ref, dim=-1)
        log_p = F.log_softmax(p_ref, dim=-1)
        kl = kl + (p * (log_p - log_q)).sum(dim=-1).mean()
    return kl


def main():
    torch.set_num_threads(6)
    torch.manual_seed(42)
    base_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    print(f"Loading base model: {base_path}", flush=True)
    model = PPO.load(str(base_path), device="cpu")
    policy = model.policy

    league_paths = [Path(p) for p in ("pvprl_arsenal_gm3_saved_before_potting.zip",
                                      "pvprl_arsenal_exploiter7.zip",
                                      "pvprl_arsenal_gm2.zip",
                                      "pvprl_arsenal_before_super_ppo.zip") if Path(p).exists()]
    league = [PPO.load(str(p), device="cpu").policy.eval() for p in league_paths]

    print("Collecting clean disengage + double-potting demos...", flush=True)
    demo_obs, demo_act = collect_potting_demos(1400)
    print("Collecting buffed-combat KL-anchor states...", flush=True)
    anc_obs, anc_log = collect_buffed_combat_anchor(policy.eval(), league, n=512, ticks=260)

    policy.train()
    actor_params = list(policy.mlp_extractor.policy_net.parameters()) + list(policy.action_net.parameters())
    epochs = 22
    opt = torch.optim.AdamW(actor_params, lr=6e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    batch = 1024
    steps_per_epoch = max(len(demo_obs) // batch, 20)
    for ep in range(1, epochs + 1):
        d_perm = torch.randperm(len(demo_obs))
        a_perm = torch.randperm(len(anc_obs))
        bc_sum = kl_sum = 0.0
        for i in range(steps_per_epoch):
            d_start = (i * batch) % max(len(demo_obs) - batch, 1)
            a_start = (i * batch) % max(len(anc_obs) - batch, 1)
            di = d_perm[d_start : d_start + batch]
            ai = a_perm[a_start : a_start + batch]

            d_logits = policy.action_net(policy.mlp_extractor.forward_actor(demo_obs[di]))
            a_logits = policy.action_net(policy.mlp_extractor.forward_actor(anc_obs[ai]))
            loss_bc = multi_ce(d_logits, demo_act[di])
            loss_kl = multi_kl(a_logits, anc_log[ai])
            loss = loss_bc + 1.5 * loss_kl

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, 2.0)
            opt.step()
            bc_sum += float(loss_bc.detach())
            kl_sum += float(loss_kl.detach())
        sched.step()
        if ep in (1, 4, 8, 12, 16, 22):
            print(f"  epoch {ep:2d}/{epochs} | bc={bc_sum / steps_per_epoch:.4f} | "
                  f"kl={kl_sum / steps_per_epoch:.4f}", flush=True)

    policy.eval()
    model.save(str(out_path))
    print(f"Saved potting-seeded checkpoint: {out_path}", flush=True)


if __name__ == "__main__":
    main()
