#!/usr/bin/env python3
"""
Isolated airborne pearl-grapple exam and self-play landing rates.

Hits use the sim player-box test (`pearl_player_hits`). Throw-tick intercept
error is measured after the look that launches the pearl.

    ./venv/bin/python3 examples/exam_grapple.py MODEL.zip [ARENAS]
"""
import sys

import torch
from stable_baselines3 import PPO

from arsenal_sim import IDLE, PEARL, PITCH_BINS, SWORD, YAW_BINS, ArsenalSim
from pearl_intercept import intercept
from train_arsenal import act

YAW_T = torch.tensor(YAW_BINS)
PITCH_T = torch.tensor(PITCH_BINS)


def _throw_look(sim, n, keys):
    yaw = sim.yaw[:n] + YAW_T[keys[:, 8]]
    pitch = (sim.pitch[:n] + PITCH_T[keys[:, 9]]).clamp(-90.0, 90.0)
    return yaw, pitch


def _lead(sim, n, yaw, pitch):
    rel = sim.pos[n:] - sim.pos[:n]
    return intercept(rel, sim.vel[:n], sim.on_ground[:n], sim.vel[n:],
                     sim.on_ground[n:], yaw, pitch)


def isolated(policy, n=300, hard=False, temperature=0.3, deterministic=False, ticks=90):
    sim = ArsenalSim(n)
    sim.reset(torch.ones(n, dtype=torch.bool), varied=False)
    sim.late[:] = 0.1
    heading = torch.rand(n) * 2 * torch.pi
    way = torch.stack([torch.cos(heading), torch.zeros(n), torch.sin(heading)], 1)
    side = torch.stack([-way[:, 2], torch.zeros(n), way[:, 0]], 1)
    if hard:
        flat = 4.0 + torch.rand(n) * 8.0
        high = 8.0 + torch.rand(n) * 14.0
        yaw_span, pitch0, strafe = 90.0, 20.0, 0.45
        vy = 0.15 + torch.rand(n) * 0.85
    else:
        flat = 3.0 + torch.rand(n) * 3.5
        high = 7.0 + torch.rand(n) * 5.0
        yaw_span, pitch0, strafe = 20.0, -20.0, 0.05
        vy = 0.2 + torch.rand(n) * 0.3
    sim.pos[:n] = 0.0
    sim.pos[n:] = way * flat[:, None]
    sim.pos[n:, 1] = high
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
    sim.hold(torch.arange(n), PEARL)
    sim.hold(torch.arange(n, 2 * n), SWORD)
    sim.history[:, :n], sim.history[:, n:] = sim.pos[:n], sim.pos[n:]
    sim.pearls[:] = 16

    hit = torch.zeros(n, dtype=torch.bool)
    threw = torch.zeros(n, dtype=torch.bool)
    throw_tick = torch.full((n,), float(ticks))
    yaw_e = torch.zeros(n)
    pitch_e = torch.zeros(n)
    lead_e = torch.zeros(n)
    look_up = torch.zeros(n, dtype=torch.bool)
    closest = torch.full((n,), 99.0)
    hits0 = sim.stats["pearl_player_hits"][:n].clone()

    for t in range(ticks):
        obs = sim.observation()
        keys = act(policy, obs[:n], deterministic=deterministic, temperature=temperature)
        theirs = torch.tensor(IDLE).repeat(n, 1)
        yaw, pitch = _throw_look(sim, n, keys)
        info = _lead(sim, n, yaw, pitch)
        pearls = sim.stats["pearl_throws"][:n].clone()
        sim.step(torch.cat([keys, theirs]))
        just = (~threw) & (sim.stats["pearl_throws"][:n] > pearls)
        throw_tick = torch.where(just, torch.full((n,), float(t + 1)), throw_tick)
        yaw_e = torch.where(just, info["yaw_err"].abs(), yaw_e)
        pitch_e = torch.where(just, info["pitch_err"].abs(), pitch_e)
        lead_e = torch.where(just, info["yaw_err"].abs() + info["pitch_err"].abs(), lead_e)
        look_up = look_up | (just & (pitch < -15.0))
        threw |= just
        flying = sim.pearl_on[:n]
        gap = (sim.pearl_pos[:n] - (sim.pos[n:] + torch.tensor([0.0, 0.9, 0.0]))).norm(dim=1)
        closest = torch.where(flying, torch.minimum(closest, gap), closest)
        hit |= sim.stats["pearl_player_hits"][:n] > hits0
        hits0 = sim.stats["pearl_player_hits"][:n].clone()
        if hit.all():
            break

    return {
        "hit": float(hit.float().mean()),
        "throw": float(threw.float().mean()),
        "tick": float(throw_tick[threw].mean()) if threw.any() else float(ticks),
        "yaw": float(yaw_e[threw].mean()) if threw.any() else 0.0,
        "pitch": float(pitch_e[threw].mean()) if threw.any() else 0.0,
        "lead": float(lead_e[threw].mean()) if threw.any() else 0.0,
        "look_up": float(look_up.float().mean()),
        "closest": float(closest.clamp(max=90).mean()),
    }


@torch.no_grad()
def selfplay_pearls(a, b, n=200, temperature=0.3):
    sim = ArsenalSim(n)
    sim.reset(torch.ones(n, dtype=torch.bool), varied=False)
    sim.late[:] = 0.1
    throws = hits = floors = 0
    yaw_sum = pitch_sum = 0.0
    look_up = high = 0
    high_yaw = high_pitch = 0.0
    pearl_hand = 0
    done_all = torch.zeros(n, dtype=torch.bool)
    hits0 = sim.stats["pearl_player_hits"][:n].clone()
    for _ in range(sim.max_ticks):
        obs = sim.observation()
        left = act(a, obs[:n], temperature=temperature)
        right = act(b, obs[n:], temperature=temperature)
        yaw, pitch = _throw_look(sim, n, left)
        info = _lead(sim, n, yaw, pitch)
        pearls = sim.stats["pearl_throws"][:n].clone()
        was_on = sim.pearl_on[:n].clone()
        slot = sim.slot[:n].clone()
        opp_y = sim.pos[n:, 1].clone()
        _, done, _ = sim.step(torch.cat([left, right]))
        just = sim.stats["pearl_throws"][:n] > pearls
        throws += int(just.sum())
        yaw_sum += float(info["yaw_err"].abs()[just].sum())
        pitch_sum += float(info["pitch_err"].abs()[just].sum())
        look_up += int((just & (pitch < -15.0)).sum())
        high_mask = just & (opp_y > 3.0)
        high += int(high_mask.sum())
        high_yaw += float(info["yaw_err"].abs()[high_mask].sum())
        high_pitch += float(info["pitch_err"].abs()[high_mask].sum())
        pearl_hand += int((high_mask & (slot == PEARL)).sum())
        landed = was_on & ~sim.pearl_on[:n]
        player = sim.stats["pearl_player_hits"][:n] > hits0
        hits0 = sim.stats["pearl_player_hits"][:n].clone()
        on_floor = landed & ~player & (sim.pos[:n, 1] <= 0.5)
        hits += int(player.sum())
        floors += int(on_floor.sum())
        done_all |= done
        if done_all.all():
            break
    throws = max(throws, 1)
    high = max(high, 1)
    return {
        "throws_per_fight": throws / n,
        "hit": hits / throws,
        "floor": floors / throws,
        "yaw": yaw_sum / throws,
        "pitch": pitch_sum / throws,
        "look_up": look_up / throws,
        "opp_high": high / throws,
        "high_yaw": high_yaw / high,
        "high_pitch": high_pitch / high,
        "pearl_hand": pearl_hand / high,
    }


def show(label, row):
    bits = " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items())
    print(f"{label}: {bits}", flush=True)


def main():
    torch.set_num_threads(3)
    torch.manual_seed(7)
    path = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    policy = PPO.load(path, device="cpu").policy
    for temp, det, name in ((0.3, False, "temp0.3"), (0.0, True, "argmax")):
        show(f"easy {name}", isolated(policy, n=n, hard=False, temperature=temp, deterministic=det))
        show(f"hard {name}", isolated(policy, n=n, hard=True, temperature=temp, deterministic=det))
    champ = PPO.load("pvprl_arsenal_before_fight_grapple.zip", device="cpu").policy
    show("selfplay vs champion temp0.3", selfplay_pearls(policy, champ, n=min(n, 200)))
    show("selfplay vs champion argmax", selfplay_pearls(policy, champ, n=min(max(n // 2, 80), 160),
                                                        temperature=0.0))


if __name__ == "__main__":
    main()
