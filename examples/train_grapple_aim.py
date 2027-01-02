#!/usr/bin/env python3
"""
Fits the grapple aim network from fights. Training only: live play never runs this file.

    Two copies of a policy fight. For each tick, the label is the throw that would have met the
opponent if the pearl left on the following tick, which is when the live client applies the
reply. The label is kept only if flying that throw along their real path touches their box.
The network sees only the delayed view a player has.

    ./venv/bin/python3 examples/train_grapple_aim.py CHAMPION.zip OUT.pt
"""
from __future__ import annotations

import argparse

import torch

from arsenal_sim import EYE, HALF, HEIGHT, ArsenalSim
from grapple import AimNet, Fighter, aim_inputs

HORIZON = 36
GRAVITY, DRAG, SPEED = 0.03, 0.99, 1.5


def launch_for(delta: torch.Tensor, ticks: torch.Tensor) -> torch.Tensor:
    """Initial pearl velocity that covers `delta` in `ticks` gravity-then-drag steps."""
    geom = DRAG * (1.0 - DRAG ** ticks) / (1.0 - DRAG)
    drop = GRAVITY * DRAG / (1.0 - DRAG) * (ticks - geom)
    v = delta / geom[..., None]
    v[..., 1] = (delta[..., 1] + drop) / geom
    return v


def segment_hits(start, step, lo, hi):
    """Does the segment start..start+step cross the box lo..hi?"""
    step = torch.where(step.abs() < 1e-6, 1e-6, step)
    a, b = (lo - start) / step, (hi - start) / step
    enter = torch.minimum(a, b).amax(-1)
    leave = torch.maximum(a, b).amin(-1)
    return (leave >= enter.clamp(min=0.0)) & (enter <= 1.0)


@torch.no_grad()
def labels(pos, states, valid):
    """
    pos: (T, M, 3) true positions. states: dict of (T, M, ...) taken before each tick.
    valid: (T, M) ticks that are not about to cross a reset or a teleport.
    """
    ticks, m = pos.shape[:2]
    other = torch.cat([torch.arange(m // 2, m), torch.arange(0, m // 2)])
    inputs, targets = [], []
    k = torch.arange(1, HORIZON + 1, dtype=torch.float32)
    spawn_up = torch.tensor([0.0, EYE - 0.1, 0.0])
    body = torch.tensor([0.0, 0.9, 0.0])
    lo, hi = torch.tensor([-HALF, 0.0, -HALF]), torch.tensor([HALF, HEIGHT, HALF])
    # The reply is chosen from the view at tick t and the pearl leaves at tick t+1.
    for t in range(ticks - HORIZON - 1):
        rows = torch.nonzero(valid[t] & valid[t + 1]).flatten()
        if len(rows) == 0:
            continue
        spawn = pos[t + 1, rows] + spawn_up
        future = pos[t + 2:t + HORIZON + 2][:, other[rows]].transpose(0, 1)      # (R, H, 3)
        ok = valid[t + 1:t + HORIZON + 1][:, other[rows]].transpose(0, 1).cumprod(1).bool()
        vel = states["vel"][t + 1, rows]
        carried = vel.clone()
        carried[:, 1] = torch.where(states["on_ground"][t + 1, rows], 0.0, vel[:, 1])
        need = launch_for(future + body - spawn[:, None], k.expand(len(rows), -1)) - carried[:, None]
        speed = need.norm(dim=2)
        reach = (speed <= SPEED) & ok
        found = reach.any(1)
        first = reach.float().argmax(1)
        rows, spawn, future, ok = rows[found], spawn[found], future[found], ok[found]
        speed, first = speed[found], first[found]
        # The meeting time falls between two ticks: solve for where full speed exactly arrives.
        at = torch.arange(len(rows))
        before = (first - 1).clamp(min=0)
        s0, s1 = speed[at, before], speed[at, first]
        frac = torch.where(first > 0, ((s0 - SPEED) / (s0 - s1).clamp(min=1e-6)).clamp(0.0, 1.0), 1.0)
        where = future[at, before] + (future[at, first] - future[at, before]) * frac[:, None]
        when = before.float() + 1.0 + torch.where(first > 0, frac, 0.0)
        aim = launch_for(where + body - spawn, when) - carried[found]
        aim = aim / aim.norm(dim=1, keepdim=True).clamp(min=1e-6)
        # Fly it at full speed along the real path and keep it only if it touches them.
        p, v = spawn.clone(), aim * SPEED + carried[found]
        hit = torch.zeros(len(rows), dtype=torch.bool)
        live = torch.ones(len(rows), dtype=torch.bool)
        for step in range(HORIZON):
            v = v.clone()
            v[:, 1] -= GRAVITY
            v = v * DRAG
            target = future[:, step]
            margin = min(0.3, max(0.0, (step - 1) / 20.0))     # as ArsenalSim grows it with age
            hit |= live & ok[:, step] & segment_hits(p, v, target + lo - margin,
                                                     target + hi + margin)
            p = p + v
            live &= (p[:, 1] > 0.0) & ~hit
        rows, aim = rows[hit], aim[hit]
        x, yaw, pitch = aim_inputs({name: value[t, rows] for name, value in states.items()})
        want_yaw = torch.rad2deg(torch.atan2(-aim[:, 0], aim[:, 2]))
        want_pitch = -torch.rad2deg(torch.asin(aim[:, 1].clamp(-1.0, 1.0)))
        off = torch.stack([(want_yaw - yaw + 180.0) % 360.0 - 180.0, want_pitch - pitch], 1)
        keep = off[:, 0].abs() < 80.0
        inputs.append(x[keep])
        targets.append(off[keep])
    return torch.cat(inputs), torch.cat(targets)


@torch.no_grad()
def collect(fighter, arenas, ticks, temperature):
    sim = ArsenalSim(arenas)
    sim.lag_low, sim.lag_high = 1, 4     # the live game shows the opponent about 2 ticks late
    sim.reset(torch.ones(arenas, dtype=torch.bool), varied=True)
    sim.late[:] = torch.rand(sim.m) * 0.2
    everyone = torch.arange(sim.m)
    pos, states, valid = [], {}, []
    for _ in range(ticks):
        obs = sim.observation()
        for name, value in sim.aim_state(everyone).items():
            states.setdefault(name, []).append(value.clone())
        pos.append(sim.pos.clone())
        keys, _ = fighter.act(obs, temperature)
        before = sim.pos.clone()
        _, done, _ = sim.step(keys)
        jumped = (sim.pos - before).norm(dim=1) > 4.0
        over = torch.cat([done, done])
        valid.append(~jumped & ~over)
        if done.any():
            sim.reset(done, varied=True)
    return labels(torch.stack(pos), {k: torch.stack(v) for k, v in states.items()},
                  torch.stack(valid))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("champion")
    ap.add_argument("out")
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()
    torch.set_num_threads(6)
    torch.manual_seed(1)
    fighter = Fighter.load(args.champion)
    xs, ys = [], []
    for r in range(args.rounds):
        x, y = collect(fighter, 768, 300, 0.3 if r % 2 == 0 else 1.0)
        xs.append(x)
        ys.append(y)
        print(f"round {r + 1}/{args.rounds}: {len(x)} labelled throws", flush=True)
    x, y = torch.cat(xs), torch.cat(ys)
    order = torch.randperm(len(x))
    x, y = x[order], y[order]
    held = min(100_000, len(x) // 10)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    test_x, test_y = x[:held].to(device), y[:held].to(device)
    x, y = x[held:].to(device), y[held:].to(device)
    torch.manual_seed(2)
    net = AimNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-5)
    batch = 4096
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=4e-3, total_steps=args.epochs * (len(x) // batch))
    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(len(x), device=device)
        for i in range(len(x) // batch):
            rows = perm[i * batch:(i + 1) * batch]
            loss = torch.nn.functional.smooth_l1_loss(net(x[rows]), y[rows], beta=2.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if epoch % 5 == 0 or epoch == 1:
            with torch.no_grad():
                error = (net(test_x) - test_y).abs()
            print(f"epoch {epoch}: held-out median yaw/pitch error "
                  f"{error[:, 0].median():.2f}/{error[:, 1].median():.2f} deg, mean "
                  f"{error[:, 0].mean():.2f}/{error[:, 1].mean():.2f}", flush=True)
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, args.out)
    print(f"saved {args.out} from {len(x)} throws", flush=True)


if __name__ == "__main__":
    main()
