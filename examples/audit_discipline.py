#!/usr/bin/env python3
"""
Audits real-duel potting discipline & golden-apple discipline (300 deterministic duels).

    ./venv/bin/python3 examples/audit_discipline.py MODEL.zip [OPP.zip]
"""
import sys
from pathlib import Path

import torch
from stable_baselines3 import PPO

import train_arsenal as T
from arsenal_sim import ArsenalSim


@torch.no_grad()
def audit(model_path: str, opp_path: str = "pvprl_arsenal_before_super_ppo.zip", arenas: int = 300):
    torch.set_num_threads(6)
    torch.manual_seed(11)
    pol = PPO.load(model_path, device="cpu").policy
    opp = PPO.load(opp_path, device="cpu").policy
    sim = ArsenalSim(arenas)
    sim.reset(torch.ones(arenas, dtype=torch.bool), varied=False)
    sim.late[:] = 0.1

    throws = []
    throw_pitches = []
    apple_events = []

    orig_splash = sim._splash

    def hook_splash(owners, at, direct):
        mine = owners < arenas
        if mine.any():
            m_own = owners[mine]
            str_me_b = sim.buff[m_own].clone()
            spd_me_b = sim.speed_buff[m_own].clone()
            str_op_b = sim.buff[m_own + arenas].clone()
            spd_op_b = sim.speed_buff[m_own + arenas].clone()
            kind = sim.brew_kind[m_own].clone()
            orig_splash(owners, at, direct)
            for i, r in enumerate(m_own.tolist()):
                k = int(kind[i])
                me_b = float(str_me_b[i] if k == 1 else spd_me_b[i])
                me_a = float(sim.buff[r] if k == 1 else sim.speed_buff[r])
                op_g = float((sim.buff[r + arenas] - str_op_b[i]) if k == 1
                             else (sim.speed_buff[r + arenas] - spd_op_b[i]))
                dist_o = float((sim.pos[r + arenas] - sim.pos[r]).norm())
                throws.append((k, dist_o, me_b, me_a, op_g))
        else:
            orig_splash(owners, at, direct)

    sim._splash = hook_splash
    done_all = torch.zeros(arenas, dtype=torch.bool)
    out = torch.zeros(arenas)
    had_both_ever = torch.zeros(arenas, dtype=torch.bool)

    for _ in range(sim.max_ticks):
        obs = sim.observation()
        prev_p = sim.potions[:arenas] + sim.speed_potions[:arenas]
        prev_a = sim.stats["apples_eaten"][:arenas].clone()
        p_b = sim.pitch[:arenas].clone()
        d_b = (sim.pos[arenas:] - sim.pos[:arenas]).norm(dim=1)
        hp_b, abs_b, food_b = sim.health[:arenas].clone(), sim.absorption[:arenas].clone(), sim.food[:arenas].clone()

        act_a = T.act(pol, obs[:arenas], deterministic=True)
        act_b = T.act(opp, obs[arenas:], deterministic=True)
        _, done, winner = sim.step(torch.cat([act_a, act_b]))

        now_p = sim.potions[:arenas] + sim.speed_potions[:arenas]
        for idx in torch.nonzero((now_p < prev_p) & ~done_all).flatten().tolist():
            throw_pitches.append((float(p_b[idx]), float(d_b[idx])))
        for idx in torch.nonzero((sim.stats["apples_eaten"][:arenas] > prev_a) & ~done_all).flatten().tolist():
            apple_events.append((float(hp_b[idx]), float(abs_b[idx]), float(food_b[idx]), float(d_b[idx])))

        had_both_ever |= (~done_all) & (sim.buff[:arenas] > 600) & (sim.speed_buff[:arenas] > 600)
        new = done & ~done_all
        out[new] = winner[new]
        done_all |= done
        if done_all.all():
            break

    w = float((out > 0).float().mean())
    l = float((out < 0).float().mean())
    print(f"=== Discipline Audit: {Path(model_path).name} vs {Path(opp_path).name} ({arenas} det duels) ===")
    print(f"  Win-Loss: {w:.0%}-{l:.0%} | Dual-buffed (Str+Spd) fights: {had_both_ever.float().mean():.0%}")
    if throws:
        n_t = len(throws)
        str_t = sum(1 for t in throws if t[0] == 1)
        spd_t = sum(1 for t in throws if t[0] == 2)
        gave_opp = sum(1 for t in throws if t[4] > 0)
        close_t = sum(1 for t in throws if t[1] < 6.0)
        wasted_t = sum(1 for t in throws if t[2] > 200)
        unbuffed = [t for t in throws if t[2] < 40]
        avg_dur = sum(t[3] for t in unbuffed) / max(1, len(unbuffed))
        full_dur = sum(1 for t in unbuffed if t[3] >= 1650)
        missed = sum(1 for t in unbuffed if t[3] <= t[2] + 50)
        avg_p = sum(p for p, _ in throw_pitches) / max(1, len(throw_pitches))
        avg_d = sum(d for _, d in throw_pitches) / max(1, len(throw_pitches))
        print(f"  POTIONS ({n_t} total: {str_t} Str, {spd_t} Spd):")
        print(f"    avg pitch {avg_p:+.1f} deg | avg opp dist {avg_d:.1f}b | close (<6b) {close_t/n_t:.1%}")
        print(f"    buffed OPPONENT: {gave_opp}/{n_t} ({gave_opp/n_t:.1%}) | wasted (>200t): {wasted_t}/{n_t} ({wasted_t/n_t:.1%})")
        print(f"    unbuffed avg dur: {avg_dur:.0f}/1800 ({avg_dur/1800:.0%}) | >=1650t: {full_dur/max(1,len(unbuffed)):.0%} | missed: {missed}")
    else:
        print("  POTIONS: 0 thrown")
    if apple_events:
        n_a = len(apple_events)
        wasted_a = sum(1 for hp, ab, fd, _ in apple_events if hp >= 18.0 and fd >= 14.0)
        super_w = sum(1 for hp, ab, fd, _ in apple_events if hp >= 18.0 and ab >= 1.5 and fd >= 14.0)
        avg_hp = sum(hp for hp, _, _, _ in apple_events) / n_a
        avg_fd = sum(fd for _, _, fd, _ in apple_events) / n_a
        print(f"  GOLDEN APPLES ({n_a} eaten = {n_a/arenas:.2f}/fight): avg HP {avg_hp:.1f}/20, avg food {avg_fd:.1f}/24")
        print(f"    wasted (HP>=18 & food>=14): {wasted_a}/{n_a} ({wasted_a/n_a:.1%}) | super-wasted (+abs>=1.5): {super_w}/{n_a} ({super_w/n_a:.1%})")
    else:
        print("  GOLDEN APPLES: 0 eaten")


if __name__ == "__main__":
    audit(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "pvprl_arsenal_before_super_ppo.zip")
