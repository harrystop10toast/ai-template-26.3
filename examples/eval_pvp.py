#!/usr/bin/env python3
"""
Play a trained sword policy in the running game and report how well it aims and fights.

    ./venv/bin/python3 examples/eval_pvp.py --model pvprl_sword_only_strafe_ppo.zip --episodes 10
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

from train_ppo import make_vec_env, mask_look_actions

EYE_HEIGHT = 1.62
HALF_WIDTH = 0.3
TARGET_HEIGHT = 1.95


def on_hitbox(raw: dict) -> bool:
    """True when the view ray crosses the target's hitbox (villager/zombie/player sized)."""
    enemy, me = raw["enemy"], raw["self"]
    rel = enemy["relPos"]
    flat = math.hypot(rel["x"], rel["z"])
    if abs(enemy["yawDiff"]) > math.degrees(math.atan2(HALF_WIDTH, flat)):
        return False
    height_at_target = EYE_HEIGHT - flat * math.tan(math.radians(me["pitch"]))
    return rel["y"] <= height_at_target <= rel["y"] + TARGET_HEIGHT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="pvprl_sword_only_strafe_ppo.zip")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--url", default="ws://127.0.0.1:8765")
    ap.add_argument("--aim-net")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--json", type=Path, help="also write the summary to this file")
    args = ap.parse_args()

    env = make_vec_env(args.url, False, False, strafe_only=True, aim_net=args.aim_net)
    env = VecNormalize.load(str(Path(args.model).with_suffix(".vecnormalize.pkl")), env.venv)
    env.training = False
    env.norm_reward = False
    model = PPO.load(args.model, env=env)
    if args.aim_net:
        mask_look_actions(model)

    yaw_err, pitch_err, on_box, in_reach, lengths = [], [], [], [], []
    kills = deaths = hits = crits = 0
    dealt = taken = 0.0
    started = time.time()
    for episode in range(args.episodes):
        obs = env.reset()
        for step in range(args.max_steps):
            action, _ = model.predict(obs, deterministic=args.deterministic)
            obs, _, done, infos = env.step(action)
            raw = infos[0]["raw"]
            reward, enemy = raw["reward"], raw["enemy"]
            dealt += reward.get("damageDealt", 0.0)
            taken += reward.get("damageTaken", 0.0)
            hits += reward.get("damageDealt", 0.0) > 0
            if enemy["present"] and enemy["health"] > 0:
                yaw_err.append(abs(enemy["yawDiff"]))
                pitch_err.append(abs(enemy["pitchDiff"]))
                on_box.append(on_hitbox(raw))
                in_reach.append(enemy["distance"] <= 3.0)
            if done[0]:
                break
        event = infos[0].get("event")
        kills += event == "KILL"
        deaths += event == "DEATH"
        lengths.append(step + 1)
        crits += infos[0]["critical_window_attack_count"]
        print(f"episode {episode + 1}: {event or 'time limit'} in {step + 1} ticks", flush=True)
    env.close()

    on_box, in_reach = np.array(on_box), np.array(in_reach)
    ticks = sum(lengths)
    summary = {
        "model": args.model,
        "aim_net": args.aim_net,
        "critical_window_attacks": int(crits),
        "episodes": args.episodes,
        "kills": int(kills),
        "deaths": int(deaths),
        "mean_episode_ticks": float(np.mean(lengths)),
        "median_yaw_error_deg": float(np.median(yaw_err)),
        "median_pitch_error_deg": float(np.median(pitch_err)),
        "crosshair_on_target": float(on_box.mean()),
        "crosshair_on_target_in_reach": float(on_box[in_reach].mean()) if in_reach.any() else 0.0,
        "hits_per_minute": float(hits / ticks * 1200),
        "damage_dealt_per_minute": float(dealt / ticks * 1200),
        "damage_taken_per_minute": float(taken / ticks * 1200),
        "ticks_per_second": float(ticks / (time.time() - started)),
    }
    print(json.dumps(summary, indent=2))
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
