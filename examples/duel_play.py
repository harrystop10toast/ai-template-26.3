#!/usr/bin/env python3
"""
Play the self-play duel policy in the real game against a named opponent.

    ./venv/bin/python3 examples/duel_play.py --opponent YourName

It never resets or changes the world; it only presses keys and turns the view.

To check it against the arena's sparring mob instead (this does reset the arena):

    ./venv/bin/python3 examples/duel_play.py --test 10
"""
import argparse
import json
from pathlib import Path

import torch
from stable_baselines3 import PPO
from websockets.sync.client import connect

from aim_net import Aimer
from duel_sim import COOLDOWN_TICKS, MAX_HEALTH, observe
from train_duel import act


class Duelist:
    """Turns the mod's observations into the same inputs the policy trained on."""

    def __init__(self, model: Path, aim_net: Path):
        self.policy = PPO.load(str(model), device="cpu").policy
        self.aimer = Aimer(str(aim_net))
        self.reset()

    def reset(self):
        self.previous = None
        self.since_hurt = self.since_hit = self.since_opp_swing = 100.0
        self.opp_was_swinging = False
        self.last = [1, 1, 0, 0, 0]
        self.aimer.reset()

    def message(self, obs: dict) -> dict:
        me, enemy = obs["self"], obs["enemy"]
        out = {"type": "action", "action": "NOOP", "ticks": 3, "keys": 0}
        if not enemy["present"] or enemy["health"] <= 0 or me["health"] <= 0:
            self.reset()
            return out

        def vec(d):
            return torch.tensor([[d["x"], d["y"], d["z"]]], dtype=torch.float32)

        rel, vel = vec(enemy["relPos"]), vec(me["vel"])
        if me["onGround"]:
            vel[:, 1] = 0.0
        opp_pos = vec(me["pos"]) + rel
        previous = self.previous or (opp_pos, me["health"], enemy["health"])
        opp_vel = opp_pos - previous[0]
        if opp_vel.norm() > 2.0:          # teleport or a different target
            opp_vel = torch.zeros(1, 3)
        self.since_hurt = 0.0 if me["health"] < previous[1] else self.since_hurt + 1
        self.since_hit = 0.0 if enemy["health"] < previous[2] else self.since_hit + 1
        self.previous = (opp_pos, me["health"], enemy["health"])
        started = enemy["swinging"] and not self.opp_was_swinging
        self.since_opp_swing = 0.0 if started else self.since_opp_swing + 1
        self.opp_was_swinging = enemy["swinging"]

        state = {
            "rel": rel, "vel": vel, "opp_vel": opp_vel,
            "yaw": torch.tensor([me["yaw"]]), "opp_yaw": torch.tensor([enemy["yaw"]]),
            "on_ground": torch.tensor([me["onGround"]]),
            "sprinting": torch.tensor([me["sprinting"]]),
            # The game reports charge without the half tick its damage formula adds.
            "charge": torch.tensor([min(1.0, me["attackStrength"] + 0.5 / COOLDOWN_TICKS)]),
            "health": torch.tensor([min(me["health"], MAX_HEALTH)]),
            "opp_health": torch.tensor([min(enemy["health"], MAX_HEALTH)]),
            "since_hurt": torch.tensor([self.since_hurt]),
            "since_hit": torch.tensor([self.since_hit]),
            "last": torch.tensor([self.last]),
            "opp_on_ground": torch.tensor([enemy["onGround"]]),
            "opp_sprinting": torch.tensor([enemy["sprinting"]]),
            "since_opp_swing": torch.tensor([self.since_opp_swing]),
        }
        forward, strafe, jump, sprint, attack = act(self.policy, observe(state))[0].tolist()
        self.last = [forward, strafe, jump, sprint, attack]
        out["keys"] = ((forward == 2) * 1 | (forward == 0) * 2 | (strafe == 2) * 4
                       | (strafe == 0) * 8 | jump * 16 | sprint * 32 | attack * 64)
        turn = self.aimer.turn(obs)
        if turn is not None:
            out["yaw"], out["pitch"] = turn
        return out


def next_observation(ws) -> dict:
    while True:
        message = json.loads(ws.recv(timeout=20))
        if message.get("type") == "observation":
            return message["data"]


def test(ws, duelist: Duelist, fights: int, max_ticks: int = 900):
    """Fights the arena's sparring mob and reports how it went."""
    totals = {"kills": 0, "hits": 0, "swings_in_air_or_fully_charged": 0, "crits": 0,
              "ticks": 0, "damage": 0.0}
    for fight in range(fights):
        ws.send(json.dumps({"type": "reset"}))
        duelist.reset()
        obs = next_observation(ws)
        for tick in range(max_ticks):
            message = duelist.message(obs)
            falling = not obs["self"]["onGround"] and obs["self"]["vel"]["y"] < 0
            charged = obs["self"]["attackStrength"] > 0.9
            swung = bool(message["keys"] & 64)
            ws.send(json.dumps(message))
            obs = next_observation(ws)
            dealt = obs["reward"].get("damageDealt", 0.0)
            totals["damage"] += dealt
            totals["hits"] += dealt > 0
            totals["crits"] += dealt > 0 and falling and charged and not obs["self"]["sprinting"]
            totals["swings_in_air_or_fully_charged"] += swung and (charged or falling)
            if obs["reward"].get("event") in ("KILL", "DEATH"):
                totals["kills"] += obs["reward"]["event"] == "KILL"
                break
        totals["ticks"] += tick + 1
        print(f"fight {fight + 1}: {obs['reward'].get('event') or 'time limit'} "
              f"in {tick + 1} ticks", flush=True)
    totals["hits_per_minute"] = round(totals["hits"] / totals["ticks"] * 1200, 1)
    totals["damage_per_minute"] = round(totals["damage"] / totals["ticks"] * 1200, 1)
    print(json.dumps(totals, indent=2))
    ws.send(json.dumps({"type": "action", "action": "NOOP", "keys": 0}))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--opponent", help="player name to fight")
    ap.add_argument("--setup", action="store_true",
                    help="first give both players the kit, heal them and turn off regeneration")
    ap.add_argument("--test", type=int, metavar="FIGHTS", help="fight the arena mob instead")
    ap.add_argument("--model", type=Path, default=Path("pvprl_duel_diamond_ppo.zip"))
    ap.add_argument("--aim-net", type=Path, default=Path("pvprl_turn_ppo.zip"))
    ap.add_argument("--url", default="ws://127.0.0.1:8765")
    args = ap.parse_args()
    if not args.opponent and not args.test:
        ap.error("pass --opponent NAME or --test FIGHTS")
    torch.set_num_threads(1)
    duelist = Duelist(args.model, args.aim_net)
    with connect(args.url) as ws:
        if args.test:
            test(ws, duelist, args.test)
            return
        ws.send(json.dumps({"type": "setTarget", "player": args.opponent}))
        if args.setup:
            ws.send(json.dumps({"type": "duelSetup", "player": args.opponent}))
        print(f"fighting {args.opponent}; Ctrl+C to stop")
        try:
            while True:
                message = json.loads(ws.recv(timeout=None))
                if message.get("type") == "observation":
                    ws.send(json.dumps(duelist.message(message["data"])))
        except KeyboardInterrupt:
            ws.send(json.dumps({"type": "action", "action": "NOOP", "keys": 0}))


if __name__ == "__main__":
    main()
