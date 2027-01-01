#!/usr/bin/env python3
"""
Play the spear / mace policy in the real game against a named opponent.

    ./venv/bin/python3 examples/arsenal_play.py --opponent YourName --setup

--setup clears both inventories and gives both players the same kit. Fight on open, flat
ground: the policy does not see blocks.
"""
import argparse
import json
from pathlib import Path

import torch
from stable_baselines3 import PPO
from websockets.sync.client import connect

from arsenal_sim import (DELAY, IDLE, PITCH_BINS, USE_APPLE, USE_NONE, USE_SHIELD,
                         USE_SPEAR, YAW_BINS, observe)
from train_arsenal import act

HELD_SLOTS = {"minecraft:netherite_spear": 0, "minecraft:netherite_sword": 1,
              "minecraft:netherite_axe": 2, "minecraft:mace#density": 3,
              "minecraft:mace#breach": 4, "minecraft:wind_charge": 5,
              "minecraft:ender_pearl": 6, "minecraft:golden_apple": 7,
              "minecraft:shield": 8, "minecraft:splash_potion#strength": 9,
              "minecraft:splash_potion#speed": 9, "": 9}
USING = {"minecraft:shield": USE_SHIELD, "minecraft:golden_apple": USE_APPLE,
         "minecraft:netherite_spear": USE_SPEAR}


class Fighter:
    """Turns the mod's observations into the same inputs the policy trained on."""

    def __init__(self, model: Path, sample: bool = False, temp: float = 0.3):
        self.temp = 1.0 if sample else temp
        self.policy = PPO.load(str(model), device="cpu").policy
        self.reset()

    def reset(self):
        self.previous = None
        self.since_hurt = self.since_hit = self.since_opp_swing = 100.0
        self.opp_was_swinging = False
        self.last = list(IDLE)
        self.ground = None
        self.potions = (0, 0)
        self.brewing = 0
        self.brewing_speed = False
        self.slot = 1
        self.borrowed = 0
        # 1-to-1 tactical trackers matching arsenal_sim.py (no Java mod changes needed):
        self.use_cd = 0.0
        self.prev_counts = None
        self.prev_use_kind = USE_NONE
        self.opp_fall = 0.0
        self.prev_opp_height = 0.0
        self.opp_shield_cd = 0.0
        self.prev_opp_use_kind = USE_NONE
        self.opp_shield_ticks = 0.0
        self.last_tick = None

    def message(self, obs: dict) -> dict:
        me, enemy = obs["self"], obs["enemy"]
        out = {"type": "action", "action": "NOOP", "ticks": 3, "keys": 0, "slot": -1}
        if not enemy["present"] or enemy["health"] <= 0 or me["health"] <= 0:
            self.reset()
            return out
        kit, theirs = me["kit"], enemy["kit"]

        def vec(d):
            return torch.tensor([[d["x"], d["y"], d["z"]]], dtype=torch.float32)

        def one(value):
            return torch.tensor([value])

        rel, vel, pos = vec(enemy["relPos"]), vec(me["vel"]), vec(me["pos"])
        tick = obs.get("tick")
        dt = 1.0
        if tick is not None and self.last_tick is not None:
            dt = float(max(1, min(5, int(tick) - int(self.last_tick))))
        if tick is not None:
            self.last_tick = tick
        if me["onGround"]:
            vel[:, 1] = -0.0784           # as in training: gravity's pull between ticks
            self.ground = me["pos"]["y"]
        ground = self.ground if self.ground is not None else me["pos"]["y"]
        opp_pos = pos + rel
        # The client is not told reliably that another player stands, so it is worked out from
        # their height above the ground (the arena is flat).
        opp_height = max(0.0, me["pos"]["y"] + enemy["relPos"]["y"] - ground)
        opp_on_ground = bool(enemy["onGround"]) or opp_height < 0.02
        health = me["health"] + me["absorption"]
        opp_health = enemy["health"] + theirs["absorption"]
        previous = self.previous or (opp_pos, health, opp_health)
        opp_vel = (opp_pos - previous[0]) / dt
        if opp_vel.norm() > 6.0:          # a pearl teleport, not movement
            opp_vel = torch.zeros(1, 3)
        self.since_hurt = 0.0 if health < previous[1] else self.since_hurt + dt
        self.since_hit = 0.0 if opp_health < previous[2] else self.since_hit + dt
        self.previous = (opp_pos, health, opp_health)
        started = enemy["swinging"] and not self.opp_was_swinging
        self.since_opp_swing = 0.0 if started else self.since_opp_swing + dt
        self.opp_was_swinging = enemy["swinging"]

        selected = me["selectedSlot"]
        counts, hotbar = kit["counts"], kit["hotbar"]
        # The borrowed slot holds a bottle, or nothing once it has been thrown.
        fetched = next((i for i, item in enumerate(hotbar)
                        if item.startswith("minecraft:splash_potion")
                        or (not item and self.borrowed)), -1)
        content = hotbar[fetched] if fetched >= 0 else ""
        borrowed = 1 if content.endswith("strength") else 2 if content.endswith("speed") else 0
        full = borrowed > 0
        if fetched >= 0 and not full:
            borrowed = self.borrowed
        self.borrowed = borrowed
        slot = 9 if selected == fetched else selected          # item in hand, as in training
        def lasting(name):
            return max([e["duration"] for e in me["effects"] if name in str(e["id"])], default=0)

        buff, speed_buff = lasting("strength"), lasting("speed")
        food = me["food"] + me["saturation"] if me["food"] >= 7 else me["food"]
        # A thrown potion is in the air for a few ticks; in training the bot can see that.
        potions = (kit["potions"], kit["speedPotions"])
        thrown = [now < before for now, before in zip(potions, self.potions)]
        if any(thrown):
            self.brewing, self.brewing_speed = 4, thrown[1]
        else:
            self.brewing -= dt
        self.potions = potions

        # Track own 4-tick right-click lockout (use_cd) 1-to-1 with arsenal_sim._use().
        cur_use_kind = USING.get(kit["using"], USE_NONE)
        cur_opp_use_kind = USING.get(theirs["using"], USE_NONE)
        cur_counts = (counts[5] if "wind" in hotbar[5] else 0,
                      counts[6] if "pearl" in hotbar[6] else 0)
        used_item = (any(thrown)
                     or (self.prev_counts is not None and any(c < p for c, p in zip(cur_counts, self.prev_counts)))
                     or (cur_use_kind != USE_NONE and self.prev_use_kind == USE_NONE))
        self.use_cd = 4.0 if used_item else max(0.0, self.use_cd - dt)
        self.prev_counts = cur_counts
        self.prev_use_kind = cur_use_kind

        # Track opponent fall distance while airborne (opp_fall).
        if opp_on_ground or opp_vel[0, 1].item() > 0.35 or (opp_pos - previous[0]).norm().item() > 6.0:
            self.opp_fall = 0.0
        elif opp_height < self.prev_opp_height:
            self.opp_fall = min(30.0, self.opp_fall + (self.prev_opp_height - opp_height))
        self.prev_opp_height = opp_height

        # Track opponent 100-tick shield disable timer (opp_shield_cd) after Axe shield break.
        if cur_opp_use_kind == USE_SHIELD:
            self.opp_shield_ticks += dt
            self.opp_shield_cd = 0.0
        else:
            axe_broke = (self.prev_opp_use_kind == USE_SHIELD and self.opp_shield_ticks >= 4.0
                         and self.last[6] == 1 and (slot == 2 or self.last[4] == 3)
                         and rel.norm().item() <= 4.8)
            if axe_broke:
                self.opp_shield_cd = 100.0
            else:
                self.opp_shield_cd = max(0.0, self.opp_shield_cd - dt)
            self.opp_shield_ticks = 0.0
        self.prev_opp_use_kind = cur_opp_use_kind

        zero = torch.zeros(1, 3)
        state = {
            "rel": rel, "vel": vel, "opp_vel": opp_vel,
            "yaw": one(me["yaw"]), "pitch": one(me["pitch"]), "opp_yaw": one(enemy["yaw"]),
            "on_ground": one(me["onGround"]), "opp_on_ground": one(opp_on_ground),
            "sprinting": one(me["sprinting"]),
            "height": one(max(0.0, me["pos"]["y"] - ground)),
            "opp_height": one(opp_height),
            "fall": one(kit["fall"]),
            "opp_fall": one(self.opp_fall),
            "use_cd": one(self.use_cd),
            "opp_shield_cd": one(self.opp_shield_cd),
            # The game reports charge without the half tick its damage formula adds.
            "charge": one(min(1.0, me["attackStrength"] + 0.5 / float(DELAY[slot]))),
            "health": one(me["health"]), "absorption": one(me["absorption"]),
            "opp_health": one(min(enemy["health"], 20.0)),
            "opp_absorption": one(theirs["absorption"]),
            "buff": one(float(buff)),
            "potions": one(float(potions[0])),
            "speed_buff": one(float(speed_buff)), "speed_potions": one(float(potions[1])),
            "borrowed": one(borrowed), "full": one(full),
            "brewing_speed": one(self.brewing > 0 and self.brewing_speed),
            "totem": one(kit["offhand"] == "minecraft:totem_of_undying"),
            "opp_totem": one(theirs["offhand"] == "minecraft:totem_of_undying"),
            "fetched": one(fetched),
            "brewing": one(self.brewing > 0),
            "burning": one(kit["burning"]), "food": one(float(min(food, 24.0))),       # training starts at 24
            "use_ticks": one(float(kit["useTicks"])),
            "shield_cd": one(kit["cooldowns"][0] * 100.0),
            "pearl_cd": one(kit["cooldowns"][1] * 20.0),
            "wind_cd": one(kit["cooldowns"][2] * 10.0),
            "pearls": one(float(counts[6] if "pearl" in hotbar[6] else 0)),
            "apples": one(float(counts[7] if "apple" in hotbar[7] else 0)),
            "winds": one(float(counts[5] if "wind" in hotbar[5] else 0)),
            "since_hurt": one(self.since_hurt), "since_hit": one(self.since_hit),
            "since_opp_swing": one(self.since_opp_swing),
            "own_pearl": one(kit.get("pearl") is not None),
            "own_pearl_rel": vec(kit["pearl"]) if kit.get("pearl") else zero,
            "opp_pearl": one(theirs.get("pearl") is not None),
            "opp_pearl_rel": vec(theirs["pearl"]) if theirs.get("pearl") else zero,
            "slot": one(slot), "opp_slot": one(HELD_SLOTS.get(theirs["held"], 1)),
            "use_kind": one(USING.get(kit["using"], USE_NONE)),
            "opp_use_kind": one(USING.get(theirs["using"], USE_NONE)),
            "last": torch.tensor([self.last]),
        }
        # Low-temperature sampling (--temp 0.3 default) avoids deterministic fixed-point stall
        # loops while keeping aim and 1-tick swaps smooth; --temp 0 gives pure argmax.
        self.last = act(self.policy, observe(state), deterministic=(self.temp <= 0.0),
                        temperature=self.temp)[0].tolist()
        forward, strafe, jump, sprint, choice, swap, attack, use, yaw, pitch = self.last
        out["keys"] = ((forward == 2) * 1 | (forward == 0) * 2 | (strafe == 2) * 4
                       | (strafe == 0) * 8 | jump * 16 | sprint * 32 | attack * 64 | use * 128
                       | (swap == 1) * 512 | (swap == 2) * 1024)
        out["slot"] = choice - 1
        out["yaw"], out["pitch"] = YAW_BINS[yaw], PITCH_BINS[pitch]
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--opponent", required=True, help="player name to fight")
    ap.add_argument("--setup", action="store_true",
                    help="clear both inventories, give both the kit and heal them")
    ap.add_argument("--model", type=Path, default=Path("pvprl_arsenal_best_ppo.zip"))
    ap.add_argument("--temp", type=float, default=0.3,
                    help="sampling temperature (0 = pure argmax, 0.3 = smooth anti-stall default, 1.0 = full sample)")
    ap.add_argument("--sample", action="store_true",
                    help="alias for --temp 1.0 (full stochastic sampling)")
    ap.add_argument("--url", default="ws://127.0.0.1:8765")
    args = ap.parse_args()
    torch.set_num_threads(1)
    fighter = Fighter(args.model, args.sample, args.temp)
    with connect(args.url) as ws:
        def lock_target():
            ws.send(json.dumps({"type": "setTarget", "player": args.opponent}))

        lock_target()
        if args.setup:
            # The kit can only be given to someone who is already in the world.
            print(f"waiting for {args.opponent} to join...")
            while True:
                message = json.loads(ws.recv(timeout=None))
                if message.get("type") == "observation" and message["data"]["enemy"]["present"]:
                    break
            ws.send(json.dumps({"type": "kitSetup", "player": args.opponent}))
            lock_target()
        print(f"fighting {args.opponent}; Ctrl+C to stop")
        over = 0          # with --setup: ticks both have been back since someone died
        died = False
        missing = 0
        try:
            while True:
                message = json.loads(ws.recv(timeout=None))
                # On a busy machine, answer the newest picture and skip any that piled up.
                try:
                    while True:
                        newer = json.loads(ws.recv(timeout=0))
                        if newer.get("type") == "observation":
                            message = newer
                        elif newer.get("type") == "event" and newer.get("event") == "RESET":
                            lock_target()
                            fighter.reset()
                except TimeoutError:
                    pass
                if message.get("type") == "event" and message.get("event") == "RESET":
                    lock_target()
                    fighter.reset()
                    continue
                if args.setup and message.get("type") == "observation":
                    me, enemy = message["data"]["self"], message["data"]["enemy"]
                    if me["health"] <= 0 or (enemy["present"] and enemy["health"] <= 0):
                        died, over = True, 0
                    elif died and enemy["present"]:
                        over += 1
                        if over >= 40:          # both have respawned: next round, full kits
                            ws.send(json.dumps({"type": "kitSetup", "player": args.opponent}))
                            lock_target()
                            fighter.reset()
                            died, over = False, 0
                            continue
                if message.get("type") == "observation":
                    enemy = message["data"]["enemy"]
                    if not enemy["present"]:
                        missing += 1
                        if missing in (1, 20, 60):
                            lock_target()
                    else:
                        missing = 0
                    ws.send(json.dumps(fighter.message(message["data"])))
        except KeyboardInterrupt:
            ws.send(json.dumps({"type": "action", "action": "NOOP", "keys": 0, "slot": -1}))


if __name__ == "__main__":
    main()
