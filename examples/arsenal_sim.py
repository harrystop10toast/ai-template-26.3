#!/usr/bin/env python3
"""
Fast simulation of a spear / mace duel with a full kit on flat ground, many fights at once.

It contains game *rules* only (read from the 26.3 code): movement, the hotbar, attribute
timing on item switches, spear jabs, lunge and charge, mace smashes, shields, wind charges,
ender pearls, golden apples, splash potions fetched from the inventory, totems, fall damage and armor. It contains no tactics. Which
item to hold, where to look and when to click is entirely up to the policy.

The observation is built by `observe()`, which arsenal_play.py also uses in the real game.
"""
from __future__ import annotations

import math

import torch

# Hotbar. The same order is given to both fighters by the mod's "kitSetup".
SPEAR, SWORD, AXE, DENSITY, BREACH, WIND, PEARL, APPLE, SHIELD = range(9)
SLOTS = 9
# Potions live in the inventory: any hotbar slot can be swapped with them and back again.
POTION = 9
SWAP_TICKS = 4.0        # no clicking while the inventory swap happens

YAW_BINS = [-90.0, -30.0, -10.0, -3.0, -1.0, 0.0, 1.0, 3.0, 10.0, 30.0, 90.0]
PITCH_BINS = [-90.0, -45.0, -15.0, -5.0, -1.5, 0.0, 1.5, 5.0, 15.0, 45.0, 90.0]
# forward, strafe, jump, sprint key, slot (0 = keep, 1-9), potion swap (1 strength, 2 speed; either
# puts a borrowed one back), attack, use (held),
# yaw turn, pitch turn
ACTION_DIMS = [3, 3, 2, 2, 10, 3, 2, 2, len(YAW_BINS), len(PITCH_BINS)]
IDLE = [1, 1, 0, 0, 0, 0, 0, 0, 5, 5]

USE_NONE, USE_SHIELD, USE_APPLE, USE_SPEAR = range(4)

HEIGHT, EYE, HALF = 1.8, 1.62, 0.3
MAX_HEALTH = 20.0

# Items: attack damage attribute (player's 1 included), attack speed, enchant bonus damage.
DAMAGE = torch.tensor([5.0, 8.0, 10.0, 6.0, 6.0, 1.0, 1.0, 1.0, 1.0, 1.0])
SPEED = torch.tensor([1.0 / 1.15, 1.6, 1.0, 0.6, 0.6, 4.0, 4.0, 4.0, 4.0, 4.0])
DELAY = 20.0 / SPEED
SHARPNESS = torch.tensor([3.0, 3.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])   # Sharpness V
BURNS = torch.tensor([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=torch.bool)        # Fire Aspect II
DENSITY_PER_BLOCK = 2.5                                                    # Density V
CATCH_RADIUS = 0.55                  # pearl and wind charge boxes, with the game's margin
BREACH_IGNORE = 0.60                                                       # Breach IV
STRENGTH = 6.0                                                             # Strength II

ARMOR, TOUGHNESS, KB_RESIST = 20.0, 12.0, 0.4      # netherite
PROTECTION = 1.0 - 16.0 / 25.0                     # Protection IV on all four pieces
FALL_PROTECTION = 1.0 - 20.0 / 25.0                # plus Feather Falling IV (capped)

START_WINDS, START_PEARLS, START_APPLES, START_POTIONS = 64, 16, 16, 8   # of each potion
BUFF_TICKS = 1800.0     # vanilla Strength II or Speed II splash, direct hit
SPEAR_DELAY, SPEAR_DISMOUNT, SPEAR_KNOCK, SPEAR_DAMAGE_END = 8, 50, 110, 175


def view_vector(yaw: torch.Tensor, pitch: torch.Tensor) -> torch.Tensor:
    y, p = torch.deg2rad(yaw), torch.deg2rad(pitch)
    return torch.stack([-torch.sin(y) * torch.cos(p), -torch.sin(p),
                        torch.cos(y) * torch.cos(p)], 1)


def aim_error(rel: torch.Tensor, yaw: torch.Tensor, pitch: torch.Tensor):
    """Degrees still to turn to look at the middle of the box standing at `rel`."""
    flat = torch.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2).clamp(min=0.1)
    want_yaw = torch.rad2deg(torch.atan2(-rel[:, 0], rel[:, 2]))
    want_pitch = -torch.rad2deg(torch.atan2(rel[:, 1] + 0.9 - EYE, flat))
    return (want_yaw - yaw + 180.0) % 360.0 - 180.0, want_pitch - pitch


def box_entry(rel: torch.Tensor, direction: torch.Tensor, margin=0.0) -> torch.Tensor:
    """Distance along the view ray to the opponent's box, or infinity if it misses.
    `margin` widens the box: a number, or one per row as an (N, 1) tensor."""
    direction = torch.where(direction.abs() < 1e-6, 1e-6, direction)
    low = -torch.tensor([HALF, 0.0, HALF]) - margin
    high = torch.tensor([HALF, HEIGHT, HALF]) + margin
    eye = torch.tensor([0.0, EYE, 0.0])
    near = (rel + low - eye) / direction
    far = (rel + high - eye) / direction
    enter = torch.minimum(near, far).amax(1)
    leave = torch.maximum(near, far).amin(1)
    return torch.where((leave >= enter.clamp(min=0.0)), enter.clamp(min=0.0), math.inf)


def melee_in_reach(rel: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    return box_entry(rel, direction) <= 3.0


def spear_in_reach(rel: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """Spears reach 2 to 4.5 blocks, with a 0.125 margin around the box."""
    distance = box_entry(rel, direction, 0.125)
    return (distance >= 2.0) & (distance <= 4.5)


def observe(s: dict[str, torch.Tensor]) -> torch.Tensor:
    """Policy input from one player's point of view. Also used in the real game."""
    yaw = torch.deg2rad(s["yaw"])
    fx, fz = -torch.sin(yaw), torch.cos(yaw)

    def local(v):
        return v[:, 0] * fx + v[:, 2] * fz, v[:, 0] * fz - v[:, 2] * fx

    rel = s["rel"]
    rel_f, rel_l = local(rel)
    flat = torch.sqrt(rel_f ** 2 + rel_l ** 2).clamp(min=0.1)
    yaw_err, pitch_err = aim_error(rel, s["yaw"], s["pitch"])
    direction = view_vector(s["yaw"], s["pitch"])
    vel_f, vel_l = local(s["vel"])
    opp_f, opp_l = local(s["opp_vel"])
    facing = torch.deg2rad(s["opp_yaw"]) - torch.atan2(rel[:, 0], -rel[:, 2])
    pearl_f, pearl_l = local(s["opp_pearl_rel"])
    own_f, own_l = local(s["own_pearl_rel"])
    columns = [
        rel_f / 5.0, rel_l / 5.0, rel[:, 1] / 5.0, rel_f / 30.0, rel_l / 30.0,
        flat / 8.0, torch.tanh(flat - 3.0), torch.tanh((flat - 4.5) * 2.0),
        torch.tanh(flat - 2.0), torch.tanh(rel[:, 1]),
        torch.tanh(yaw_err / 3.0), torch.tanh(yaw_err / 30.0), yaw_err / 180.0,
        torch.tanh(pitch_err / 3.0), torch.tanh(pitch_err / 30.0), pitch_err / 90.0,
        s["pitch"] / 90.0, melee_in_reach(rel, direction), spear_in_reach(rel, direction),
        vel_f * 2.0, vel_l * 2.0, s["vel"][:, 1] * 2.0,
        opp_f * 2.0, opp_l * 2.0, s["opp_vel"][:, 1] * 2.0,
        s["on_ground"], s["sprinting"], s["height"] / 10.0, s["opp_height"] / 10.0,
        s["fall"] / 10.0, s["fall"] > 1.5, s["opp_on_ground"],
        torch.cos(facing), torch.sin(facing),
        s["charge"], s["charge"] > 0.9, s["charge"] >= 1.0,
        s["health"] / 20.0, s["absorption"] / 8.0, s["opp_health"] / 20.0,
        s["opp_absorption"] / 8.0,
        s["buff"] / BUFF_TICKS, s["potions"] / 8.0, s["brewing"], s["buff"] > 0,
        s["burning"], s["food"] / 20.0, s["food"] >= 7.0,
        s["use_ticks"].clamp(max=40) / 40.0, s["use_ticks"] >= 5,
        # a cooldown that has run out reads 0, as the game reports it
        s["shield_cd"].clamp(min=0) / 100.0, s["pearl_cd"].clamp(min=0) / 20.0,
        s["wind_cd"].clamp(min=0) / 10.0,
        s["pearls"] / 16.0, s["apples"] / 16.0, s["winds"] > 0,
        s["since_hurt"].clamp(max=20) / 20.0, s["since_hit"].clamp(max=20) / 20.0,
        s["since_opp_swing"].clamp(max=20) / 20.0,
        s["own_pearl"], own_f / 10.0, s["own_pearl_rel"][:, 1] / 10.0, own_l / 10.0,
        s["opp_pearl"], pearl_f / 10.0, s["opp_pearl_rel"][:, 1] / 10.0, pearl_l / 10.0,
        s["last"][:, 0] - 1.0, s["last"][:, 1] - 1.0, s["last"][:, 2], s["last"][:, 3],
        s["last"][:, 6], s["last"][:, 7],
    ]
    one_hot = torch.nn.functional.one_hot
    return torch.cat([
        torch.stack([c.float() for c in columns], dim=1).clamp(-10.0, 10.0),
        one_hot(s["slot"], SLOTS + 1)[:, :SLOTS].float(),
        one_hot(s["opp_slot"], SLOTS + 1)[:, :SLOTS].float(),
        one_hot(s["use_kind"], 4).float(), one_hot(s["opp_use_kind"], 4).float(),
        # holding a potion, which slot it was swapped into, and the totems
        torch.stack([(s["slot"] == POTION).float(), (s["opp_slot"] == POTION).float(),
                     s["totem"].float(), s["opp_totem"].float()], 1),
        one_hot(s["fetched"] + 1, SLOTS + 1)[:, 1:].float(),
        # speed (the columns above are strength), and what the borrowed slot holds
        torch.stack([s["speed_buff"] / BUFF_TICKS, s["speed_potions"] / 8.0,
                     (s["speed_buff"] > 0).float(), (s["borrowed"] == 1).float(),
                     (s["borrowed"] == 2).float(), s["full"].float(),
                     s["brewing_speed"].float()], 1),
        # tactical timers (appended at end so legacy 119-dim policies slice [:, :119] identically):
        # own right-click lockout (4t), tracked opponent fall height, opponent shield-disable timer (100t)
        torch.stack([s["use_cd"].clamp(min=0) / 4.0,
                     s["opp_fall"].clamp(min=0, max=30.0) / 10.0,
                     s["opp_shield_cd"].clamp(min=0) / 100.0], 1),
    ], dim=1)


class ArsenalSim:
    """N arenas with two players each. Player p of arena i is row p * N + i."""

    STATS = ("melee_hits", "spear_jabs", "charge_hits", "smashes", "stun_slams",
             "breach_swaps", "reach_swaps", "lunge_swaps", "lunges", "wind_launches", "pearl_throws",
             "shield_blocks", "apples_eaten", "buffs", "big_smashes", "damage", "pearl_catches",
             "crits", "crit_breach_swaps", "sprint_hits", "charged_hits",
             "pearl_player_hits", "grapples", "grapple_hits")

    def __init__(self, arenas: int, max_ticks: int = 1200):
        self.n = arenas
        m = self.m = 2 * arenas
        self.max_ticks = max_ticks
        self.other = torch.cat([torch.arange(arenas, m), torch.arange(0, arenas)])
        self.age = torch.zeros(arenas, dtype=torch.long)
        f = lambda *shape: torch.zeros(m, *shape)
        b = lambda: torch.zeros(m, dtype=torch.bool)
        i = lambda: torch.zeros(m, dtype=torch.long)
        self.pos, self.vel = f(3), f(3)
        self.yaw, self.pitch = f(), f()
        self.on_ground, self.sprinting, self.kb_ready = b(), b(), b()
        self.slot, self.attr_slot = i(), i()
        self.ticker = f()
        self.use_kind, self.use_ticks, self.use_cd = i(), f(), f()
        self.health, self.absorption, self.food = f(), f(), f()
        self.regen, self.burn, self.fire_resist = f(), f(), f()
        self.totem = b()
        self.sel, self.fetched = i(), i()     # hotbar position; where the potion is, or -1
        self.busy = f()
        self.buff, self.potions = f(), f()      # strength: ticks of effect left, bottles left
        self.speed_buff, self.speed_potions = f(), f()
        self.borrowed, self.brew_kind = i(), i()     # 1 strength, 2 speed
        self.full = b()                         # the borrowed bottle has not been thrown yet
        self.immune, self.last_damage = f(), f()
        self.miss_time, self.jump_delay = f(), f()
        self.fall, self.impulse_y = f(), f()
        self.stunned = f()                        # ticks since my axe broke their shield
        self.shield_cd, self.pearl_cd, self.wind_cd = f(), f(), f()
        self.winds, self.pearls, self.apples = f(), f(), f()
        self.stab_wait = f()                      # spear charge: ticks until it can hit again
        self.pearl_on, self.pearl_pos, self.pearl_vel = b(), f(3), f(3)
        self.pearl_age = f()
        # A grapple is a pearl throw whose look came from the learned aim network (grapple.py).
        self.aimer = None
        self.pearl_grapple, self.steerable, self.steered = b(), b(), b()
        self.grapple_hit, self.grapple_miss = b(), b()
        # Live play answers an observation, and the game applies that reply on the next tick.
        self.pending_grapple = b()
        self.pending_yaw, self.pending_pitch = f(), f()
        self.brew_on, self.brew_pos, self.brew_vel = b(), f(3), f(3)
        self.wind_on, self.wind_pos, self.wind_vel = b(), f(3), f(3)
        self.since_hurt, self.since_hit = f(), f()
        self.since_swing = f()
        self.last = torch.zeros(m, len(ACTION_DIMS), dtype=torch.long)
        self.history = torch.zeros(5, m, 3)       # a client sees the other player late (up to 4t)
        self.lag = i()
        self.lag_low, self.lag_high = 0, 3        # default [0, 2]; gm5 uses [1, 4] ping range
        self.late = f()
        self.stats = {k: f() for k in self.STATS}
        self.reset(torch.ones(arenas, dtype=torch.bool))

    # ------------------------------------------------------------------ episode

    def reset(self, arenas: torch.Tensor, varied: bool = True):
        k = int(arenas.sum())
        if k == 0:
            return
        both = torch.cat([arenas, arenas])
        both_k = 2 * k
        distance = 2.5 + torch.rand(k) ** 2 * 12.0
        heading = torch.rand(k) * 2 * math.pi
        offset = torch.stack([torch.cos(heading), torch.zeros(k), torch.sin(heading)], 1)
        offset = offset * (distance / 2.0)[:, None]
        self.pos[both] = torch.cat([-offset, offset])
        first = torch.rad2deg(torch.atan2(offset[:, 2], offset[:, 0])) - 90.0
        self.yaw[both] = torch.cat([first, first + 180.0]) + (torch.rand(both_k) - 0.5) * 60.0
        self.pitch[both] = 0.0
        self.vel[both] = 0.0
        # Some fighters start in the air or with other health and items, so that rare
        # situations (falling on someone, being nearly dead) are met often enough to learn.
        high = (torch.rand(both_k) < 0.15) if varied else torch.zeros(both_k, dtype=torch.bool)
        rows = torch.nonzero(both).flatten()
        self.pos[rows[high], 1] = 3.0 + torch.rand(int(high.sum())) * 12.0
        self.history[:, both] = self.pos[both]
        self.on_ground[both] = ~high
        self.sprinting[both], self.kb_ready[both] = False, False
        uneven = (torch.rand(both_k) < 0.3) if varied else torch.zeros(both_k, dtype=torch.bool)
        self.health[both] = torch.where(uneven, 3.0 + torch.rand(both_k) * 17.0, MAX_HEALTH)
        slot = torch.where(torch.rand(both_k) < 0.5, torch.randint(0, 5, (both_k,)), SWORD)
        if varied:
            air = torch.rand(both_k) < 0.6
            slot = torch.where(high & air, torch.randint(DENSITY, BREACH + 1, (both_k,)), slot)
        self.slot[both], self.attr_slot[both] = slot, slot
        self.sel[both], self.fetched[both], self.busy[both] = slot, -1, 0.0
        self.totem[both] = (torch.rand(both_k) < 0.85) if varied else True
        self.ticker[both] = 100.0
        self.use_kind[both], self.use_ticks[both], self.use_cd[both] = USE_NONE, 0.0, 0.0
        # Fights start without effects; in training some start with them part used up.
        already = (torch.rand(both_k) < 0.4) if varied else torch.zeros(both_k, dtype=torch.bool)
        self.buff[both] = torch.where(already, 100.0 + torch.rand(both_k) * 1700.0, 0.0)
        self.potions[both], self.speed_potions[both] = START_POTIONS, START_POTIONS
        already = (torch.rand(both_k) < 0.4) if varied else torch.zeros(both_k, dtype=torch.bool)
        self.speed_buff[both] = torch.where(already, 100.0 + torch.rand(both_k) * 1700.0, 0.0)
        self.borrowed[both], self.full[both], self.brew_kind[both] = 0, False, 0
        self.brew_on[both] = False
        self.absorption[both], self.food[both] = 0.0, 24.0
        self.regen[both], self.burn[both], self.fire_resist[both] = 0.0, 0.0, 0.0
        self.immune[both], self.last_damage[both] = 0.0, 0.0
        self.miss_time[both], self.jump_delay[both] = 0.0, 0.0
        self.fall[both], self.impulse_y[both] = 0.0, math.inf
        self.stunned[both] = 100.0
        self.shield_cd[both], self.pearl_cd[both], self.wind_cd[both] = 0.0, 0.0, 0.0
        self.winds[both], self.pearls[both] = START_WINDS, START_PEARLS
        self.apples[both] = START_APPLES
        self.stab_wait[both] = 0.0
        self.pearl_on[both], self.wind_on[both] = False, False
        self.pearl_grapple[both] = False
        self.pending_grapple[both] = False
        self.since_hurt[both], self.since_hit[both], self.since_swing[both] = 100.0, 100.0, 100.0
        self.last[both] = torch.tensor(IDLE)
        self.lag[both] = torch.randint(self.lag_low, self.lag_high, (both_k,))
        self.late[both] = torch.rand(both_k) * 0.2
        self.age[arenas] = 0
        for value in self.stats.values():
            value[both] = 0.0

    # -------------------------------------------------------------- observation

    def _seen(self) -> torch.Tensor:
        return self.history[self.lag, self.other]

    def observation(self) -> torch.Tensor:
        o = self.other
        max_h = self.history.shape[0] - 1
        older = self.history[(self.lag + 1).clamp(max=max_h), o]
        seen = self._seen()
        opp_vel = torch.where((self.lag < max_h)[:, None], seen - older, self.vel[o])
        zero = torch.zeros(self.m, 3)
        return observe({
            "rel": seen - self.pos, "yaw": self.yaw, "pitch": self.pitch,
            "opp_yaw": self.yaw[o], "vel": self.vel, "opp_vel": opp_vel,
            "on_ground": self.on_ground, "opp_on_ground": self.on_ground[o],
            "sprinting": self.sprinting, "height": self.pos[:, 1], "opp_height": seen[:, 1],
            "fall": self.fall, "opp_fall": self.fall[o],
            "use_cd": self.use_cd, "opp_shield_cd": self.shield_cd[o],
            "charge": ((self.ticker + 0.5) / DELAY[self.attr_slot]).clamp(0, 1),
            "health": self.health, "absorption": self.absorption,
            "opp_health": self.health[o], "opp_absorption": self.absorption[o],
            "buff": self.buff, "potions": self.potions, "brewing": self.brew_on,
            "totem": self.totem, "opp_totem": self.totem[o], "fetched": self.fetched,
            "speed_buff": self.speed_buff, "speed_potions": self.speed_potions,
            "borrowed": self.borrowed, "full": self.full,
            "brewing_speed": self.brew_on & (self.brew_kind == 2),
            "burning": self.burn > 0, "food": self.food,
            "use_ticks": self.use_ticks, "shield_cd": self.shield_cd,
            "pearl_cd": self.pearl_cd, "wind_cd": self.wind_cd,
            "pearls": self.pearls, "apples": self.apples, "winds": self.winds,
            "since_hurt": self.since_hurt, "since_hit": self.since_hit,
            "since_opp_swing": self.since_swing[o] + self.lag,
            "own_pearl": self.pearl_on,
            "own_pearl_rel": torch.where(self.pearl_on[:, None], self.pearl_pos - self.pos, zero),
            "opp_pearl": self.pearl_on[o],
            "opp_pearl_rel": torch.where(self.pearl_on[o][:, None],
                                         self.pearl_pos[o] - self.pos, zero),
            "slot": self.slot, "opp_slot": self.slot[o],
            "use_kind": self.use_kind, "opp_use_kind": self.use_kind[o],
            "last": self.last,
        })

    # ------------------------------------------------------------------ damage

    def _knockback(self, rows, strength, away_x, away_z):
        """LivingEntity.knockback: halve the old velocity, then push."""
        strength = strength * (1.0 - KB_RESIST)
        self.vel[rows, 0] = self.vel[rows, 0] / 2 + away_x * strength
        self.vel[rows, 2] = self.vel[rows, 2] / 2 + away_z * strength
        self.vel[rows, 1] = torch.where(
            self.on_ground[rows],
            torch.minimum(self.vel[rows, 1] / 2 + strength,
                          torch.full_like(self.vel[rows, 1], 0.4)),
            self.vel[rows, 1])

    def _blocks(self, rows, source_x, source_z) -> torch.Tensor:
        """Is each of `rows` holding up a shield that faces a source at (x, z)?"""
        up = (self.use_kind[rows] == USE_SHIELD) & (self.use_ticks[rows] >= 5)
        yaw = torch.deg2rad(self.yaw[rows])
        ahead = (-torch.sin(yaw) * (source_x - self.pos[rows, 0])
                 + torch.cos(yaw) * (source_z - self.pos[rows, 2]))
        return up & (ahead >= 0.0)

    def _apply(self, rows, amount):
        """Takes final damage off absorption then health, using the offhand totem if it would kill."""
        soak = torch.minimum(self.absorption[rows], amount)
        self.absorption[rows] -= soak
        self.health[rows] -= amount - soak
        dying = rows[(self.health[rows] <= 0.0) & self.totem[rows]]
        if len(dying):
            self.health[dying] = 1.0
            self.totem[dying] = False
            self.buff[dying] = 0.0                  # a totem clears all effects
            self.speed_buff[dying] = 0.0
            self.absorption[dying] = 8.0
            self.regen[dying] = 900.0
            self.fire_resist[dying] = 800.0
            self.burn[dying] = 0.0

    def _hurt(self, rows, raw, breach=None):
        """
        Attack damage to `rows` (each at most once). Returns (dealt, fresh): fresh means the
        hit was outside the invulnerability window, so it also knocks back.
        """
        fresh = self.immune[rows] <= 10
        excess = torch.where(fresh, raw, (raw - self.last_damage[rows]).clamp(min=0.0))
        self.last_damage[rows] = torch.where(fresh, raw, torch.maximum(raw, self.last_damage[rows]))
        self.immune[rows] = torch.where(fresh, 20.0, self.immune[rows])
        points = torch.maximum(torch.full_like(excess, ARMOR / 5.0),
                               ARMOR - excess / (2.0 + TOUGHNESS / 4.0)).clamp(max=20.0)
        effect = points / 25.0
        if breach is not None:
            effect = (effect - breach).clamp(0.0, 1.0)
        final = excess * (1.0 - effect) * PROTECTION
        before = self.health[rows] + self.absorption[rows]
        final = torch.minimum(final, before)
        self._apply(rows, final)
        self.since_hurt[rows] = torch.where(final > 0, 0.0, self.since_hurt[rows])
        self._interrupt_eat(rows, final > 0)
        return final, fresh

    def _direct(self, rows, amount):
        """Damage that ignores armor (fall, pearl, fire)."""
        if len(rows):
            amount = torch.minimum(amount, self.health[rows] + self.absorption[rows])
            self._apply(rows, amount)
            self._interrupt_eat(rows, amount > 0)

    def _interrupt_eat(self, rows, hurt):
        """Vanilla cancels a golden apple as soon as the eater takes damage."""
        if not len(rows) or not hurt.any():
            return
        eating = rows[hurt & (self.use_kind[rows] == USE_APPLE)]
        if len(eating):
            self.use_kind[eating], self.use_ticks[eating] = USE_NONE, 0.0

    def _record(self, attackers, dealt, total):
        total[attackers] += dealt
        self.stats["damage"][attackers] += dealt
        self.since_hit[attackers] = torch.where(dealt > 0, 0.0, self.since_hit[attackers])

    def _strike(self, a, raw, dealt_total, breach=None, can_disable=False):
        """
        One player's hit landing on the other: shield first, then damage. Returns the
        attackers that connected (not blocked), and whether each hit was fresh.
        """
        t = self.other[a]
        blocked = self._blocks(t, self.pos[a, 0], self.pos[a, 2])
        if blocked.any():
            by, on = a[blocked], t[blocked]
            self.stats["shield_blocks"][on] += 1
            axe = (self.slot[by] == AXE) if can_disable else torch.zeros(len(by), dtype=torch.bool)
            broke, held = on[axe], on[~axe]
            self.shield_cd[broke] = 100.0
            self.use_kind[broke], self.use_ticks[broke] = USE_NONE, 0.0
            self.stunned[by[axe]] = 0.0
            if len(held):
                who = by[~axe]
                away = self.pos[who] - self.pos[held]
                away = away / torch.sqrt(away[:, 0] ** 2 + away[:, 2] ** 2).clamp(min=0.05)[:, None]
                self._knockback(who, 0.5, away[:, 0], away[:, 2])
        a, t, raw = a[~blocked], t[~blocked], raw[~blocked]
        if breach is not None:
            breach = breach[~blocked]
        if len(a) == 0:
            return a, torch.zeros(0, dtype=torch.bool)
        dealt, fresh = self._hurt(t, raw, breach)
        self._record(a, dealt, dealt_total)
        # As in vanilla, a hit swallowed by the invulnerability window does not count at all:
        # no knockback, no fire, no smash effects.
        landed = dealt > 0
        return a[landed], fresh[landed]

    # ----------------------------------------------------------------- actions

    def hold(self, rows, item):
        """Puts `item` in the hand of `rows` (for setting up situations)."""
        self.slot[rows], self.attr_slot[rows] = item, item
        self.sel[rows], self.fetched[rows] = item, -1
        self.borrowed[rows], self.full[rows] = 0, False

    def _hands(self, keys):
        """Hotbar choice, and borrowing a potion bottle from the inventory for a slot."""
        chosen = keys[:, 4] - 1
        self.sel = torch.where(chosen >= 0, chosen, self.sel)
        swap = (keys[:, 5] > 0) & (self.busy <= 0)
        back = swap & (self.fetched >= 0)
        left = torch.where(keys[:, 5] == 1, self.potions, self.speed_potions)
        take = swap & (self.fetched < 0) & (left > 0)
        self.fetched = torch.where(back, -1, torch.where(take, self.sel, self.fetched))
        self.borrowed = torch.where(back, 0, torch.where(take, keys[:, 5], self.borrowed))
        self.full = (self.full | take) & ~back
        self.busy = torch.where(back | take, SWAP_TICKS, self.busy)
        # After the throw the slot stays empty (bottles do not stack) until swapped back.
        item = torch.where(self.sel == self.fetched, POTION, self.sel)
        switching = item != self.slot
        self.slot = item
        # Switching away ends whatever the main hand was doing, a raised shield too.
        stop = switching & (self.use_kind != USE_NONE)
        self.use_kind[stop], self.use_ticks[stop] = USE_NONE, 0.0

    def _attack(self, wants, dealt):
        """A left click: a spear jab, or a melee swing with attribute-swap timing."""
        wants = wants & (self.miss_time <= 0) & (self.use_kind == USE_NONE) & (self.busy <= 0)
        if not wants.any():
            return
        direction = view_vector(self.yaw, self.pitch)
        rel = self._seen() - self.pos
        delay = DELAY[self.attr_slot]

        # Spear jab: needs a full charge, reaches 2-4.5 blocks, never "misses" with a delay.
        jab = wants & (self.slot == SPEAR) & (self.ticker >= delay)
        if jab.any():
            rows = torch.nonzero(jab).flatten()
            self.since_swing[rows] = 0.0
            a = rows[spear_in_reach(rel[rows], direction[rows])]
            if len(a):
                swapped_in = self.attr_slot[a] != SPEAR
                raw = DAMAGE[self.attr_slot[a]] + STRENGTH * (self.buff[a] > 0) + SHARPNESS[SPEAR]
                hit, fresh = self._strike(a, raw, dealt)
                self.stats["spear_jabs"][hit] += 1
                self.stats["lunge_swaps"][a[swapped_in]] += 1
                if len(hit):
                    on = self.other[hit]
                    self.burn[on] = torch.where(self.fire_resist[on] > 0, self.burn[on], 160.0)
                    push = hit[fresh]
                    yaw = torch.deg2rad(self.yaw[push])
                    self._knockback(self.other[push], 0.4, -torch.sin(yaw), torch.cos(yaw))
                    self.vel[push, 0] *= 0.6
                    self.vel[push, 2] *= 0.6
                    self.sprinting[push] = False
            # Lunge fires whether or not anything was hit.
            lunge = rows[self.food[rows] >= 7.0]
            flat = direction[lunge]
            self.vel[lunge, 0] += flat[:, 0] * 0.458 * 3
            self.vel[lunge, 2] += flat[:, 2] * 0.458 * 3
            self.food[lunge] -= 3.0
            self.stats["lunges"][lunge] += 1
            self.ticker[rows] = 0.0

        melee = wants & (self.slot != SPEAR)
        if not melee.any():
            return
        rows = torch.nonzero(melee).flatten()
        self.since_swing[rows] = 0.0
        charge = ((self.ticker[rows] + 0.5) / delay[rows]).clamp(0, 1)
        # The game picks its target before the hotbar keys are read, so switching away from
        # the spear and clicking in the same tick still reaches as far as the spear.
        from_spear = self.attr_slot[rows] == SPEAR
        in_reach = torch.where(from_spear, spear_in_reach(rel[rows], direction[rows]),
                               melee_in_reach(rel[rows], direction[rows]))
        missed = rows[~in_reach]
        self.miss_time[missed] = 10.0
        self.ticker[rows] = 0.0
        a, charge = rows[in_reach], charge[in_reach]
        if len(a) == 0:
            return
        held, attr = self.slot[a], self.attr_slot[a]
        full = charge > 0.9
        sprint_hit = full & self.kb_ready[a]
        base = (DAMAGE[attr] + STRENGTH * (self.buff[a] > 0)) * (0.2 + 0.8 * charge ** 2)
        mace = (held == DENSITY) | (held == BREACH)
        smash = mace & (self.fall[a] > 1.5)
        height = self.fall[a]
        bonus = torch.where(height <= 3.0, 4.0 * height,
                            torch.where(height <= 8.0, 12.0 + 2.0 * (height - 3.0),
                                        22.0 + height - 8.0))
        bonus = bonus + torch.where(held == DENSITY, DENSITY_PER_BLOCK, 0.0) * height
        base = base + torch.where(smash, bonus, 0.0)
        crit = full & (self.fall[a] > 0) & ~self.on_ground[a] & ~self.sprinting[a]
        raw = base * torch.where(crit, 1.5, 1.0) + SHARPNESS[held] * charge
        breach = torch.where(held == BREACH, BREACH_IGNORE, 0.0)
        axe_broke = self.stunned[a] <= 10
        hit, fresh = self._strike(a, raw, dealt, breach, can_disable=True)
        if len(hit) == 0:
            return
        index = (a[:, None] == hit[None, :]).any(1)
        smash_hit, stun = smash[index], axe_broke[index]
        sprint_hit, held = sprint_hit[index], held[index]
        crit_hit, charged = crit[index], full[index]
        on = self.other[hit]
        self.stats["melee_hits"][hit] += 1
        self.stats["smashes"][hit] += smash_hit.float()
        # A fall this high needs a jump timed with the wind charge, or a pearl or drop.
        self.stats["big_smashes"][hit] += (smash_hit & (height[index] > 7.0)).float()
        self.stats["stun_slams"][hit] += (smash_hit & stun).float()
        swapped_in = (self.attr_slot[hit] != held) & mace[index] & (held == BREACH)
        self.stats["breach_swaps"][hit] += swapped_in.float()
        self.stats["reach_swaps"][hit] += ((self.attr_slot[hit] == SPEAR) & mace[index]).float()
        self.stats["crits"][hit] += crit_hit.float()
        self.stats["crit_breach_swaps"][hit] += (crit_hit & swapped_in).float()
        self.stats["sprint_hits"][hit] += sprint_hit.float()
        self.stats["charged_hits"][hit] += charged.float()
        burning = BURNS[held] & (self.fire_resist[on] <= 0)
        self.burn[on] = torch.where(burning, 160.0, self.burn[on])

        push = hit[fresh]
        if len(push):
            target = self.other[push]
            away = self.pos[target] - self.pos[push]
            away = away / torch.sqrt(away[:, 0] ** 2 + away[:, 2] ** 2).clamp(min=0.05)[:, None]
            self._knockback(target, 0.4, away[:, 0], away[:, 2])
        extra = hit[sprint_hit]
        if len(extra):
            yaw = torch.deg2rad(self.yaw[extra])
            self._knockback(self.other[extra], 0.5, -torch.sin(yaw), torch.cos(yaw))
            self.vel[extra, 0] *= 0.6
            self.vel[extra, 2] *= 0.6
            self.kb_ready[extra] = False       # until forward is released, as in vanilla
            self.sprinting[extra] = False      # Player.causeExtraKnockback
        landed = hit[smash_hit]
        if len(landed):
            burst = landed[self.slot[landed] == DENSITY]        # Wind Burst III
            self.vel[landed, 1] = 0.01
            self.fall[landed] = 0.0
            self.impulse_y[landed] = self.pos[landed, 1]
            self.vel[burst, 1] += 2.2

    def _use(self, keys, dealt):
        """The right button: held items are used while it is down."""
        held = keys[:, 7] == 1
        release = ~held & (self.use_kind != USE_NONE)
        self.use_kind[release], self.use_ticks[release] = USE_NONE, 0.0
        start = held & (self.use_kind == USE_NONE) & (self.use_cd <= 0) & (self.busy <= 0)
        if not start.any():
            return
        slot = self.slot
        direction = view_vector(self.yaw, self.pitch)
        eye = self.pos + torch.tensor([0.0, EYE - 0.1, 0.0])
        carried = self.vel * torch.stack([torch.ones(self.m), (~self.on_ground).float(),
                                          torch.ones(self.m)], 1)

        wind = start & (slot == WIND) & (self.wind_cd <= 0) & (self.winds > 0)
        self.wind_on |= wind
        self.wind_pos[wind] = eye[wind]
        self.wind_vel[wind] = direction[wind] * 1.5 + carried[wind]
        self.winds -= wind.float()
        self.wind_cd[wind] = 10.0

        pearl = start & (slot == PEARL) & (self.pearl_cd <= 0) & (self.pearls > 0) & ~self.pearl_on
        self.pearl_on |= pearl
        self.pearl_age[pearl] = 0.0
        self.pearl_pos[pearl] = eye[pearl]
        shot = direction[pearl]
        if len(shot):
            # Vanilla's small random spread on a thrown projectile (inaccuracy 1.0).
            shot = shot + (torch.rand_like(shot) - torch.rand_like(shot)) * 0.0172275
        self.pearl_vel[pearl] = shot * 1.5 + carried[pearl]
        self.pearls -= pearl.float()
        self.pearl_cd[pearl] = 20.0
        self.stats["pearl_throws"] += pearl.float()
        self.pearl_grapple[pearl] = self.steered[pearl]
        self.stats["grapples"] += (pearl & self.steered).float()

        eat = start & (slot == APPLE) & (self.apples > 0)
        charge = start & (slot == SPEAR)
        brew = start & (slot == POTION) & self.full & ~self.brew_on
        if brew.any():
            # Thrown potions are lobbed: slow, and tipped 20 degrees above the view.
            lob = view_vector(self.yaw, self.pitch)
            lob[:, 1] = -torch.sin(torch.deg2rad(self.pitch - 20.0))
            lob = lob / lob.norm(dim=1, keepdim=True)
            self.brew_on |= brew
            self.brew_pos[brew] = eye[brew]
            self.brew_vel[brew] = lob[brew] * 0.5 + carried[brew]
            self.brew_kind = torch.where(brew, self.borrowed, self.brew_kind)
            self.potions -= (brew & (self.borrowed == 1)).float()
            self.speed_potions -= (brew & (self.borrowed == 2)).float()
            self.full = self.full & ~brew

        shield = start & (slot == SHIELD) & (self.shield_cd <= 0)
        for mask, kind in ((eat, USE_APPLE), (charge, USE_SPEAR), (shield, USE_SHIELD)):
            self.use_kind[mask], self.use_ticks[mask] = kind, 0.0
        self.use_cd[start] = 4.0

    def _move(self, keys):
        forward, strafe = keys[:, 0] - 1, keys[:, 1] - 1
        jump, sprint_key = keys[:, 2] == 1, keys[:, 3] == 1
        slowed = (self.use_kind == USE_SHIELD) | (self.use_kind == USE_APPLE)
        allowed = (forward > 0) & ~slowed & (self.food > 6.0)
        starting = ~self.sprinting & allowed & sprint_key
        stopping = self.sprinting & ~allowed
        self.sprinting = (self.sprinting | starting) & ~stopping
        self.kb_ready = (self.kb_ready | starting) & ~stopping

        yaw = torch.deg2rad(self.yaw)
        fx, fz = -torch.sin(yaw), torch.cos(yaw)
        scale = torch.where(slowed, 0.2, 1.0) * 0.98
        f, s = forward.float() * scale, strafe.float() * scale
        norm = torch.sqrt(f * f + s * s).clamp(min=1.0)
        f, s = f / norm, s / norm
        speed = 0.1 * torch.where(self.speed_buff > 0, 1.4, 1.0) * torch.where(self.sprinting, 1.3, 1.0)
        accel = torch.where(self.on_ground, speed,
                            torch.where(self.sprinting, 0.026, 0.02))
        self.vel[:, 0] += (f * fx + s * fz) * accel
        self.vel[:, 2] += (f * fz - s * fx) * accel
        self.jump_delay = (self.jump_delay - 1).clamp(min=0)
        jumping = jump & self.on_ground & (self.jump_delay == 0)
        self.vel[:, 1] = torch.where(jumping, torch.maximum(self.vel[:, 1], torch.tensor(0.42)),
                                     self.vel[:, 1])
        boost = (jumping & self.sprinting).float() * 0.2
        self.vel[:, 0] += fx * boost
        self.vel[:, 2] += fz * boost
        self.jump_delay = torch.where(jumping, 10.0, torch.where(jump, self.jump_delay, 0.0))

        slip = torch.where(self.on_ground, 0.546, 0.91)
        before = self.pos[:, 1].clone()
        self.pos = self.pos + self.vel
        ground = self.pos[:, 1] <= 0.0
        self.pos[:, 1] = self.pos[:, 1].clamp(min=0.0)
        self.fall = self.fall + (before - self.pos[:, 1]).clamp(min=0.0)

        # Landing. After a wind charge or smash only the drop below that height counts.
        landed = ground & (self.fall > 0)
        if landed.any():
            drop = torch.minimum(self.fall, (self.impulse_y - self.pos[:, 1]).clamp(min=0.0))
            hurt = (torch.floor(drop + 1e-6 - 3.0)).clamp(min=0.0) * FALL_PROTECTION
            rows = torch.nonzero(landed & (hurt > 0)).flatten()
            self._direct(rows, hurt[rows])
            self.fall[landed] = 0.0
            self.impulse_y[landed] = math.inf
        self.on_ground = ground
        self.vel[:, 1] = torch.where(ground, 0.0, self.vel[:, 1])
        self.vel[:, 0] *= slip
        self.vel[:, 2] *= slip
        self.vel[:, 1] = (self.vel[:, 1] - 0.08) * 0.98

        gap = self.pos - self.pos[self.other]
        flat = torch.sqrt(gap[:, 0] ** 2 + gap[:, 2] ** 2)
        near = (flat < 0.6) & (gap[:, 1].abs() < HEIGHT)
        push = (torch.where(near, 0.6 - flat, 0.0) * 0.1 / flat.clamp(min=0.05))[:, None]
        self.vel += gap * push * torch.tensor([1.0, 0.0, 1.0])

    def _burst(self, owners, at):
        """A wind charge going off at `at`: pushes both fighters of that arena."""
        for rows in (owners, self.other[owners]):
            offset = self.pos[rows] - at
            d = offset.norm(dim=1) / 2.4
            hit = d <= 1.0
            if not hit.any():
                continue
            rows, offset, d = rows[hit], offset[hit], d[hit]
            direction = offset + torch.tensor([0.0, EYE, 0.0])
            direction = direction / direction.norm(dim=1, keepdim=True).clamp(min=1e-3)
            self.vel[rows] += direction * ((1.0 - d) * 1.22)[:, None]
            self.impulse_y[rows] = self.pos[rows, 1]
            self.fall[rows] = 0.0
            self.on_ground[rows] &= direction[:, 1] <= 0.1
        self.stats["wind_launches"][owners] += ((self.pos[owners] - at).norm(dim=1) <= 2.0).float()

    def _splash(self, owners, at, direct):
        """A splash potion breaking: both fighters within 4 blocks, weaker further away."""
        for rows, hit in ((owners, torch.zeros_like(direct)), (self.other[owners], direct)):
            offset = self.pos[rows] - at
            gap = torch.stack([(offset[:, 0].abs() - HALF).clamp(min=0),
                               torch.maximum(-offset[:, 1] - HEIGHT, offset[:, 1]).clamp(min=0),
                               (offset[:, 2].abs() - HALF).clamp(min=0)], 1).norm(dim=1)
            scale = torch.where(hit, 1.0, (1.0 - gap / 4.0).clamp(min=0.0))
            ticks = torch.floor(scale * BUFF_TICKS + 0.5)
            ticks = torch.where(ticks > 20.0, ticks, 0.0)
            for kind, buff in ((1, self.buff), (2, self.speed_buff)):
                of = self.brew_kind[owners] == kind
                who, gain = rows[of], ticks[of]
                self.stats["buffs"][who] += ((buff[who] <= 0) & (gain > 600.0)).float()
                buff[who] = torch.maximum(buff[who], gain)

    def _catch(self):
        """
        A pearl running into its owner's wind charge teleports them there, in mid-air if that
        is where the two meet (measured in game: straight up, 18 to 20 blocks).
        """
        both = torch.nonzero(self.pearl_on & self.wind_on).flatten()
        if len(both) == 0:
            return
        vel = self.pearl_vel[both].clone()
        vel[:, 1] -= 0.03
        vel *= 0.99
        gap = self.pearl_pos[both] - self.wind_pos[both]
        closing = vel - self.wind_vel[both]
        when = (-(gap * closing).sum(1) / (closing * closing).sum(1).clamp(min=1e-9)).clamp(0.0, 1.0)
        met = (gap + closing * when[:, None]).norm(dim=1) < CATCH_RADIUS
        rows, when, vel = both[met], when[met], vel[met]
        if len(rows) == 0:
            return
        self.grapple_miss[rows] |= self.pearl_grapple[rows]
        self.pearl_grapple[rows] = False
        self.pos[rows] = self.pearl_pos[rows] + vel * when[:, None]
        self.pos[rows, 1] = self.pos[rows, 1].clamp(min=0.0)
        self.vel[rows] = 0.0
        self.fall[rows] = 0.0
        self.impulse_y[rows] = math.inf
        self.on_ground[rows] = self.pos[rows, 1] <= 0.0
        self.pearl_on[rows], self.wind_on[rows] = False, False
        self.stats["pearl_catches"][rows] += 1
        self._direct(rows, torch.full((len(rows),), 5.0 * FALL_PROTECTION))

    def _projectiles(self, dealt):
        self._catch()
        for name in ("wind", "pearl", "brew"):
            on = getattr(self, name + "_on")
            if not on.any():
                continue
            pos, vel = getattr(self, name + "_pos"), getattr(self, name + "_vel")
            a = torch.nonzero(on).flatten()
            if name == "brew":
                vel[a, 1] -= 0.05
                vel[a] *= 0.99
            if name == "pearl":
                vel[a, 1] -= 0.03
                vel[a] *= 0.99
            start, step = pos[a].clone(), vel[a].clone()
            end = start + step
            # Sweep the step against the opponent's box and against the floor.
            o = self.other[a]
            length = step.norm(dim=1).clamp(min=1e-6)
            direction = step / length[:, None]
            margin = 0.3
            if name == "pearl":
                # Vanilla (ProjectileUtil.computeMargin): a new projectile has no margin, which
                # grows to 0.3 by its eighth tick. It matters for throws from close range.
                self.pearl_age[a] += 1.0
                margin = ((self.pearl_age[a] - 2.0) / 20.0).clamp(0.0, 0.3)[:, None]
            entry = box_entry(self.pos[o] - start + torch.tensor([0.0, EYE, 0.0]), direction, margin)
            hits_player = entry <= length
            floor = torch.where(end[:, 1] <= 0.0,
                                start[:, 1] / (start[:, 1] - end[:, 1]).clamp(min=1e-6), math.inf)
            hits_floor = floor <= 1.0
            stop = hits_player | hits_floor
            along = torch.minimum(torch.where(hits_player, entry / length, math.inf), floor)
            at = start + step * torch.where(stop, along, 1.0)[:, None]
            pos[a] = at
            gone = (at[:, [0, 2]].abs().amax(1) > 80.0) | (at[:, 1] > 100.0)
            on[a[stop | gone]] = False
            if name == "pearl":
                landed = a[stop | gone]
                grapple = landed[self.pearl_grapple[landed]]
                if len(grapple):
                    on_player = hits_player[stop | gone][self.pearl_grapple[landed]]
                    self.grapple_hit[grapple[on_player]] = True
                    self.grapple_miss[grapple[~on_player]] = True
                    self.stats["grapple_hits"][grapple[on_player]] += 1
                    self.pearl_grapple[grapple] = False
                struck = a[stop & hits_player]
                self.stats["pearl_player_hits"][struck] += 1
            if not stop.any():
                continue
            owners, where, direct = a[stop], at[stop], hits_player[stop]
            if name == "wind":
                struck = owners[direct]
                if len(struck):
                    victims = self.other[struck]
                    soft = self._blocks(victims, self.pos[struck, 0], self.pos[struck, 2])
                    self._record(struck[~soft],
                                 self._hurt(victims[~soft], torch.ones(int((~soft).sum())))[0],
                                 dealt)
                # A charge that hits the floor bursts a quarter block above it.
                lift = torch.where(direct, 0.0, 0.25)
                self._burst(owners, where + torch.stack([lift * 0, lift, lift * 0], 1))
            elif name == "brew":
                self._splash(owners, where, direct)
            else:
                # Vanilla moves the thrower to where the pearl was before this tick's step,
                # not to the point of impact (ThrownEnderpearl.onHit uses oldPosition()).
                self.pos[owners] = start[stop]
                self.pos[owners, 1] = start[stop, 1].clamp(min=0.0)
                self.vel[owners] = 0.0
                self.fall[owners] = 0.0
                self.impulse_y[owners] = math.inf
                self.on_ground[owners] = self.pos[owners, 1] <= 0.0
                # Pearl damage counts as fall damage, so Feather Falling applies.
                self._direct(owners, torch.full((len(owners),), 5.0 * FALL_PROTECTION))

    def _charge(self, before, dealt):
        """Holding the spear: damage comes from how fast the two are closing."""
        active = (self.use_kind == USE_SPEAR) & (self.use_ticks > SPEAR_DELAY) & (self.stab_wait <= 0)
        if not active.any():
            return
        rows = torch.nonzero(active).flatten()
        direction = view_vector(self.yaw[rows], self.pitch[rows])
        rows_in = spear_in_reach(self.pos[self.other[rows]] - self.pos[rows], direction)
        rows, direction = rows[rows_in], direction[rows_in]
        if len(rows) == 0:
            return
        o = self.other[rows]
        own = ((self.pos[rows] - before[rows]) * direction).sum(1) * 20.0
        theirs = ((self.pos[o] - before[o]) * direction).sum(1) * 20.0
        rel = (own - theirs).clamp(min=0.0)
        time = self.use_ticks[rows] - SPEAR_DELAY
        knocks = (time <= SPEAR_KNOCK) & (own >= 5.1)
        damages = (time <= SPEAR_DAMAGE_END) & (rel >= 4.6)
        landing = knocks | damages
        rows, rel, knocks, damages = rows[landing], rel[landing], knocks[landing], damages[landing]
        if len(rows) == 0:
            return
        self.stab_wait[rows] = 10.0
        raw = torch.where(damages, 1.0 + torch.floor(rel * 1.2)
                          + SHARPNESS[SPEAR], 0.0)
        hit, fresh = self._strike(rows, raw, dealt)
        if len(hit) == 0:
            return
        kept = (rows[:, None] == hit[None, :]).any(1)
        self.stats["charge_hits"][hit] += damages[kept].float()
        push = hit[fresh & knocks[kept]]
        yaw = torch.deg2rad(self.yaw[push])
        self._knockback(self.other[push], 0.4, -torch.sin(yaw), torch.cos(yaw))

    # -------------------------------------------------------------------- tick

    def aim_state(self, rows) -> dict[str, torch.Tensor]:
        """What the aim network may look at: the same delayed view the observation uses."""
        o = self.other[rows]
        lag = self.lag[rows]
        seen = self.history[lag, o]
        older = self.history[(lag + 1).clamp(max=4), o]
        opp_vel = torch.where((lag < 4)[:, None], seen - older, self.vel[o])
        return {"rel": seen - self.pos[rows], "vel": self.vel[rows],
                "on_ground": self.on_ground[rows], "opp_vel": opp_vel,
                "opp_on_ground": self.on_ground[o],
                "height": self.pos[rows, 1], "opp_height": seen[:, 1]}

    def _steer(self, keys, grapple, late, yaw0, pitch0):
        """
        Marks the ticks on which a pearl can leave, and aims the ones chosen as grapples.

        A chosen grapple does not leave on the tick it is chosen. The live client applies
        that reply on the following tick, so the pearl leaves one tick later, along the
        look the aim network asked for.
        """
        ready = ((self.pearl_cd <= 0) & (self.pearls > 0) & ~self.pearl_on & (self.use_cd <= 0)
                 & (self.use_kind == USE_NONE) & (self.busy <= 0))
        due = self.pending_grapple & ready
        rows = torch.nonzero(due).flatten()
        if len(rows):
            self.slot[rows] = PEARL
            keys[rows, 7] = 1
            self.yaw[rows] = self.pending_yaw[rows]
            self.pitch[rows] = self.pending_pitch[rows]
        self.pending_grapple.zero_()

        self.steerable = (keys[:, 7] == 1) & (self.slot == PEARL) & ready
        self.steered = due
        if grapple is None or self.aimer is None:
            return
        ask = self.steerable & grapple.bool() & ~late & ~due
        rows = torch.nonzero(ask).flatten()
        if len(rows) == 0:
            return
        yaw, pitch = self.aimer(self.aim_state(rows))
        # One tick can turn at most 90 degrees, as the mod does.
        turn_yaw = ((yaw - yaw0[rows] + 180.0) % 360.0 - 180.0).clamp(-90.0, 90.0)
        turn_pitch = (pitch - pitch0[rows]).clamp(-90.0, 90.0)
        self.pending_yaw[rows] = yaw0[rows] + turn_yaw
        self.pending_pitch[rows] = (pitch0[rows] + turn_pitch).clamp(-90.0, 90.0)
        self.pending_grapple[rows] = True
        keys[rows, 7] = 0

    def step(self, action: torch.Tensor, grapple: torch.Tensor | None = None):
        """
        action: (2N, len(ACTION_DIMS)) integers. Returns (damage dealt by each player, done,
        winner) where winner is +1 / -1 / 0 from player 0's side.

        grapple: optional (2N,) flags. A flagged tick on which a pearl leaves takes its look
        from self.aimer instead of the yaw and pitch actions.
        """
        for counter in (self.immune, self.miss_time, self.use_cd, self.shield_cd,
                        self.pearl_cd, self.wind_cd, self.stab_wait, self.busy):
            counter -= 1
        for counter in (self.since_hurt, self.since_hit, self.since_swing, self.stunned):
            counter += 1
        self.ticker += 1
        self.use_ticks += (self.use_kind != USE_NONE).float()
        dealt = torch.zeros(self.m)
        self.grapple_hit.zero_()
        self.grapple_miss.zero_()

        # A reply that misses its tick leaves last tick's keys held; clicks and turns are lost.
        late = torch.rand(self.m) < self.late
        held = self.last.clone()
        held[:, 4], held[:, 5], held[:, 6], held[:, 8], held[:, 9] = 0, 0, 0, 5, 5
        keys = torch.where(late[:, None], held, action)

        self._hands(keys)
        yaw0, pitch0 = self.yaw, self.pitch
        self.yaw = self.yaw + torch.tensor(YAW_BINS)[keys[:, 8]]
        self.pitch = (self.pitch + torch.tensor(PITCH_BINS)[keys[:, 9]]).clamp(-90, 90)
        self._steer(keys, grapple, late, yaw0, pitch0)
        # Clicks resolve in a random order between the two arena sides.
        first = torch.rand(self.n) < 0.5
        side = torch.cat([first, ~first])
        clicks = keys[:, 6] == 1
        self._attack(clicks & side, dealt)
        self._attack(clicks & ~side, dealt)
        self._use(keys, dealt)

        before = self.pos.clone()
        self._move(keys)
        self._projectiles(dealt)
        self._charge(before, dealt)

        # Held item attributes catch up only now, after this tick's clicks: switching and
        # clicking in the same tick therefore keeps the old item's damage and cooldown.
        changed = self.slot != self.attr_slot
        self.attr_slot = self.slot.clone()
        self.ticker[changed] = 0.0

        eaten = (self.use_kind == USE_APPLE) & (self.use_ticks >= 32)
        if eaten.any():
            self.absorption = torch.where(eaten, self.absorption.clamp(min=4.0), self.absorption)
            self.regen = torch.where(eaten, self.regen.clamp(min=100.0), self.regen)
            self.food = torch.where(eaten, (self.food + 13.0).clamp(max=40.0), self.food)
            self.apples -= eaten.float()
            self.stats["apples_eaten"] += eaten.float()
            self.use_kind[eaten], self.use_ticks[eaten] = USE_NONE, 0.0
        healing = (self.regen > 0) & ((self.regen.long() % 25) == 0) & (self.health > 0)
        self.health = torch.where(healing, (self.health + 1).clamp(max=MAX_HEALTH), self.health)
        burning = torch.nonzero((self.burn > 0) & ((self.burn.long() % 20) == 0)
                                & (self.fire_resist <= 0)).flatten()
        self._direct(burning, torch.full((len(burning),), PROTECTION))
        for timer in (self.regen, self.burn, self.fire_resist, self.buff, self.speed_buff):
            timer.sub_(1).clamp_(min=0)

        self.history = torch.cat([self.pos[None].clone(), self.history[:-1]])
        self.last = keys.clone()
        self.age += 1

        n = self.n
        dead = self.health <= 0.0
        apart = (self.pos[:n] - self.pos[n:]).norm(dim=1) > 60.0
        done = dead[:n] | dead[n:] | (self.age >= self.max_ticks) | apart
        winner = dead[n:].float() - dead[:n].float()
        return dealt, done, winner
