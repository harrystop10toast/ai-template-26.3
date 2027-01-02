"""
Learned pearl grapples: an aim network, and a gate on the policy that says which throws use it.

Every tick the policy picks its keys as before. The gate is one more two-way output of the same
network. When the gate says "grapple" and the policy's own keys throw a pearl, the turn comes from
the aim network instead of the yaw and pitch keys, limited to 90 degrees like any other turn.
The game applies that reply on the following tick, and training leads the aim for that delay. Nothing here chooses when to throw, which item to hold, or what to do next, and
there is no ballistic solver: the aim is a network fitted in training (train_grapple_aim.py).

A checkpoint is an ordinary SB3 zip carrying two extra weight sets, so PPO.load still reads it.
"""
from __future__ import annotations

import math

import torch
from stable_baselines3 import PPO
from torch import nn

from arsenal_sim import ACTION_DIMS, EYE

AIM_INPUTS = 17


class AimNet(nn.Module):
    """Where to look so a pearl thrown now meets the opponent."""

    def __init__(self, width: int = 256):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(AIM_INPUTS, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(yaw off the straight line, pitch off the straight line), in degrees."""
        return self.body(x) * torch.tensor([45.0, 45.0], device=x.device)


def aim_inputs(state: dict[str, torch.Tensor]):
    """Inputs in the frame of the straight line to the opponent, and that line's yaw and pitch."""
    rel, vel, opp = state["rel"], state["vel"], state["opp_vel"]
    on_ground, opp_ground = state["on_ground"].bool(), state["opp_on_ground"].bool()
    flat = torch.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2).clamp(min=0.05)
    bearing = torch.atan2(-rel[:, 0], rel[:, 2])
    fx, fz = -torch.sin(bearing), torch.cos(bearing)
    lift = rel[:, 1] + 0.9 - (EYE - 0.1)
    elevation = torch.atan2(lift, flat)
    height, opp_height = state["height"].clamp(min=0.0), state["opp_height"].clamp(min=0.0)
    dist = torch.sqrt(flat ** 2 + lift ** 2)
    columns = torch.stack([
        flat / 10.0, torch.log1p(flat), rel[:, 1] / 10.0, dist / 10.0, 1.0 / (dist + 1.0),
        elevation,
        (opp[:, 0] * fx + opp[:, 2] * fz) * 2.0, (opp[:, 0] * fz - opp[:, 2] * fx) * 2.0,
        opp[:, 1] * 2.0,
        (vel[:, 0] * fx + vel[:, 2] * fz) * 2.0, (vel[:, 0] * fz - vel[:, 2] * fx) * 2.0,
        vel[:, 1] * 2.0 * (~on_ground), on_ground.float(), opp_ground.float(),
        height / 10.0, opp_height / 10.0, torch.log1p(opp_height),
    ], 1).clamp(-10.0, 10.0)
    return columns, torch.rad2deg(bearing), -torch.rad2deg(elevation)


def make_aimer(net: AimNet):
    """The function ArsenalSim.aimer and live play call: state -> (yaw, pitch) to look at."""
    net = net.to("cpu").eval()

    @torch.no_grad()
    def aimer(state):
        x, yaw, pitch = aim_inputs(state)
        off = net(x)
        return yaw + off[:, 0], (pitch + off[:, 1]).clamp(-90.0, 90.0)

    return aimer


class Fighter:
    """A policy, plus the grapple gate and aim network if the checkpoint has them."""

    def __init__(self, policy, gate: nn.Linear | None = None, aim: AimNet | None = None):
        self.policy, self.gate, self.aim = policy.eval(), gate, aim
        self.aimer = make_aimer(aim) if aim is not None else None

    @classmethod
    def load(cls, path) -> "Fighter":
        model = PPO.load(str(path), device="cpu")
        head, aim = getattr(model, "grapple_head", None), getattr(model, "grapple_aim", None)
        if head is None or aim is None:
            return cls(model.policy)
        gate = nn.Linear(head["weight"].shape[1], 2)
        gate.load_state_dict(head)
        net = AimNet()
        net.load_state_dict(aim)
        return cls(model.policy, gate.eval(), net.eval())

    @torch.no_grad()
    def act(self, obs: torch.Tensor, temperature: float = 0.3, grapples: bool = True):
        """(2D keys, grapple flags). temperature 0 takes the most likely choice."""
        latent = self.policy.mlp_extractor.forward_actor(obs[:, :self.policy.observation_space.shape[0]])
        parts = list(torch.split(self.policy.action_net(latent), ACTION_DIMS, dim=1))
        if self.gate is not None and grapples:
            parts.append(self.gate(latent))
        picks = []
        for logits in parts:
            if temperature > 0.0:
                noise = -torch.log(-torch.log(torch.rand_like(logits).clamp(1e-9, 1 - 1e-7)))
                logits = logits / temperature + noise
            picks.append(logits.argmax(1))
        flags = (picks[len(ACTION_DIMS)] if len(picks) > len(ACTION_DIMS)
                 else torch.zeros(len(obs), dtype=torch.long))
        return torch.stack(picks[:len(ACTION_DIMS)], 1), flags.bool()


def wrap_degrees(angle: float) -> float:
    return math.remainder(angle, 360.0)
