#!/usr/bin/env python3
"""
Carries a trained spear / mace bot over to a longer observation and/or wider MLP via
function-preserving Net2WiderNet (Chen et al., ICLR 2016) so policy logits and value
predictions remain preserved on step 0 while adding fresh hidden capacity.

    ./venv/bin/python3 examples/grow_model.py OLD.zip NEW.zip [--width 384] [--noise 1e-3]
"""
import argparse

import torch
from stable_baselines3 import PPO

from arsenal_sim import ACTION_DIMS
from train_arsenal import SelfPlay


def widen_linear_pair(w_in, b_in, w_next, new_h: int, noise: float = 0.0):
    """Exact Net2WiderNet: duplicates random units from [0..old_h) into [old_h..new_h) and
    splits outgoing weights in w_next by replication count so downstream outputs are exact."""
    old_h = w_in.shape[0]
    if new_h == old_h:
        return w_in.clone(), b_in.clone(), w_next.clone()
    assert new_h > old_h
    extra = new_h - old_h
    # Deterministic spread across existing neurons (first `extra` neurons replicated once each)
    src = torch.arange(extra) % old_h
    counts = torch.ones(old_h)
    for s in src.tolist():
        counts[s] += 1.0

    # Widen incoming layer (rows)
    w_in_new = torch.cat([w_in, w_in[src].clone()], dim=0)
    b_in_new = torch.cat([b_in, b_in[src].clone()], dim=0)
    if noise > 0.0:
        w_in_new[old_h:] += torch.randn_like(w_in_new[old_h:]) * noise

    # Widen outgoing layer (cols) and divide by replication count
    scale_orig = 1.0 / counts
    scale_dup = 1.0 / counts[src]
    w_next_new = torch.cat([w_next * scale_orig[None, :], w_next[:, src] * scale_dup[None, :]], dim=1)
    return w_in_new, b_in_new, w_next_new


def grow_branch(sd_old: dict, sd_new: dict, prefix: str, head_key: str,
                old_in: int, new_in: int, new_w: int, noise: float):
    """Transfers 2-layer MLP branch (`policy_net` + `action_net` or `value_net` + `value_net`)."""
    k0w, k0b = f"mlp_extractor.{prefix}.0.weight", f"mlp_extractor.{prefix}.0.bias"
    k2w, k2b = f"mlp_extractor.{prefix}.2.weight", f"mlp_extractor.{prefix}.2.bias"
    khw, khb = f"{head_key}.weight", f"{head_key}.bias"

    # 1. Pad input dimension with zeros for appended tactical observations
    w0 = torch.zeros(sd_old[k0w].shape[0], new_in, dtype=sd_old[k0w].dtype)
    w0[:, :old_in] = sd_old[k0w]
    b0 = sd_old[k0b].clone()
    w2 = sd_old[k2w].clone()
    b2 = sd_old[k2b].clone()
    wh = sd_old[khw].clone()
    bh = sd_old[khb].clone()

    # 2. Function-preserving Net2WiderNet across layer 0 -> layer 2 -> head
    w0, b0, w2 = widen_linear_pair(w0, b0, w2, new_w, noise=noise)
    w2, b2, wh = widen_linear_pair(w2, b2, wh, new_w, noise=noise)

    sd_new[k0w], sd_new[k0b] = w0, b0
    sd_new[k2w], sd_new[k2b] = w2, b2
    sd_new[khw], sd_new[khb] = wh, bh


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("old_path")
    ap.add_argument("new_path")
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--noise", type=float, default=1e-3,
                    help="tiny symmetry-breaking noise on duplicated units (0 = exact bit-identical)")
    args = ap.parse_args()

    torch.manual_seed(7)
    old = PPO.load(args.old_path, device="cpu")
    env = SelfPlay(64)
    new_in = env.observation_space.shape[0]
    old_in = old.observation_space.shape[0]

    new = PPO("MlpPolicy", env, device="cpu", n_steps=64, batch_size=16384, n_epochs=3,
              gamma=0.995, gae_lambda=0.95, ent_coef=old.ent_coef, learning_rate=2.5e-4,
              policy_kwargs={"net_arch": [args.width, args.width]})

    sd_old = old.policy.state_dict()
    sd_new = new.policy.state_dict()

    # Verify exact preservation first with noise=0, then apply tiny symmetry-breaking noise.
    grow_branch(sd_old, sd_new, "policy_net", "action_net", old_in, new_in, args.width, noise=0.0)
    grow_branch(sd_old, sd_new, "value_net", "value_net", old_in, new_in, args.width, noise=0.0)
    new.policy.load_state_dict(sd_new)

    with torch.no_grad():
        test_obs = torch.randn(128, new_in)
        l_old = old.policy.action_net(old.policy.mlp_extractor.forward_actor(test_obs[:, :old_in]))
        l_new = new.policy.action_net(new.policy.mlp_extractor.forward_actor(test_obs))
        v_old = old.policy.value_net(old.policy.mlp_extractor.forward_critic(test_obs[:, :old_in]))
        v_new = new.policy.value_net(new.policy.mlp_extractor.forward_critic(test_obs))
        print(f"Exact Net2WiderNet check (noise=0): max|logit_diff|={(l_new - l_old).abs().max().item():.2e}, "
              f"max|val_diff|={(v_new - v_old).abs().max().item():.2e}", flush=True)

    if args.noise > 0.0:
        grow_branch(sd_old, sd_new, "policy_net", "action_net", old_in, new_in, args.width, noise=args.noise)
        grow_branch(sd_old, sd_new, "value_net", "value_net", old_in, new_in, args.width, noise=args.noise)
        new.policy.load_state_dict(sd_new)
        with torch.no_grad():
            l_new2 = new.policy.action_net(new.policy.mlp_extractor.forward_actor(test_obs))
            print(f"With symmetry noise={args.noise}: max|logit_diff|={(l_new2 - l_old).abs().max().item():.4e}",
                  flush=True)

    new.num_timesteps = old.num_timesteps
    new.save(args.new_path)
    print(f"Saved {args.new_path} | obs {old_in} -> {new_in} | net_arch -> [{args.width}, {args.width}]", flush=True)


if __name__ == "__main__":
    main()
