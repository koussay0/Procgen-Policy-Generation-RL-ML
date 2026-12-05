# Run with PYTHONPATH=<folder containing ppo_daac_idaac> and the "baselines" package installed.
import torch
ckpt = torch.load("runs/ours/starpilot_s0.pt", map_location="cpu", weights_only=False)
actor_critic, ob_rms = ckpt                 # list of 2: the full model object, and the obs normaliser (may be None)
actor_critic.eval()
# obs: float tensor [B, 3, 64, 64]  (check the preprocessing section of info.md)
# IDAAC / ours (class IDAACnet, has .base = policy net and .value_net):
#   gae, value, action, logp = actor_critic.act(obs, deterministic=True)
#   dist = actor_critic.policy_dist(obs)    # Categorical, dist.logits
#   value = actor_critic.get_value(obs)
# PPO (class PPOnet):
#   value, action, logp = actor_critic.act(obs, deterministic=True)
