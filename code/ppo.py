import random 
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from ppo_daac_idaac.augment import random_crop

class PPO():
    """
    PPO
    """
    def __init__(self,
                 actor_critic,
                 clip_param,
                 ppo_epoch,
                 num_mini_batch,
                 value_loss_coef,
                 entropy_coef,
                 lr=None,
                 eps=None,
                 max_grad_norm=None,
                 use_crop=False,
                 crop_pad=8,
                 actor_consistency=False,
                 critic_consistency=False,
                 actor_cons_coef=0.1,
                 critic_cons_coef=0.1):

        self.actor_critic = actor_critic

        self.clip_param = clip_param
        self.ppo_epoch = ppo_epoch
        self.num_mini_batch = num_mini_batch

        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef

        self.max_grad_norm = max_grad_norm

        self.optimizer = optim.Adam(actor_critic.parameters(), lr=lr, eps=eps)

        # Random crop + consistency regularisers (off by default)
        self.use_crop = use_crop
        self.crop_pad = crop_pad
        self.actor_consistency = use_crop and actor_consistency
        self.critic_consistency = use_crop and critic_consistency
        self.actor_cons_coef = actor_cons_coef
        self.critic_cons_coef = critic_cons_coef
        self.stats = {'actor_cons': 0.0, 'critic_cons': 0.0}
        
    def update(self, rollouts):
        advantages = rollouts.returns[:-1] - rollouts.value_preds[:-1]
        advantages = (advantages - advantages.mean()) / (
            advantages.std() + 1e-5)

        self.stats = {'actor_cons': 0.0, 'critic_cons': 0.0}
        value_loss_epoch = 0
        action_loss_epoch = 0
        dist_entropy_epoch = 0

        for e in range(self.ppo_epoch):
            data_generator = rollouts.feed_forward_generator(
                advantages, self.num_mini_batch)

            for sample in data_generator:
                obs_batch, actions_batch, value_preds_batch, return_batch, \
                    old_action_log_probs_batch, adv_targ = sample

                if self.use_crop:
                    ac = self.actor_critic
                    values, feats = ac.base(obs_batch)
                    dist = ac.dist(feats)
                    action_log_probs = dist.log_probs(actions_batch)
                    dist_entropy = dist.entropy().mean()
                else:
                    values, action_log_probs, dist_entropy = self.actor_critic.evaluate_actions(
                        obs_batch, actions_batch)
                    
                ratio = torch.exp(action_log_probs -
                                  old_action_log_probs_batch)
                surr1 = ratio * adv_targ
                surr2 = torch.clamp(ratio, 1.0 - self.clip_param,
                                    1.0 + self.clip_param) * adv_targ
                action_loss = -torch.min(surr1, surr2).mean()

                value_pred_clipped = value_preds_batch + \
                    (values - value_preds_batch).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - return_batch).pow(2)
                value_losses_clipped = (
                    value_pred_clipped - return_batch).pow(2)
                value_loss = 0.5 * torch.max(value_losses,
                                                value_losses_clipped).mean()
                
                # Update actor-critic using both PPO Loss
                self.optimizer.zero_grad()
                loss = (value_loss * self.value_loss_coef + action_loss -
                    dist_entropy * self.entropy_coef)
                if self.use_crop:
                    aug_values, aug_feats = ac.base(random_crop(obs_batch, self.crop_pad))
                    if self.actor_consistency:
                        aug_dist = ac.dist(aug_feats)
                        a_cons = F.kl_div(aug_dist.logits, dist.probs.detach(),
                                          reduction='batchmean')
                        loss = loss + self.actor_cons_coef * a_cons
                        self.stats['actor_cons'] += a_cons.item()
                    if self.critic_consistency:
                        c_cons = (aug_values - values.detach()).pow(2).mean()
                        loss = loss + self.critic_cons_coef * c_cons
                        self.stats['critic_cons'] += c_cons.item()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor_critic.parameters(),
                                        self.max_grad_norm)
                self.optimizer.step()  
                                
                value_loss_epoch += value_loss.item()
                action_loss_epoch += action_loss.item()
                dist_entropy_epoch += dist_entropy.item()

        num_updates = self.ppo_epoch * self.num_mini_batch
        self.stats['actor_cons'] /= num_updates
        self.stats['critic_cons'] /= num_updates

        value_loss_epoch /= num_updates
        action_loss_epoch /= num_updates
        dist_entropy_epoch /= num_updates

        return value_loss_epoch, action_loss_epoch, dist_entropy_epoch
