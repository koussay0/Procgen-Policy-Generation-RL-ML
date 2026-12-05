import random 
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from ppo_daac_idaac.augment import apply_aug, random_crop
from ppo_daac_idaac.bandit import UCBBandit
from ppo_daac_idaac.model import ProjectionHead

class IDAAC():
    """
    IDAAC
    """
    def __init__(self,
                 actor_critic,
                 order_classifier, 
                 clip_param,
                 ppo_epoch,
                 value_epoch, 
                 value_freq, 
                 num_mini_batch,
                 value_loss_coef,
                 adv_loss_coef,
                 order_loss_coef,
                 entropy_coef,
                 lr=None,
                 eps=None,
                 max_grad_norm=None,
                 use_crop=False,
                 crop_pad=8,
                 actor_consistency=False,
                 critic_consistency=False,
                 actor_cons_coef=0.1,
                 critic_cons_coef=0.1,
                 feat_consistency=False,
                 feat_cons_coef=0.1,
                 feat_proj_dim=64,
                 actor_aug='none',
                 critic_aug='none',
                 aug_select='fixed',
                 ucb_coef=0.5,
                 ucb_arms=None,
                 shift_pad=4,
                 cutout_size=16):

        self.actor_critic = actor_critic

        self.clip_param = clip_param

        self.ppo_epoch = ppo_epoch
        self.value_epoch = value_epoch 
        self.value_freq = value_freq
        self.num_mini_batch = num_mini_batch

        self.value_loss_coef = value_loss_coef
        self.adv_loss_coef = adv_loss_coef
        self.order_loss_coef = order_loss_coef
        self.entropy_coef = entropy_coef

        self.max_grad_norm = max_grad_norm

        # Feature-level consistency. Heads live on the network so they are saved
        # with the checkpoint. Created before the optimizers so they are trained.
        self.feat_consistency = feat_consistency
        self.feat_cons_coef = feat_cons_coef
        self.actor_aug = actor_aug
        self.critic_aug = critic_aug
        self.aug_select = aug_select
        self.shift_pad = shift_pad
        self.cutout_size = cutout_size
        self._cur_actor_aug = actor_aug
        self._cur_critic_aug = critic_aug
        self.actor_bandit = None
        self.critic_bandit = None
        if feat_consistency:
            hidden = actor_critic.base.output_size
            dev = next(actor_critic.parameters()).device
            actor_critic.actor_proj = ProjectionHead(hidden, feat_proj_dim).to(dev)
            actor_critic.critic_proj = ProjectionHead(hidden, feat_proj_dim).to(dev)
            if aug_select == 'ucb':
                arms = ucb_arms or ['crop', 'shift', 'cutout', 'color']
                self.actor_bandit = UCBBandit(arms, coef=ucb_coef)
                self.critic_bandit = UCBBandit(arms, coef=ucb_coef)

        self.policy_parameters = list(actor_critic.base.parameters()) + \
            list(actor_critic.dist.parameters())
        self.value_parameters = list(actor_critic.value_net.parameters())
        if feat_consistency:
            self.policy_parameters += list(actor_critic.actor_proj.parameters())
            self.value_parameters += list(actor_critic.critic_proj.parameters())
        
        self.policy_optimizer = optim.Adam(\
            self.policy_parameters, lr=lr, eps=eps)
        self.value_optimizer = optim.Adam(\
            self.value_parameters, lr=lr, eps=eps)

        self.num_policy_updates = 0

        self.order_classifier = order_classifier 
        self.clf_optimizer = optim.Adam(\
            self.order_classifier.parameters(), lr=lr, eps=eps)
        self.bce_loss = nn.BCELoss()

        # Random crop + consistency regularisers (all off by default)
        self.use_crop = use_crop
        self.crop_pad = crop_pad
        self.actor_consistency = use_crop and actor_consistency
        self.critic_consistency = use_crop and critic_consistency
        self.actor_cons_coef = actor_cons_coef
        self.critic_cons_coef = critic_cons_coef
        self.stats = {
            'actor_cons': 0.0, 'critic_cons': 0.0,
            'actor_feat': 0.0, 'critic_feat': 0.0,
        }

    def _augment(self, obs, name):
        return apply_aug(
            name, obs,
            crop_pad=self.crop_pad,
            shift_pad=self.shift_pad,
            cutout_size=self.cutout_size)

    def _proj_cos(self, proj, feat, feat_aug):
        """Cosine distance. Stop-gradient on the original view."""
        target = F.normalize(proj(feat).detach(), dim=-1)
        pred = F.normalize(proj(feat_aug), dim=-1)
        return (1.0 - (pred * target).sum(dim=-1)).mean()

    def _choose_augs(self):
        if self.aug_select == 'ucb':
            self._cur_actor_aug = self.actor_bandit.select()
            self._cur_critic_aug = self.critic_bandit.select()
        else:
            self._cur_actor_aug = self.actor_aug
            self._cur_critic_aug = self.critic_aug

    def update(self, rollouts, mean_return=0.0):
        advantages = rollouts.returns[:-1] - rollouts.value_preds[:-1]
        advantages = (advantages - advantages.mean()) / (
            advantages.std() + 1e-5)

        self.stats = {
            'actor_cons': 0.0, 'critic_cons': 0.0,
            'actor_feat': 0.0, 'critic_feat': 0.0,
        }
        self._choose_augs()

        # Update the Policy Network
        order_acc_epoch = 0 
        order_loss_epoch = 0 
        clf_loss_epoch = 0 
        adv_loss_epoch = 0
        action_loss_epoch = 0
        dist_entropy_epoch = 0
        for e in range(self.ppo_epoch):
            data_generator = rollouts.feed_forward_generator(
                advantages, self.num_mini_batch)

            for sample in data_generator:
                obs_batch, actions_batch, value_preds_batch, return_batch, \
                    old_action_log_probs_batch, adv_targ, adv_preds_batch, \
                    other_obs_batch, clf_order = sample

                if self.actor_consistency:
                    emb, adv, _, action_log_probs, dist_entropy, dist = \
                        self.actor_critic.evaluate_actions(
                            obs_batch, actions_batch, return_dist=True)
                else:
                    emb, adv, _, action_log_probs, dist_entropy = \
                        self.actor_critic.evaluate_actions(obs_batch, actions_batch)

                other_emb, _, _, _, _ = self.actor_critic.evaluate_actions(
                    other_obs_batch, actions_batch)
                
                emb_concat = torch.cat((emb, other_emb), dim=1)
                
                pred_order_clf = self.order_classifier(emb_concat.detach())
                clf_loss = self.bce_loss(pred_order_clf[:,0], \
                                         clf_order.squeeze().float())
                order_acc = (torch.argmax(pred_order_clf, dim=1) == \
                             clf_order.squeeze()).sum().item() / len(clf_order)
                self.clf_optimizer.zero_grad()
                clf_loss.backward()
                nn.utils.clip_grad_norm_(self.order_classifier.parameters(), \
                                         self.max_grad_norm)
                self.clf_optimizer.step()

                pred_order = self.order_classifier(emb_concat)       
                emb_order = torch.cuda.FloatTensor(size=clf_order.shape).fill_(0.5)
                order_loss = self.bce_loss(pred_order[:,0], emb_order.squeeze())

                ratio = torch.exp(action_log_probs -
                                  old_action_log_probs_batch)
                surr1 = ratio * adv_targ
                surr2 = torch.clamp(ratio, 1.0 - self.clip_param,
                                    1.0 + self.clip_param) * adv_targ
                action_loss = -torch.min(surr1, surr2).mean()

                adv_loss = (adv - adv_targ).pow(2).mean()
                
                # Update actor-critic using both PPO Loss
                self.policy_optimizer.zero_grad()
                policy_loss = (order_loss * self.order_loss_coef +
                    adv_loss * self.adv_loss_coef + 
                    action_loss - 
                    dist_entropy * self.entropy_coef)
                if self.actor_consistency:
                    # KL( pi(.|s) [target, no grad] || pi(.|crop(s)) )
                    aug_dist = self.actor_critic.policy_dist(
                        random_crop(obs_batch, self.crop_pad))
                    actor_cons_loss = F.kl_div(
                        aug_dist.logits, dist.probs.detach(), reduction='batchmean')
                    policy_loss = policy_loss + \
                        self.actor_cons_coef * actor_cons_loss
                    self.stats['actor_cons'] += actor_cons_loss.item()
                if self.feat_consistency and self._cur_actor_aug != 'none':
                    aug_emb = self.actor_critic.actor_embed(
                        self._augment(obs_batch, self._cur_actor_aug))
                    actor_feat = self._proj_cos(
                        self.actor_critic.actor_proj, emb, aug_emb)
                    policy_loss = policy_loss + self.feat_cons_coef * actor_feat
                    self.stats['actor_feat'] += actor_feat.item()
                policy_loss.backward()
                nn.utils.clip_grad_norm_(self.policy_parameters, self.max_grad_norm)
                self.policy_optimizer.step()  

                order_acc_epoch += order_acc   
                order_loss_epoch += order_loss.item()       
                clf_loss_epoch += clf_loss.item()       
                adv_loss_epoch += adv_loss.item()
                action_loss_epoch += action_loss.item()
                dist_entropy_epoch += dist_entropy.item()
        
        num_policy_updates = self.ppo_epoch * self.num_mini_batch

        order_acc_epoch /= num_policy_updates
        order_loss_epoch /= num_policy_updates
        clf_loss_epoch /= num_policy_updates
        adv_loss_epoch /= num_policy_updates
        action_loss_epoch /= num_policy_updates
        dist_entropy_epoch /= num_policy_updates
        
        # Update the Value Network
        value_updated = self.num_policy_updates % self.value_freq == 0
        if value_updated:
            value_loss_epoch = 0
            for e in range(self.value_epoch):
                data_generator = rollouts.feed_forward_generator(
                    advantages, self.num_mini_batch)

                for sample in data_generator:
                    obs_batch, actions_batch, value_preds_batch, return_batch, \
                        old_action_log_probs_batch, adv_targ, adv_preds_batch, \
                        other_obs_batch, order = sample
                    
                    _, _, values, _, _ = self.actor_critic.evaluate_actions(
                        obs_batch, actions_batch)                            

                    value_pred_clipped = value_preds_batch + \
                        (values - value_preds_batch).clamp(-self.clip_param, \
                                                           self.clip_param)
                    value_losses = (values - return_batch).pow(2)
                    value_losses_clipped = (value_pred_clipped - return_batch).pow(2)
                    value_loss = 0.5 * torch.max(value_losses,
                                                    value_losses_clipped).mean()

                    # Update the value network
                    self.value_optimizer.zero_grad()
                    value_total = value_loss
                    if self.critic_consistency:
                        # MSE( V(crop(s)), V(s) [target, no grad] )
                        aug_values = self.actor_critic.get_value(
                            random_crop(obs_batch, self.crop_pad))
                        critic_cons_loss = (aug_values - values.detach()).pow(2).mean()
                        value_total = value_total + self.critic_cons_coef * critic_cons_loss
                        self.stats['critic_cons'] += critic_cons_loss.item()
                    if self.feat_consistency and self._cur_critic_aug != 'none':
                        critic_emb = self.actor_critic.critic_embed(obs_batch)
                        critic_aug = self.actor_critic.critic_embed(
                            self._augment(obs_batch, self._cur_critic_aug))
                        critic_feat = self._proj_cos(
                            self.actor_critic.critic_proj, critic_emb, critic_aug)
                        value_total = value_total + self.feat_cons_coef * critic_feat
                        self.stats['critic_feat'] += critic_feat.item()
                    value_total.backward()
                    nn.utils.clip_grad_norm_(self.value_parameters, \
                                             self.max_grad_norm)
                    self.value_optimizer.step()  
                                    
                    value_loss_epoch += value_loss.item()

            num_value_updates = self.value_epoch * self.num_mini_batch
            value_loss_epoch /= num_value_updates
            self.prev_value_loss_epoch = value_loss_epoch 
            
        else:
            value_loss_epoch = self.prev_value_loss_epoch 

        self.stats['actor_cons'] /= num_policy_updates
        self.stats['actor_feat'] /= num_policy_updates
        value_updates = self.value_epoch * self.num_mini_batch
        self.stats['critic_cons'] /= value_updates
        self.stats['critic_feat'] /= value_updates
        self.stats['actor_aug'] = self._cur_actor_aug
        self.stats['critic_aug'] = self._cur_critic_aug

        if self.aug_select == 'ucb':
            self.actor_bandit.update(self._cur_actor_aug, mean_return)
            if value_updated:
                import os as _os
                if _os.environ.get("CRITIC_BANDIT_REWARD") == "valloss":
                    ema = getattr(self, "_vl_ema", None)
                    ema = value_loss_epoch if ema is None else ema
                    crit_reward = -value_loss_epoch / (ema + 1e-8)
                    self._vl_ema = 0.9 * ema + 0.1 * value_loss_epoch
                    self.critic_bandit.update(self._cur_critic_aug, crit_reward)
                else:
                    self.critic_bandit.update(self._cur_critic_aug, mean_return)

        self.num_policy_updates += 1
        return order_acc_epoch, order_loss_epoch, clf_loss_epoch, \
            adv_loss_epoch, value_loss_epoch, action_loss_epoch, \
            dist_entropy_epoch
