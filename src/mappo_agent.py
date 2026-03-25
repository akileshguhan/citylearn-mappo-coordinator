import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from mappo_model import Actor, Critic


class MAPPOAgent:
    """
    MAPPO Agent — one per building.
    Actor takes LOCAL obs + coordinator signal (obs_dim + coord_dim).
    Critic takes GLOBAL obs (all augmented obs concatenated).
    """

    def __init__(self, agent_id, obs_dim, global_obs_dim, action_dim=1,
                 coord_dim=2, lr=3e-4, gamma=0.99, lam=0.95, clip_eps=0.2,
                 entropy_coef=0.01, n_epochs=10, batch_size=64,
                 hidden_dim=256, device="cpu"):

        self.agent_id     = agent_id
        self.gamma        = gamma
        self.lam          = lam
        self.clip_eps     = clip_eps
        self.entropy_coef = entropy_coef
        self.n_epochs     = n_epochs
        self.batch_size   = batch_size
        self.device       = torch.device(device)

        # Actor input = obs_dim + coord_dim (handled inside Actor)
        self.actor  = Actor(obs_dim, coord_dim, action_dim,
                            hidden_dim).to(self.device)
        self.critic = Critic(global_obs_dim, hidden_dim).to(self.device)

        self.actor_optim  = optim.Adam(self.actor.parameters(),  lr=lr)
        self.critic_optim = optim.Adam(self.critic.parameters(), lr=lr)

    @torch.no_grad()
    def select_action(self, obs_augmented, std=0.5, deterministic=False):
        """obs_augmented = local obs + coord signal, already concatenated."""
        obs_t            = torch.FloatTensor(obs_augmented).unsqueeze(0).to(self.device)
        action, log_prob = self.actor.get_action(obs_t, std=std, deterministic=deterministic)
        return action.squeeze().cpu().numpy(), log_prob.squeeze().cpu().item()

    @torch.no_grad()
    def get_value(self, global_obs_augmented):
        """global_obs_augmented = all 5 augmented obs concatenated."""
        g_t = torch.FloatTensor(global_obs_augmented).unsqueeze(0).to(self.device)
        return self.critic(g_t).squeeze().cpu().item()

    def update(self, trajectory, std=0.5):
        obs           = torch.FloatTensor(trajectory["obs"]).to(self.device)
        actions       = torch.FloatTensor(trajectory["actions"]).to(self.device)
        old_log_probs = torch.FloatTensor(trajectory["log_probs"]).to(self.device)
        global_obs    = torch.FloatTensor(trajectory["global_obs"]).to(self.device)
        rewards       = trajectory["rewards"]
        values        = trajectory["values"]
        dones         = trajectory["dones"]

        next_value          = self.get_value(trajectory["global_obs"][-1])
        advantages, returns = self._compute_gae(rewards, values, next_value, dones)
        advantages          = torch.FloatTensor(advantages).to(self.device)
        returns             = torch.FloatTensor(returns).to(self.device)
        advantages          = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        T = len(rewards)
        actor_losses, critic_losses, entropies = [], [], []

        for _ in range(self.n_epochs):
            indices = np.random.permutation(T)
            for start in range(0, T, self.batch_size):
                idx = indices[start:start + self.batch_size]
                if len(idx) < 2:
                    continue

                dist          = self.actor.forward(obs[idx], std=std)
                new_log_probs = dist.log_prob(actions[idx]).sum(-1)
                new_log_probs = new_log_probs.clamp(-10.0, 2.0)
                ratio         = torch.exp(new_log_probs - old_log_probs[idx])
                surr1         = ratio * advantages[idx]
                surr2         = torch.clamp(ratio, 1 - self.clip_eps,
                                            1 + self.clip_eps) * advantages[idx]
                actor_loss    = -torch.min(surr1, surr2).mean()
                entropy       = dist.entropy().mean()


                value_pred     = self.critic(global_obs[idx]).squeeze()
                value_pred_old = returns[idx] - advantages[idx]   # approximate old values
                value_clipped  = value_pred_old + torch.clamp(
                      value_pred - value_pred_old, -self.clip_eps, self.clip_eps)
                critic_loss    = torch.max(
                     nn.MSELoss()(value_pred, returns[idx]),
                     nn.MSELoss()(value_clipped, returns[idx])
                 )

                total_loss = actor_loss + 0.5 * critic_loss

                self.actor_optim.zero_grad()
                self.critic_optim.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(),  0.3)
                nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.actor_optim.step()
                self.critic_optim.step()

                actor_losses.append(actor_loss.item())
                critic_losses.append(critic_loss.item())
                entropies.append(entropy.item())

        return {
            "actor_loss" : float(np.mean(actor_losses)),
            "critic_loss": float(np.mean(critic_losses)),
            "entropy"    : float(np.mean(entropies)),
        }

    def _compute_gae(self, rewards, values, next_value, dones):
        T          = len(rewards)
        advantages = np.zeros(T, dtype=np.float32)
        last_gae   = 0.0
        values_ext = np.append(values, next_value)

        for t in reversed(range(T)):
            not_done      = 1.0 - dones[t]
            delta         = rewards[t] + self.gamma * values_ext[t+1] * not_done - values_ext[t]
            last_gae      = delta + self.gamma * self.lam * not_done * last_gae
            advantages[t] = last_gae

        return advantages, advantages + values

    def save(self, path):
        torch.save({
            "actor" : self.actor.state_dict(),
            "critic": self.critic.state_dict(),
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        print(f"Agent {self.agent_id} loaded from {path}")
