import torch
import torch.nn as nn
from torch.distributions import Normal


class Actor(nn.Module):
    def __init__(self, obs_dim, coord_dim=2, action_dim=1, hidden_dim=256):
        super(Actor, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + coord_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh()
        )
        # Fixed initial std — will be annealed externally by training loop
        self.action_dim = action_dim

    def forward(self, obs, std=0.5):
        mean = self.net(obs)
        std_t = torch.full_like(mean, std)
        return Normal(mean, std_t)

    def get_action(self, obs, std=0.5, deterministic=False):
        dist     = self.forward(obs, std)
        action   = dist.mean if deterministic else dist.rsample()
        action   = action.clamp(-1.0, 1.0)
        log_prob = dist.log_prob(action).sum(-1)
        return action, log_prob


class Critic(nn.Module):
    def __init__(self, global_obs_dim, hidden_dim=256):
        super(Critic, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(global_obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, global_obs):
        return self.net(global_obs)
