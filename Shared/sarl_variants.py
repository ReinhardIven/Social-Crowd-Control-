"""Network and training options for the SARL notebook."""
from dataclasses import dataclass
import json
import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class Training:
    model: str = 'paper'
    expert: str = 'orca'
    il_episodes: int = 3000
    epochs: int = 50
    il_lr: float = .01
    il_batch: int = 100
    cosine: bool = False
    rl_episodes: int = 10000
    rl_lr: float = .001
    rl_batch: int = 100
    gamma: float = .9
    normalize_discount: bool = True
    preferred_speed: float = .8
    epsilon_start: float = .5
    epsilon_end: float = .1
    decay: int = 5000
    seed_replay: bool = True
    capacity: int = 60000
    warmup: int = 2000
    updates: int = 6
    target_every: int = 20
    validate_every: int = 150
    seed: int = 42
    scenario_seed: int = 2026
    orca_horizon: float = 5.
    tuned_orca: bool = False
    navigation_shaping: bool = False

    @property
    def shaped(self):
        return self.tuned_orca or self.navigation_shaping

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text())
        # Compatibility with checkpoints written before the trainer was renamed.
        if "experiment_b" in data:
            data["tuned_orca"] = data.pop("experiment_b")
        return cls(**data)

    @classmethod
    def current(cls):
        return cls(model='current', expert='field', il_episodes=500, epochs=20,
                   il_lr=.001, il_batch=256, cosine=True, rl_episodes=1500,
                   rl_lr=.0001, rl_batch=128, gamma=.97, normalize_discount=False,
                   epsilon_start=.25, epsilon_end=.02, decay=1104, seed_replay=False)

    def __post_init__(self):
        if self.model not in ('paper', 'current') or self.expert not in ('orca', 'field'):
            raise ValueError('Unknown model or expert')
        if not (0 <= self.epsilon_end <= self.epsilon_start <= 1 and 0 < self.gamma <= 1):
            raise ValueError('Invalid exploration or discount')
        if min(self.il_episodes, self.epochs, self.il_lr, self.rl_lr, self.il_batch,
               self.rl_batch, self.decay, self.updates, self.target_every, self.validate_every,
               self.preferred_speed, self.orca_horizon) <= 0 or min(self.rl_episodes, self.warmup) < 0:
            raise ValueError('Invalid training count, speed or rate')
        if self.capacity < max(self.warmup, self.rl_batch):
            raise ValueError('Replay capacity too small')

    def discount(self, dt):
        return self.gamma ** (dt * self.preferred_speed if self.normalize_discount else 1)

    def epsilon(self, episode):
        return self.epsilon_start + min(1., episode / self.decay) * (self.epsilon_end - self.epsilon_start)


def mlp(*sizes, linear_output=False):
    layers = []
    for a, b in zip(sizes, sizes[1:]):
        layers.extend([nn.Linear(a, b), nn.ReLU()])
    return nn.Sequential(*(layers[:-1] if linear_output else layers))


class PaperValueNet(nn.Module):
    """Chen et al. §III, SARL without local maps. Convert project inputs to Eq. 3."""
    def __init__(self, speed, radius, human_radius):
        super().__init__()
        self.speed, self.radius, self.human_radius = speed, radius, human_radius
        self.embedding = mlp(12, 150, 100)
        self.interaction = mlp(100, 100, 50)
        self.attention = mlp(200, 100, 100, 1, linear_output=True)
        self.value = mlp(55, 150, 100, 100, 1, linear_output=True)

    def forward(self, robot, pairs):
        d, c, s, v = robot.unbind(-1)
        state = torch.stack([6*d, torch.full_like(d, self.speed), c*v, -s*v,
                             torch.full_like(d, self.radius)], -1)
        x, y, vx, vy, dist = pairs.unbind(-1)
        valid = dist < 9
        c, s = c[:, None], s[:, None]
        vx, vy = 1.5*vx + v[:, None], 1.5*vy
        people = torch.stack([4*(c*x+s*y), 4*(c*y-s*x), c*vx+s*vy, c*vy-s*vx,
                              torch.full_like(x, self.human_radius), 4*dist,
                              torch.full_like(x, self.radius+self.human_radius)], -1)
        e = self.embedding(torch.cat([state[:, None].expand(-1, x.size(1), -1), people], -1))
        mean = (e * valid[..., None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        scores = self.attention(torch.cat([e, mean[:, None].expand_as(e)], -1)).squeeze(-1)
        weights = scores.masked_fill(~valid, -1e9).softmax(1) * valid
        crowd = (weights[..., None] * self.interaction(e)).sum(1)
        return self.value(torch.cat([state, crowd], -1)).squeeze(-1), weights
from Shared.sarl_sim import orca_teacher
