from __future__ import annotations

import csv
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Iterable, List, NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .gridworld import Gridworld


class Transition(NamedTuple):
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer: Deque[Transition] = deque(maxlen=capacity)

    def push(self, transition: Transition) -> None:
        self.buffer.append(transition)

    def sample(self, batch_size: int) -> List[Transition]:
        return random.sample(self.buffer, batch_size)

    def __len__(self) -> int:
        return len(self.buffer)


class PrioritizedReplayBuffer:
    def __init__(self, capacity: int, alpha: float = 0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.buffer: List[Transition] = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.position = 0

    def push(self, transition: Transition) -> None:
        max_priority = float(self.priorities.max()) if self.buffer else 1.0
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[self.position] = transition
        self.priorities[self.position] = max_priority
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size: int, beta: float = 0.4):
        priorities = self.priorities[: len(self.buffer)] ** self.alpha
        probs = priorities / priorities.sum()
        indices = np.random.choice(len(self.buffer), batch_size, p=probs)
        samples = [self.buffer[i] for i in indices]
        weights = (len(self.buffer) * probs[indices]) ** (-beta)
        weights = weights / weights.max()
        return samples, indices, torch.tensor(weights, dtype=torch.float32)

    def update_priorities(self, indices: Iterable[int], priorities: np.ndarray) -> None:
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = float(abs(priority) + 1e-5)

    def __len__(self) -> int:
        return len(self.buffer)


class QNetwork(nn.Module):
    """Naive/Basic DQN network.

    This is the baseline model used when `TrainConfig.agent == "dqn"`.
    Double DQN reuses this architecture but changes the target calculation.
    Dueling DQN and Rainbow use separate network classes.
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DuelingQNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.feature = nn.Sequential(nn.Linear(state_dim, hidden_dim), nn.ReLU())
        self.value = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
        self.advantage = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature(x)
        value = self.value(features)
        advantage = self.advantage(features)
        return value + advantage - advantage.mean(dim=1, keepdim=True)


class RainbowNetwork(nn.Module):
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
        atoms: int = 51,
        v_min: float = -10,
        v_max: float = 10,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.atoms = atoms
        self.register_buffer("support", torch.linspace(v_min, v_max, atoms))
        self.feature = nn.Sequential(nn.Linear(state_dim, hidden_dim), nn.ReLU())
        self.value = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, atoms))
        self.advantage = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, action_dim * atoms)
        )

    def dist(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature(x)
        value = self.value(features).view(-1, 1, self.atoms)
        advantage = self.advantage(features).view(-1, self.action_dim, self.atoms)
        logits = value + advantage - advantage.mean(dim=1, keepdim=True)
        return F.softmax(logits, dim=2).clamp(min=1e-5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dist = self.dist(x)
        return torch.sum(dist * self.support, dim=2)


@dataclass
class TrainConfig:
    agent: str = "dqn"
    mode: str = "static"
    episodes: int = 300
    max_steps: int = 40
    batch_size: int = 64
    gamma: float = 0.95
    lr: float = 1e-3
    buffer_size: int = 5000
    min_buffer: int = 128
    target_update: int = 25
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.992
    seed: int = 7
    grad_clip: float = 10.0
    hidden_dim: int = 128
    output_dir: str = "runs"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_network(agent: str, state_dim: int, action_dim: int, hidden_dim: int) -> nn.Module:
    if agent == "dueling":
        return DuelingQNetwork(state_dim, action_dim, hidden_dim)
    if agent == "rainbow":
        return RainbowNetwork(state_dim, action_dim, hidden_dim)
    # `dqn` is the Naive/Basic DQN baseline. `double` intentionally uses the
    # same network and improves only the target action selection/evaluation.
    return QNetwork(state_dim, action_dim, hidden_dim)


def batch_to_tensors(batch: List[Transition]):
    states = torch.tensor(np.stack([t.state for t in batch]), dtype=torch.float32)
    actions = torch.tensor([t.action for t in batch], dtype=torch.long)
    rewards = torch.tensor([t.reward for t in batch], dtype=torch.float32)
    next_states = torch.tensor(np.stack([t.next_state for t in batch]), dtype=torch.float32)
    dones = torch.tensor([t.done for t in batch], dtype=torch.float32)
    return states, actions, rewards, next_states, dones


def optimize_dqn(policy_net, target_net, optimizer, batch, config: TrainConfig) -> float:
    states, actions, rewards, next_states, dones = batch_to_tensors(batch)
    q_values = policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        if config.agent in {"double", "dueling"}:
            next_actions = policy_net(next_states).argmax(dim=1)
            next_q = target_net(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
        else:
            next_q = target_net(next_states).max(dim=1).values
        targets = rewards + config.gamma * (1.0 - dones) * next_q
    loss = F.smooth_l1_loss(q_values, targets)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(policy_net.parameters(), config.grad_clip)
    optimizer.step()
    return float(loss.item())


def optimize_rainbow(policy_net: RainbowNetwork, target_net: RainbowNetwork, optimizer, replay, config, beta):
    batch, indices, weights = replay.sample(config.batch_size, beta)
    states, actions, rewards, next_states, dones = batch_to_tensors(batch)
    atoms = policy_net.atoms
    v_min, v_max = float(policy_net.support[0]), float(policy_net.support[-1])
    delta_z = (v_max - v_min) / (atoms - 1)

    with torch.no_grad():
        next_actions = policy_net(next_states).argmax(dim=1)
        next_dist = target_net.dist(next_states)[range(config.batch_size), next_actions]
        target_z = rewards.unsqueeze(1) + config.gamma * (1.0 - dones.unsqueeze(1)) * target_net.support
        target_z = target_z.clamp(v_min, v_max)
        b = (target_z - v_min) / delta_z
        lower = b.floor().long()
        upper = b.ceil().long()
        projected = torch.zeros_like(next_dist)
        offset = torch.linspace(0, (config.batch_size - 1) * atoms, config.batch_size).long().unsqueeze(1)
        lower_weight = upper.float() - b
        upper_weight = b - lower.float()
        exact = upper == lower
        lower_weight[exact] = 1.0
        upper_weight[exact] = 0.0
        projected.view(-1).index_add_(0, (lower + offset).view(-1), (next_dist * lower_weight).view(-1))
        projected.view(-1).index_add_(0, (upper + offset).view(-1), (next_dist * upper_weight).view(-1))

    dist = policy_net.dist(states)[range(config.batch_size), actions]
    per_sample_loss = -(projected * dist.log()).sum(dim=1)
    loss = (per_sample_loss * weights).mean()
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(policy_net.parameters(), config.grad_clip)
    optimizer.step()
    replay.update_priorities(indices, per_sample_loss.detach().numpy())
    return float(loss.item())


def train(config: TrainConfig) -> Path:
    set_seed(config.seed)
    env = Gridworld(mode=config.mode)
    state_dim = env.state().shape[0]
    action_dim = len(env.actions)
    policy_net = make_network(config.agent, state_dim, action_dim, config.hidden_dim)
    target_net = make_network(config.agent, state_dim, action_dim, config.hidden_dim)
    target_net.load_state_dict(policy_net.state_dict())
    optimizer = torch.optim.Adam(policy_net.parameters(), lr=config.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, config.episodes // 3), gamma=0.7)
    replay = PrioritizedReplayBuffer(config.buffer_size) if config.agent == "rainbow" else ReplayBuffer(config.buffer_size)

    epsilon = config.epsilon_start
    rows = []
    global_step = 0
    for episode in range(1, config.episodes + 1):
        state = env.reset(config.mode)
        total_reward = 0.0
        losses = []
        done = False
        optimized = False

        for step in range(1, config.max_steps + 1):
            global_step += 1
            if random.random() < epsilon:
                action = random.randrange(action_dim)
            else:
                with torch.no_grad():
                    q_values = policy_net(torch.tensor(state, dtype=torch.float32).unsqueeze(0))
                    action = int(q_values.argmax(dim=1).item())

            next_state, reward, done, _ = env.step(action)
            replay.push(Transition(state, action, reward, next_state, done))
            state = next_state
            total_reward += reward

            if len(replay) >= max(config.batch_size, config.min_buffer):
                if config.agent == "rainbow":
                    beta = min(1.0, 0.4 + episode / max(1, config.episodes) * 0.6)
                    losses.append(optimize_rainbow(policy_net, target_net, optimizer, replay, config, beta))
                else:
                    losses.append(optimize_dqn(policy_net, target_net, optimizer, replay.sample(config.batch_size), config))
                optimized = True

            if done:
                break

        if episode % config.target_update == 0:
            target_net.load_state_dict(policy_net.state_dict())
        if optimized:
            scheduler.step()
        epsilon = max(config.epsilon_end, epsilon * config.epsilon_decay)
        rows.append(
            {
                "episode": episode,
                "agent": config.agent,
                "mode": config.mode,
                "reward": total_reward,
                "steps": step,
                "done": int(done),
                "success": int(total_reward > 0),
                "epsilon": epsilon,
                "loss": float(np.mean(losses)) if losses else np.nan,
                "lr": scheduler.get_last_lr()[0],
            }
        )

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / f"{config.agent}_{config.mode}_seed{config.seed}.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    torch.save(policy_net.state_dict(), output_dir / f"{config.agent}_{config.mode}_seed{config.seed}.pt")
    return out
