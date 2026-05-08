from __future__ import annotations

import argparse

from src.dqn_agents import TrainConfig, train


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(
        description="Train Naive DQN and enhanced DQN variants on DRL in Action Gridworld."
    )
    parser.add_argument(
        "--agent",
        choices=["dqn", "double", "dueling", "rainbow"],
        default="dqn",
        help="'dqn' is the Naive/Basic DQN baseline; other choices are enhanced variants.",
    )
    parser.add_argument("--mode", choices=["static", "player", "random"], default="static")
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", default="runs")
    args = parser.parse_args()
    return TrainConfig(
        agent=args.agent,
        mode=args.mode,
        episodes=args.episodes,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        gamma=args.gamma,
        lr=args.lr,
        seed=args.seed,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    path = train(parse_args())
    print(f"Saved results to {path}")
