from __future__ import annotations

import argparse

from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy

from atari_tennis_rl.envs.factory import make_env_from_config, EnvConfig


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--env-id", default="ALE/Tennis-v5")
    p.add_argument("--total-steps", type=int, default=1_000_000)
    p.add_argument("--stack", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--eval-episodes", type=int, default=10)
    return p.parse_args()


def main():
    args = parse_args()
    env = make_env_from_config(EnvConfig(env_id=args.env_id, frame_stack=args.stack, allowed_actions=[0, 2, 3, 4, 5]))

    model = PPO(
        "CnnPolicy",
        env,
        verbose=1,
        learning_rate=2.5e-4,
        n_steps=128,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        tensorboard_log="./runs/PPO",
        device=args.device,
    )

    model.learn(total_timesteps=int(args.total_steps), progress_bar=True)
    mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=args.eval_episodes)
    print(f"Mean reward: {mean_reward}, Std reward: {std_reward}")

    env.close()


if __name__ == "__main__":
    main()
