from __future__ import annotations

import argparse

from stable_baselines3 import DQN
from stable_baselines3.common.evaluation import evaluate_policy

from atari_tennis_rl.envs.factory import make_env_from_config, EnvConfig
from atari_tennis_rl.envs.custom_env import CustomTennisRewardWrapper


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
    env = make_env_from_config(EnvConfig(env_id=args.env_id, frame_stack=args.stack))
    env = CustomTennisRewardWrapper(env)

    model = DQN(
        "CnnPolicy",
        env,
        verbose=1,
        buffer_size=20000,
        learning_rate=3e-4,
        batch_size=64,
        tensorboard_log="./runs/DQN",
        device=args.device,
        exploration_fraction=0.1,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.01,
    )

    model.learn(total_timesteps=int(args.total_steps), progress_bar=True)

    mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=args.eval_episodes)
    print(f"Mean reward: {mean_reward}, Std reward: {std_reward}")

    env.close()


if __name__ == "__main__":
    main()
