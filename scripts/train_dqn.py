from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import DQN
from stable_baselines3.common.evaluation import evaluate_policy

from atari_tennis_rl.envs.factory import make_env_from_config, EnvConfig


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--env-id", default="ALE/Tennis-v5")
    p.add_argument("--total-steps", type=int, default=100_000)
    p.add_argument("--stack", type=int, default=4)
    p.add_argument("--n-envs", type=int, default=1)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--human-starts", default=None)
    p.add_argument("--allowed-actions", nargs="*", type=int, default=None)
    p.add_argument("--save-path", default="eval/dqn_tennis")
    p.add_argument("--load-path", default=None)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--eval-episodes", type=int, default=10)
    return p.parse_args()


def main():
    args = parse_args()

    cfg = EnvConfig(
        env_id=args.env_id,
        n_envs=args.n_envs,
        frame_stack=args.stack,
        seed=args.seed,
        human_starts_path=args.human_starts,
        allowed_actions=args.allowed_actions,
    )
    env = make_env_from_config(cfg)

    if args.load_path and Path(args.load_path).exists():
        model = DQN.load(args.load_path, device=args.device)
        model.set_env(env)
    else:
        model = DQN(
            "CnnPolicy",
            env,
            verbose=1,
            buffer_size=10000,
            learning_rate=1e-4,
            tensorboard_log="./runs/DQN",
            device=args.device,
            exploration_fraction=0.3,
            exploration_initial_eps=1.0,
            exploration_final_eps=0.01,
        )

    if not args.eval_only:
        model.learn(total_timesteps=int(args.total_steps), progress_bar=True)
        Path(args.save_path).parent.mkdir(parents=True, exist_ok=True)
        model.save(args.save_path)

    mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=args.eval_episodes)
    print(f"Mean reward: {mean_reward}, Std Reward: {std_reward}")

    env.close()


if __name__ == "__main__":
    main()
