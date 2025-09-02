# Atari Tennis RL

Train and evaluate deep reinforcement learning agents on Atari Tennis using Stable-Baselines3. This project showcases production-minded RL engineering: clean modular design, configurable wrappers (human starts, reward shaping, action limiting), and reproducible training/evaluation pipelines.

Badges: Python 3.10–3.11 | PyTorch | Stable-Baselines3 | Gymnasium ALE | Windows/Linux

## Why this Project

This repository is designed to reflect real-world RL engineering practices you’d use on the job:

- Modular environment factory with composable wrappers
- Multiple training scripts for different experiments (baseline, custom reward, custom features, PPO variant)
- Reproducible runs, logging, and model checkpointing
- Windows-friendly commands and CUDA-ready training

## Features

- Algorithms: DQN, PPO (Stable-Baselines3)
- Envs: Gymnasium ALE Tennis (frame stacking, vectorization)
- Wrappers:
  - HumanStartsAtariEnv: optional reset from human starts (ALE state snapshots)
  - CustomTennisRewardWrapper: reward shaping for Tennis
  - LimitedActionWrapper: restrict action space to a smaller discrete set
- Custom Model: lightweight CNN feature extractor for Atari observations
- CLI scripts for train/eval, with load/continue options and TensorBoard logging

## Repository Structure

```
atari_tennis_rl/
  envs/
    custom_env.py        # human starts, reward shaping, limited actions
    factory.py           # make_atari_env + VecFrameStack + optional wrappers
  models/
    custom_cnn.py        # simple CNN features extractor for Atari frames
  __init__.py
scripts/
  train_dqn.py           # baseline DQN: train/eval/load
  train_custom_reward.py # DQN with reward shaping wrapper
  train_custom_cnn.py    # DQN with custom CNN extractor
  train_ppo.py           # PPO with limited actions
data/                    # place human-start .npy files here (optional)
eval/                    # saved models and evaluation outputs
```

## Setup

Recommended: Python 3.10 or 3.11. Gymnasium + ALE + SB3 require AutoROM licensing.

Windows (cmd):
```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If using GPU, install a CUDA-compatible PyTorch build as needed.

Install ROMs (first time only):
```cmd
python -m AutoROM --accept-license
```

## Quickstart: Baseline DQN

Train for 100k timesteps and save a checkpoint:
```cmd
python scripts\train_dqn.py --env-id ALE/Tennis-v5 --total-steps 100000 --stack 4 --device auto --save-path eval\dqn_tennis
```

Evaluate an existing checkpoint:
```cmd
python scripts\train_dqn.py --env-id ALE/Tennis-v5 --eval-only --load-path eval\dqn_tennis.zip --stack 8
```

TensorBoard (optional):
```cmd
tensorboard --logdir runs
```

## Human Starts (Optional)

If you have ALE emulator state snapshots saved in a `.npy` file (object array of ALE states):
```cmd
python scripts\train_dqn.py --env-id ALE/Tennis-v5 --human-starts data\states-*.npy --total-steps 100000
```
Note: These must be ALE saveState objects, not images. If restore fails, the wrapper logs a warning and defaults to a normal reset.

## Experiments

1) Reward Shaping (Tennis-specific)
```cmd
python scripts\train_custom_reward.py --env-id ALE/Tennis-v5 --total-steps 1000000
```

2) Custom CNN Feature Extractor
```cmd
python scripts\train_custom_cnn.py --env-id ALE/Tennis-v5 --total-steps 100000
```

3) PPO with Limited Actions
```cmd
python scripts\train_ppo.py --env-id ALE/Tennis-v5 --total-steps 1000000
```

## Design Highlights

- Env factory composes wrappers and frame stacking consistently for all scripts.
- VecEnv + frame stacking match SB3 best practices for Atari.
- Reward shaping and action limiting isolated in wrappers to keep training code clean.
- Custom CNN uses a small, fast architecture for stacked grayscale frames.

## Reproducibility & Logging

- Seeds: provide `--seed` in scripts where applicable.
- Checkpoints: models saved under `eval/` with SB3’s `.zip` format.
- Logs: TensorBoard logs written to `runs/`. Use TensorBoard for learning curves and metrics.

## Results (add your own)

Include a short table or plots after you run training:

| Setup | Steps | Mean Reward (±std) | Notes |
|-------|-------|---------------------|-------|
| DQN baseline | 100k | … | FrameStack=4, default hyperparams |
| DQN + reward shaping | 1M | … | Shaping as in wrapper |
| PPO limited actions | 1M | … | Actions [0,2,3,4,5] |

You can export plots from TensorBoard or include PNGs under `eval/figures/`.

## Troubleshooting

- Python 3.13 venv on Windows: if venv creation fails, try Python 3.10/3.11 or:
  ```cmd
  python -m pip install virtualenv
  python -m virtualenv .venv
  .venv\Scripts\activate
  pip install -r requirements.txt
  ```
- ALE ROMs missing: run `python -m AutoROM --accept-license`.
- Legacy Gym: change env ids to `Tennis-v4` and replace `gymnasium` with `gym`.

## Roadmap

- [ ] Add SB3 evaluation callbacks and model selection by best mean reward
- [ ] Integrate SB3 Atari nature CNN policy and compare with custom CNN
- [ ] Add unit tests for wrappers and env factory
- [ ] Dockerfile and CI for cross-platform reproducibility

## References

- Stable-Baselines3: https://github.com/DLR-RM/stable-baselines3
- Gymnasium + ALE: https://github.com/Farama-Foundation/Gymnasium
- AutoROM: https://github.com/Farama-Foundation/AutoROM

## License

Specify your license here (e.g., MIT). If open-sourcing, add a `LICENSE` file.

## Contact

If you’re reviewing this as part of an application: I’m happy to discuss design decisions, extensions (e.g., prioritized replay, dueling DQN), and scaling to distributed rollouts.
