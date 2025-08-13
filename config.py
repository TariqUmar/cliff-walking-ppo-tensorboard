# config.py — Step 3: centralize all settings for training/eval
from dataclasses import dataclass
from typing import Optional, Dict, Any

@dataclass
class Config:
    """
    Holds all parameters for a single-env PPO run on CliffWalking.
    Change values here (or override via CLI later) instead of hard-coding.
    """

    # Reproducibility and runtime
    seed: int = 0                       # RNG seed used on env.reset()
    total_timesteps: int = 500_000      # how long to train in env steps
    time_limit: int = 200               # max steps per episode (TimeLimit wrapper)
    one_hot_obs: bool = True            # turn Discrete obs -> 48-dim one-hot

    # Logging
    tensorboard_log: str = "runs/cliffppo_min"  # TB log directory

    # PPO hyperparameters (good single-env starting point)
    n_steps: int = 4096                 # rollout length per update (single env)
    batch_size: int = 512               # minibatch size for SGD
    learning_rate: float = 7e-4         # Adam learning rate
    gamma: float = 0.99                 # reward discount
    gae_lambda: float = 0.95            # GAE bootstrapping factor
    clip_range: float = 0.2             # PPO clipping epsilon
    ent_coef: float = 0.1              # entropy bonus (exploration)
    vf_coef: float = 0.5                # value loss weight
    policy_kwargs: Optional[Dict[str, Any]] = None  # e.g., {"net_arch": [64, 64]}

    # Evaluation settings
    eval_freq: int = 10_000             # run eval every N training steps
    n_eval_episodes: int = 10           # episodes per eval
    deterministic_eval: bool = True     # use deterministic policy at eval

    # Saving
    save_best: bool = True              # save best model during eval
    checkpoint_dir: str = "models/best" # where EvalCallback stores best models
    final_model_path: str = "models/final.zip"  # where to save final model
