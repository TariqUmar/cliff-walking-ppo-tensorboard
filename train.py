# train.py — Step 1: create a single-env PPO model wired to TensorBoard
from typing import Tuple, Optional, Dict, Any
from stable_baselines3 import PPO

from config import Config
from env import make_cliff_env

def create_model(cfg: Config) -> Tuple[PPO, object]:
    """
    Build a single CliffWalking environment (with our wrappers) and
    construct a PPO model configured from the provided Config.

    Returns:
        model: PPO instance, not yet trained
        env:   the single Gymnasium environment the model is bound to
    """

    # 1) Build one CliffWalking env with our recipe (time limit, seed, optional one-hot)
    env = make_cliff_env(
        seed=cfg.seed,
        time_limit=cfg.time_limit,
        one_hot=cfg.one_hot_obs,
        render_mode=None,           # no human render during training
    )

    # 2) Optional policy kwargs (e.g., custom net_arch); pass through only if provided
    policy_kwargs: Optional[Dict[str, Any]] = cfg.policy_kwargs

    # 3) Construct the PPO model and wire it to TensorBoard logging
    model = PPO(
        policy="MlpPolicy",                     # small MLP; good for one-hot vector obs
        env=env,                                # our single environment
        n_steps=cfg.n_steps,                    # rollout length per update
        batch_size=cfg.batch_size,              # SGD minibatch size
        learning_rate=cfg.learning_rate,
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
        clip_range=cfg.clip_range,
        ent_coef=cfg.ent_coef,
        vf_coef=cfg.vf_coef,
        tensorboard_log=cfg.tensorboard_log,    # SB3 writes TB scalars here
        policy_kwargs=policy_kwargs,            # None means "use SB3 defaults"
        verbose=1,                              # print brief training info to console
        seed=cfg.seed,                          # seed PPO’s internal RNGs
    )

    # 4) Return both so the caller can train the model and later close the env
    return model, env


def train(model, total_timesteps: int, callbacks=None):
    """
    Run PPO training for the requested number of timesteps.

    Args:
        model: a stable-baselines3 PPO instance (from create_model)
        total_timesteps: how many environment steps to train for
        callbacks: optional list or single SB3 callback (EvalCallback, etc.)

    Returns:
        model: the same PPO instance, now trained
    """
    model.learn(
        total_timesteps=total_timesteps,  # total env steps for this run
        callback=callbacks,               # None or a callback/list of callbacks
        progress_bar=True,                # SB3 shows a simple progress bar
    )
    return model
