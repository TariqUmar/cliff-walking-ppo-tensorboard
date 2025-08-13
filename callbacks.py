# callbacks.py — Step 1: build an EvalCallback for single-env training
import os
from typing import List, Optional
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback

from config import Config

def build_callbacks(
    eval_env,
    cfg: Config,
    ) -> Optional[List[BaseCallback]]:

    """
    Create a list with a single EvalCallback (optionally saving the best model).
    Returns None if you don't want any callbacks.

    Args:
        eval_env: a *separate* Gymnasium env (same wrappers as training env)
        cfg:      configuration with eval_freq, n_eval_episodes, save paths

    Returns:
        list[BaseCallback] or None
    """

    # If eval is disabled (e.g., freq <= 0), skip callbacks entirely
    if cfg.eval_freq is None or cfg.eval_freq <= 0:
        return None

    best_model_save_path = cfg.checkpoint_dir if cfg.save_best else None
    if best_model_save_path:
        os.makedirs(best_model_save_path, exist_ok=True)

    eval_cb = EvalCallback(
        eval_env=eval_env,                          # separate env used for evaluation only
        best_model_save_path=best_model_save_path,  # where to save "best_model.zip"
        log_path=best_model_save_path,              # optional: writes eval results as CSV
        eval_freq=cfg.eval_freq,                    # evaluate every N training steps
        n_eval_episodes=cfg.n_eval_episodes,        # how many episodes per evaluation
        deterministic=cfg.deterministic_eval,       # use deterministic policy during eval
        render=False,                               # no rendering during eval
        warn=True,                                  # print helpful warnings if misconfigured
    )

    return [eval_cb]