# main.py — Step 1: single-env PPO training entrypoint
import os

import argparse
from stable_baselines3 import PPO

from config import Config                   # our hyperparameters + paths
from train import create_model, train       # model factory and training wrapper
from env import make_cliff_env              # builds a single CliffWalking env
from callbacks import build_callbacks       # creates EvalCallback (optional save-best)
from evaluate import evaluate_policy_once   # evaluates a trained model


def main():

    # ---- CLI args ----
    parser = argparse.ArgumentParser(description="PPO on CliffWalking (single env)")
    parser.add_argument("--mode", choices=["train", "eval"], default="train",
                        help="Run training (default) or evaluate a saved model")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Path to a saved model (.zip) for eval mode")
    parser.add_argument("--n_eval_episodes", type=int, default=None,
                        help="Override number of evaluation episodes")
    args = parser.parse_args()

    # 1) Load configuration (defaults from config.py)
    cfg = Config()

    # Override config values with CLI args
    if args.n_eval_episodes is not None:
        cfg.n_eval_episodes = args.n_eval_episodes

    if args.mode == "train":
        # 2) Create PPO model *and* its bound training env (single env, no render)
        model, train_env = create_model(cfg)

        # 3) Build a separate evaluation env (same wrappers, different seed)
        eval_env = make_cliff_env(
            seed=cfg.seed + 1,                # different seed for unbiased eval
            time_limit=cfg.time_limit,
            one_hot=cfg.one_hot_obs,
            render_mode=None,                 # no human render during eval
        )

        # 4) Create callbacks (EvalCallback; optionally saves best model)
        callbacks = build_callbacks(eval_env=eval_env, cfg=cfg)

        # 5) Kick off training; metrics go to TensorBoard (cfg.tensorboard_log)
        train(model=model, total_timesteps=cfg.total_timesteps, callbacks=callbacks)

        # 6) Save the final (post-training) model
        os.makedirs(os.path.dirname(cfg.final_model_path), exist_ok=True)
        model.save(cfg.final_model_path)
        print(f"Saved final model to: {os.path.abspath(cfg.final_model_path)}")
        if cfg.save_best:
            print(f"(If EvalCallback found a better checkpoint, it lives in: {os.path.abspath(cfg.checkpoint_dir)})")

        # 6.1) Post-training evaluation summary (quick sanity check)
        metrics = evaluate_policy_once(
            model=model,
            env=eval_env,
            n_episodes=cfg.n_eval_episodes,
            deterministic=cfg.deterministic_eval,
        )
        print("\n=== Post-training evaluation summary ===")
        print(f"mean_reward:  {metrics['mean_reward']:.2f}  ± {metrics['std_reward']:.2f}")
        print(f"mean_len:     {metrics['mean_len']:.1f} steps")
        print(f"success_rate: {metrics['success_rate']*100:.1f}%")
        print(f"cliff_rate:   {metrics['cliff_rate']*100:.1f}%")
        print(f"timeout_rate: {metrics['timeout_rate']*100:.1f}%")
        print("========================================\n")


        # 7) Clean up environments
        train_env.close()
        eval_env.close()
        print("Closed environments. Training run complete.")

    elif args.mode == "eval":
        # Safety check
        if not args.model_path:
            raise SystemExit("In eval mode, please provide --model_path path/to/model.zip")

        # Build a fresh eval env (same wrappers as training)
        eval_env = make_cliff_env(
            seed=cfg.seed + 1,
            time_limit=cfg.time_limit,
            one_hot=cfg.one_hot_obs,
            render_mode=None,
        )

        # Load the saved PPO model and evaluate
        print(f"Loading model from: {os.path.abspath(args.model_path)}")
        model = PPO.load(args.model_path)

        metrics = evaluate_policy_once(
            model=model,
            env=eval_env,
            n_episodes=cfg.n_eval_episodes,
            deterministic=cfg.deterministic_eval,
        )

        print("\n=== Evaluation summary ===")
        print(f"mean_reward:  {metrics['mean_reward']:.2f}  ± {metrics['std_reward']:.2f}")
        print(f"mean_len:     {metrics['mean_len']:.1f} steps")
        print(f"success_rate: {metrics['success_rate']*100:.1f}%")
        print(f"cliff_rate:   {metrics['cliff_rate']*100:.1f}%")
        print(f"timeout_rate: {metrics['timeout_rate']*100:.1f}%")
        print("========================================\n")

        eval_env.close()
        print("Closed environment. Eval complete.")


if __name__ == "__main__":
    main()