# evaluate.py — Step 1: simple evaluation loop for a single env
from typing import Dict
import numpy as np

def evaluate_policy_once(model, env, n_episodes: int = 10, deterministic: bool = True) -> Dict[str, float]:
    """
    Run `n_episodes` with the given (trained) model on `env`, then return a summary.

    Returns a dict with:
      - mean_reward, std_reward: average and std. dev. of episode returns
      - mean_len: average episode length (steps)
      - success_rate: fraction of episodes that reached goal (heuristic)
      - cliff_rate: fraction of episodes that ended by falling into the cliff (heuristic)

    Outcome classification:
      - terminated & last_reward <= -100  -> cliff
      - terminated & last_reward >  -100  -> success (goal)
      - truncated (TimeLimit)             -> timeout
    """

    returns = []          # total reward per episode
    lengths = []          # step count per episode
    successes = 0         # episodes that ended by reaching the goal
    cliffs = 0            # episodes that ended by falling into the cliff
    timeouts = 0          # episodes that didn't reach goal in 200 steps
    EPS = 1e-6  # numeric cushion for float compares

    for ep in range(n_episodes):
        obs, info = env.reset()   # start a fresh episode
        ep_return = 0.0
        ep_len = 0

        while True:
            # Ask the policy for an action. Deterministic=True uses the mean action (less noisy).
            action, _ = model.predict(obs, deterministic=deterministic)

            # Step the environment with the chosen action
            obs, reward, terminated, truncated, info = env.step(int(action))

            ep_return += float(reward)  # accumulate return
            ep_len += 1                 # count steps

            if terminated or truncated:
                # classify outcome
                if truncated:
                    timeouts += 1
                else:  # terminated
                    if float(reward) <= -100.0 + EPS:
                        cliffs += 1
                    else:
                        successes += 1

                returns.append(ep_return)
                lengths.append(ep_len)
                break

    # Aggregate metrics across episodes
    metrics = {
        "mean_reward": float(np.mean(returns)) if returns else 0.0,
        "std_reward": float(np.std(returns)) if returns else 0.0,
        "mean_len": float(np.mean(lengths)) if lengths else 0.0,
        "success_rate": successes / n_episodes if n_episodes > 0 else 0.0,
        "cliff_rate": cliffs / n_episodes if n_episodes > 0 else 0.0,
        "timeout_rate": timeouts / n_episodes if n_episodes > 0 else 0.0,
    }

    return metrics