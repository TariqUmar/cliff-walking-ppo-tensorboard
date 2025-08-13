# demo_human.py — Play a saved PPO policy on CliffWalking with human rendering (hard-coded settings)

import os
from re import T
import time
from stable_baselines3 import PPO
from env import make_cliff_env  # your one-hot wrapper + time limit

# ==== HARD-CODED SETTINGS (edit these if you want to change behavior) ====
MODEL_PATH   = "models/best/best_model.zip"  # or "models/best/best_model.zip"
EPISODES     = 10                            # how many episodes to play
SLEEP        = 0.10                          # seconds to sleep between steps for visibility
SEED         = 0                             # env seed used on the first reset
TIME_LIMIT   = 200                           # max steps per episode (TimeLimit wrapper)
DETERMINISTIC = True                         # True = greedy actions; False = stochastic
ONE_HOT      = True                          # keep True to match training (one-hot obs)
# ========================================================================


def main():
    if not os.path.exists(MODEL_PATH):
        raise SystemExit(f"Model not found: {MODEL_PATH}")

    # Build a single env with human rendering
    env = make_cliff_env(
        seed=SEED,
        time_limit=TIME_LIMIT,
        one_hot=ONE_HOT,
        render_mode="human",  # important for visible ASCII grid
    )

    # Load the trained model
    print(f"Loading model: {os.path.abspath(MODEL_PATH)}")
    model = PPO.load(MODEL_PATH)

    total_success = total_cliff = total_timeout = 0
    EPS = 1e-6  # float comparison cushion

    for ep in range(1, EPISODES + 1):
        obs, info = env.reset()
        env.render()
        ep_return, ep_len = 0.0, 0

        print(f"\n=== Episode {ep} ===")
        while True:
            # Ask the policy for an action and step
            action, _ = model.predict(obs, deterministic=DETERMINISTIC)
            obs, reward, terminated, truncated, info = env.step(int(action))

            ep_return += float(reward)
            ep_len += 1

            # Show the grid after every move
            env.render()
            if SLEEP > 0:
                time.sleep(SLEEP)

            if terminated or truncated:
                # Classify outcome at the terminal step
                if truncated:
                    outcome = "timeout"
                    total_timeout += 1
                else:
                    if float(reward) <= -100.0 + EPS:
                        outcome = "cliff"
                        total_cliff += 1
                    else:
                        outcome = "success"
                        total_success += 1
                print(f"Episode {ep} finished: {outcome} | steps={ep_len} | return={ep_return:+.0f}")
                break

    # Session summary
    print("\n=== Session summary ===")
    print(f"Episodes:    {EPISODES}")
    print(f"Successes:   {total_success}")
    print(f"Cliff falls: {total_cliff}")
    print(f"Timeouts:    {total_timeout}")

    env.close()


if __name__ == "__main__":
    main()
