import os
from torch.utils.tensorboard import SummaryWriter
import gymnasium as gym
import msvcrt


def read_action_blocking():
        """Wait for an arrow key and return the CliffWalking action id.
        Up=0, Right=1, Down=2, Left=3. Press 'q' to quit."""
        while True:
            ch = msvcrt.getch()               # read one byte from the console
            if ch in (b"\xe0", b"\x00"):      # arrow/function key prefix on Windows
                code = msvcrt.getch()         # read the actual key code
                if code == b"H":              # Up arrow
                    return 0
                elif code == b"M":            # Right arrow
                    return 1
                elif code == b"P":            # Down arrow
                    return 2
                elif code == b"K":            # Left arrow
                    return 3
            elif ch in (b"q", b"Q"):          # allow quitting with 'q' or 'Q'
                raise KeyboardInterrupt       # we’ll catch this later for clean shutdown

def main():

    LOGDIR = "runs/manual_cliff"

    writer = SummaryWriter(LOGDIR)

    env = gym.make("CliffWalking-v0", render_mode="human")
    obs, info = env.reset(seed=0)
    env.render()

    print("Controls: Arrow keys to move. Press 'q' or 'Q' to quit.")
    print("Logging cumulative reward under tag: manual/cumulative_reward")

    print("\nTo view the live graph, open a second terminal and run:")
    print("  tensorboard --logdir=runs")
    print("Then open the URL TensorBoard prints (usually http://localhost:6006)")

    cumulative_reward = 0.0          # running total of rewards in the current episode
    step_count = 0                   # how many actions taken in the current episode
    episode = 1

    try:
        while True:
            action = read_action_blocking()  # wait here until an arrow key is pressed (maps to 0/1/2/3)

            # Advance the environment one step using the chosen action
            obs, reward, terminated, truncated, info = env.step(action)

            step_count += 1                      # increment the action counter (X-axis in TensorBoard)
            cumulative_reward += float(reward)   # add this step's reward to the running total (Y-axis)

            # Log the cumulative reward so TensorBoard plots: X = step_count, Y = cumulative_reward
            writer.add_scalar("manual/cumulative_reward", cumulative_reward, global_step=step_count)

            # Small console HUD so you can see what's happening live
            print(f"Step {step_count:4d} | Reward {reward:+.0f} | Cumulative {cumulative_reward:+.0f}", end="\r", flush=True)

            # Render the human view (ASCII grid) after each step
            env.render()

            # If the episode ended, reset and start counting again
            if terminated or truncated:

                print(f"\nEpisode {episode} ended with return {cumulative_reward:+.0f}. Auto-resetting...")
                writer.add_scalar("manual/episode_return", cumulative_reward, global_step=episode)

                obs, info = env.reset()       # new episode
                cumulative_reward = 0.0       # restart cumulative sum for the new episode
                step_count = 0                # restart X-axis counter
                episode += 1                  # increment episode counter
                env.render()                  # show the fresh grid

    except KeyboardInterrupt:
        # Triggered if you press 'q'/'Q' (from our reader) or Ctrl+C
        print("\nQuitting...")


    finally:
        # Always close resources cleanly
        writer.flush()                        # ensure all logs are written to disk
        writer.close()                        # close TensorBoard event writer
        env.close()                           # close the environment renderer
        print("Closed TensorBoard writer and environment.")

if __name__ == "__main__":
    main()