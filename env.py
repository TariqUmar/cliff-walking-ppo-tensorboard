# envs.py — Step 1: one-hot observation wrapper

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from typing import Optional

class OneHotObservationWrapper(gym.ObservationWrapper):
    """
    Wraps a Discrete observation space and returns a 1D one-hot float32 vector.
    For CliffWalking-v0, obs ∈ {0..47} -> one-hot of length 48.
    """

    def __init__(self, env: gym.Env):
        # Initialize the parent ObservationWrapper with the underlying env
        super().__init__(env)

        # Ensure the base env's observation space is Discrete (integer states)
        assert isinstance(env.observation_space, spaces.Discrete), (
            "OneHotObservationWrapper requires a Discrete observation space."
        )

        # Number of discrete states (e.g., 48 for CliffWalking)
        self.n_states = env.observation_space.n

        # Define the new observation space: a 1D Box of length n_states, values in [0, 1]
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.n_states,),
            dtype=np.float32,
        )

    def observation(self, obs: int) -> np.ndarray:
        # Create an all-zeros vector
        vec = np.zeros(self.n_states, dtype=np.float32)
        # Set the active index to 1.0 (turn discrete id into one-hot)
        vec[obs] = 1.0
        # Return the vector to the agent/model
        return vec


def make_cliff_env(
    seed: int = 0,
    time_limit: int = 200,
    one_hot: bool = True,
    render_mode: Optional[str] = None,
):
    """
    Build a single Gymnasium CliffWalking-v0 environment.

    - Applies a TimeLimit so episodes don't run forever during exploration.
    - Seeds the env for reproducibility (on the first reset).
    - Optionally wraps observations as one-hot vectors for an MLP policy.
    - Optionally enables human rendering.
    """
    # 1) Create the base environment; pass through render_mode (None for training, "human" for demos)
    env = gym.make("CliffWalking-v0", render_mode=render_mode)

    # 2) Cap episode length to keep training/eval stable (e.g., 200 steps)
    env = gym.wrappers.TimeLimit(env, max_episode_steps=time_limit)

    # 3) Seed the environment. Gymnasium applies the seed on reset; do an initial reset here.
    #    Later resets can omit the seed to continue the sequence deterministically.
    env.reset(seed=seed)

    # 4) If requested, wrap the env so observations become 48-dim one-hot vectors (0/1 float32)
    if one_hot:
        env = OneHotObservationWrapper(env)

    # 5) Return the ready-to-use single environment
    return env