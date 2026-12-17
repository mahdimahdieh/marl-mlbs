# wrappers.py
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import List, Tuple, Any


class TupleToMultiDiscreteWrapper(gym.Wrapper):
    """Wrapper to convert Tuple action space to MultiDiscrete for SB3 compatibility"""

    def __init__(self, env):
        super().__init__(env)

        # Convert Tuple action space to MultiDiscrete
        if isinstance(env.action_space, spaces.Tuple):
            self.original_action_space = env.action_space
            # Extract n values for each Discrete space in the tuple
            nvec = [space.n for space in env.action_space.spaces]
            self.action_space = spaces.MultiDiscrete(nvec)
        else:
            self.original_action_space = env.action_space
            self.action_space = env.action_space

        # Keep the original observation space
        self.observation_space = env.observation_space

    def step(self, action):
        # Convert MultiDiscrete action back to tuple format expected by env
        if isinstance(self.original_action_space, spaces.Tuple):
            tuple_action = tuple(action)
            return self.env.step(tuple_action)
        else:
            return self.env.step(action)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return obs, info


class FlattenTupleObservationWrapper(gym.ObservationWrapper):
    """Wrapper to flatten Tuple observation space to Box for SB3 compatibility"""

    def __init__(self, env, max_fbs_radius):
        super().__init__(env)

        # Convert Tuple observation space to flattened Box
        if isinstance(env.observation_space, spaces.Tuple):
            self.original_obs_space = env.observation_space
            # Calculate total dimension
            total_dim = sum(space.shape[0] for space in env.observation_space.spaces)
            self.observation_space = spaces.Box(
                low=0.0 - max_fbs_radius,
                high=100.0 + max_fbs_radius,
                shape=(total_dim,),
                dtype=np.float32
            )
        else:
            self.original_obs_space = env.observation_space
            self.observation_space = env.observation_space

    def observation(self, observation):
        if isinstance(self.original_obs_space, spaces.Tuple):
            # Flatten tuple of arrays into single array
            return np.concatenate(observation)
        else:
            return observation