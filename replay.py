import numpy as np
import torch


class Replay:
    """A single-environment ring buffer. Time limits still bootstrap."""

    def __init__(self, capacity=10_000, obs_size=26, action_size=None):
        self.size = 0
        self.index = 0
        self.obs = np.empty((capacity, obs_size), dtype=np.float32)
        self.next_obs = np.empty_like(self.obs)
        self.action = (
            np.empty(capacity, dtype=np.int64)
            if action_size is None
            else np.empty((capacity, action_size), dtype=np.float32)
        )
        self.reward = np.empty(capacity, dtype=np.float32)
        self.done = np.empty(capacity, dtype=np.float32)

    def add(self, obs, action, reward, new_obs, terminated):
        i = self.index
        self.obs[i], self.next_obs[i] = obs, new_obs
        self.action[i], self.reward[i], self.done[i] = action, reward, terminated
        self.index = (i + 1) % len(self.obs)
        self.size = min(self.size + 1, len(self.obs))

    def sample(self, batch=128):
        indices = np.random.randint(self.size, size=batch)
        return tuple(
            torch.from_numpy(x[indices])
            for x in (self.obs, self.action, self.reward, self.next_obs, self.done)
        )
