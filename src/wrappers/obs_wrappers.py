import gymnasium as gym
import numpy as np
from gymnasium import spaces
import cv2

def _probe(env):
    """Reset once and return (screen, ram) so we can infer the space shapes."""
    env.reset()
    retro_env = env.unwrapped
    return np.asarray(retro_env.get_screen()), np.asarray(retro_env.get_ram())

class ResizeGrayscale84(gym.ObservationWrapper):
    """Grayscale + Resize 84x84"""

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = spaces.Box(0, 255, shape=(84, 84, 1), dtype=np.uint8)

    def observation(self, obs):
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        small = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
        return small[:, :, None]   # keep a channel axis so CnnPolicy still sees an image

class RetroImageObservationWrapper(gym.ObservationWrapper):
    """Standard Image"""

    def observation(self, obs):
        return obs


class RetroRamObservationWrapper(gym.ObservationWrapper):
    """Standard RAM"""

    def __init__(self, env):
        super().__init__(env)
        _, ram = _probe(env)
        self.observation_space = spaces.Box(0, 255, shape=ram.shape, dtype=np.uint8)

    def observation(self, obs):
        return np.asarray(self.env.unwrapped.get_ram(), dtype=np.uint8)


class RetroImageRamObservationWrapper(gym.ObservationWrapper):
    """RAM + Image"""

    def __init__(self, env):
        super().__init__(env)
        _, ram = _probe(env)
        self.observation_space = spaces.Dict(
            {
                # Explicitly define the downscaled shape
                "image": spaces.Box(0, 255, shape=(84, 84, 1), dtype=np.uint8),
                "ram": spaces.Box(0, 255, shape=ram.shape, dtype=np.uint8),
            }
        )

    def observation(self, obs):
        retro_env = self.env.unwrapped
        
        # 1. Grab raw screen and apply the conversion
        raw_screen = retro_env.get_screen()
        gray = cv2.cvtColor(raw_screen, cv2.COLOR_RGB2GRAY)
        small_image = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
        
        return {
            "image": small_image[:, :, None], # Add channel dimension for CnnPolicy
            "ram": np.asarray(retro_env.get_ram(), dtype=np.uint8),
        }


# Optional: read only specific named variables (defined in the game's data.json)
# instead of the full RAM dump. Much smaller and far easier to learn from.
class RetroVariablesObservationWrapper(gym.ObservationWrapper):
    """Variables (Improved RAM)"""

    def __init__(self, env, names):
        super().__init__(env)
        self.names = list(names)
        env.reset()
        known = env.unwrapped.data.lookup_all()
        missing = [n for n in self.names if n not in known]
        if missing:
            raise KeyError(f"Variables not in data.json: {missing}. Available: {list(known)}")
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(len(self.names),), dtype=np.float32
        )

    def observation(self, obs):
        values = self.env.unwrapped.data.lookup_all()
        return np.array([values[n] for n in self.names], dtype=np.float32)


if __name__ == "__main__":
    import retro

    # One-time ROM import (your own legally obtained ROM):
    #   python -m retro.import /path/to/folder/with/rom
    # Check the exact game name available in your install:
    #   print(retro.data.list_games())  -> look for something like "SuperMarioKart-Snes"
    env = retro.make("SuperMarioKart-Snes", render_mode="rgb_array")
    env = RetroImageRamObservationWrapper(env)

    obs, info = env.reset()
    print(env.observation_space)
    print(obs["image"].shape, obs["ram"].shape)

    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    print(obs["image"].shape, obs["ram"].shape)
    env.close()
