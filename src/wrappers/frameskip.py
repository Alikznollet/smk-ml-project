import gymnasium as gym

class SkipFrame(gym.Wrapper):
    """
    Holds the given action for 'skip' frames, summing the reward.
    This gives the AI momentum and massively speeds up training.
    """
    def __init__(self, env, skip=4):
        super().__init__(env)
        self._skip = skip

    def step(self, action):
        total_reward = 0.0
        terminated = False
        truncated = False
        info = {}

        # We will keep track of a buffer of all skipped frames.
        skipped_frames = []
        skipped_audio = []
        
        # Hold the exact same button down for 'skip' frames
        for _ in range(self._skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward

            # Grab the screen and save it.
            try:
                skipped_frames.append(self.env.unwrapped.get_screen())
                skipped_audio.append(self.env.unwrapped.em.get_audio())
            except Exception:
                pass

            if terminated or truncated:
                break

        info["skipped_frames"] = skipped_frames
        info["skipped_audio"] = skipped_audio
                
        # Return the final observation, but the SUM of all the rewards we earned
        return obs, total_reward, terminated, truncated, info
