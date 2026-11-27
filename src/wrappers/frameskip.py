import gymnasium as gym

class SkipFrame(gym.Wrapper):
    """
    Holds the given action for 'skip' frames, summing the reward.
    This gives the AI momentum and massively speeds up training.
    """
    def __init__(self, env, skip=4, record_frames: bool = False):
        super().__init__(env)
        self._skip = skip
        self._record_frames = record_frames

    def step(self, action):
        total_reward = 0.0
        terminated = False
        truncated = False
        info = {}

        skipped_frames = []
        skipped_audio = []

        for _ in range(self._skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward

            if self._record_frames:
                try:
                    skipped_frames.append(self.env.unwrapped.get_screen())
                    skipped_audio.append(self.env.unwrapped.em.get_audio())
                except Exception:
                    pass

            if terminated or truncated:
                break

        if self._record_frames:
            info["skipped_frames"] = skipped_frames
            info["skipped_audio"] = skipped_audio

        return obs, total_reward, terminated, truncated, info
