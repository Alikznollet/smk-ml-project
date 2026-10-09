# wrappers/reward_wrappers.py
import gymnasium as gym

class DefaultRewardWrapper(gym.RewardWrapper):
	"""Environment Reward (scenario.json / Lua)"""

	def reward(self, reward):
		return reward

class SpeedBonusRewardWrapper(gym.RewardWrapper):
	"""Environment Reward + Speed Bonus"""

	def step(self, action):
		obs, reward, terminated, truncated, info = self.env.step(action)
		reward += 0.01 * info.get("kart1_speed", 0)   # needs a "speed" variable in data.jso
		return obs, reward, terminated, truncated, info

class CheckpointProgressRewardWrapper(gym.RewardWrapper):
    """Environment Reward + Checkpoint Progress"""

    def _vars(self):
        return self.env.unwrapped.data.lookup_all()

    def _progress(self, v):
        n = max(v.get("totalCheckpoints", 1), 1)
        return v["lap"] * n + v["current_checkpoint"]

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev = self._progress(self._vars())
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        v = self._vars()
        progress = self._progress(v)
        delta = max(-2, min(2, progress - self._prev))   # clip lap-wrap / respawn spikes
        self._prev = progress
        reward += 0.5 * delta
        if v.get("isTurnedAround", 0):
            reward -= 0.05
        return obs, reward, terminated, truncated, info
