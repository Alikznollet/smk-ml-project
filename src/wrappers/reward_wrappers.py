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
