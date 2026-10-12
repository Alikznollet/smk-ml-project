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

class MarioKartRewardWrapperV1(gym.RewardWrapper):
	"""V1 Reward Function"""
	def __init__(self, env):
		super().__init__(env)
		self.frames_stuck = 0
		self.highest_checkpoint_reached = 0
		self.current_lap = 0
		self.total_frames = 0
		self.frames_no_speed = 0  # NEW: Track dead-stops

	def step(self, action):
		obs, reward, terminated, truncated, info = self.env.step(action)
		self.total_frames += 1
		
		checkpoint = info.get('current_checkpoint', 0)
		lap = info.get('lap', 0)
		is_reversed = info.get('isTurnedAround', 0)
		speed = info.get('kart1_speed', 0)
		
		absolute_progress = (lap * 12) + checkpoint
		custom_reward = 0.0
		
		# 1. DENSE REWARD: Reward momentum!
		if speed > 10:
			custom_reward += speed / 1000.0  
			
		# 2. THE WRONG WAY CHECK
		if is_reversed > 0:
			truncated = True
			custom_reward -= 50.0  
			
		# 3. THE CHECKPOINT CHECK
		if absolute_progress > self.highest_checkpoint_reached:
			self.highest_checkpoint_reached = absolute_progress
			custom_reward += 10.0  
			
		# 4. CRASH FAST-FAIL (The new fix)
		# Give it 60 frames (1 second) to get off the starting grid.
		# After that, if speed drops below 5 for 30 consecutive frames (0.5 seconds), kill it.
		if self.total_frames > 60:
			if speed < 5:
				self.frames_no_speed += 1
			else:
				self.frames_no_speed = 0
				
		if self.frames_no_speed > 30:
			truncated = True
			custom_reward -= 20.0  # Swift, clear punishment for crashing
			
		# 5. TIME LIMIT CHECK (Failsafe)
		if self.total_frames > 7200:
			truncated = True

		if terminated or truncated:
			self.highest_checkpoint_reached = 0
			self.current_lap = 0
			self.total_frames = 0
			self.frames_no_speed = 0
			
		return obs, custom_reward, terminated, truncated, info
