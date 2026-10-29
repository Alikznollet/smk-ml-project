# wrappers/reward_wrappers.py
import gymnasium as gym
import math
import src.config.config as cfg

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

# TODO: Maybe look into making a new reward but with slightly more accurate values, (and less drastic ones.)
class MarioKartRewardWrapperV1(gym.RewardWrapper):
	"""V1 Reward Function"""
	def __init__(self, env):
		super().__init__(env)
		self.highest_checkpoint_reached = None
		self.current_lap = 0
		self.total_frames = 0
		self.frames_off_road = 0  # Replaced the old speed timer
		self.frames_lazy = 0

	def step(self, action):
		obs, reward, terminated, truncated, info = self.env.step(action)
		self.total_frames += 1
		
		checkpoint = info.get('current_checkpoint', 0)
		lap = info.get('lap', 0)
		is_reversed = info.get('isTurnedAround', 0)
		speed = info.get('kart1_speed', 0)
		surface = info.get('surface', 64)  # Default to Road
		
		absolute_progress = (lap * 12) + checkpoint
		custom_reward = 0.0

		# Lock in the starting line on Frame 1
		if self.highest_checkpoint_reached is None:
			self.highest_checkpoint_reached = absolute_progress
			
		# 1. DENSE REWARD: Only reward momentum if on the Road (64)!
		if speed > 10 and surface == 64:
			custom_reward += speed / 1000.0  
			
		# 2. THE WRONG WAY CHECK
		if is_reversed > 0:
			truncated = True
			custom_reward -= 50.0  
			
		# 3. THE CHECKPOINT CHECK
		if absolute_progress > self.highest_checkpoint_reached:
			self.highest_checkpoint_reached = absolute_progress
			custom_reward += 10.0  
			
		# 4. THE SURFACE FAST-FAIL (The Ultimate Fix)
		if surface == 128:
			# Hit a wall: Instant death.
			truncated = True
			custom_reward -= 20.0
			
		elif surface == 84:
			# Hit the sand: Start the 15-frame death timer
			self.frames_off_road += 1
			custom_reward -= 0.1  # Tiny bleed penalty for dirt driving
		else:
			# Back on the road, reset the timer!
			self.frames_off_road = 0
			
		# If in the sand for more than 0.25 seconds, kill it.
		if self.frames_off_road > 15:
			truncated = True
			custom_reward -= 20.0

		# 5. THE LAZY TIMER (Anti-Pacifist Fix)
		# Give it 300 frames (5 seconds) to let Lakitu finish the starting countdown.
		if self.total_frames > 300:
			# If the kart is barely moving...
			if speed < 100:
				self.frames_lazy += 1
			else:
				self.frames_lazy = 0
				
			# If it refuses to drive for 2 seconds (120 frames), kill it!
			if self.frames_lazy > 120:
				truncated = True
				custom_reward -= 20.0  # Massive penalty for being lazy
			
		# 5. TIME LIMIT CHECK (Failsafe)
		if self.total_frames > 7200:
			truncated = True

		# Reset all trackers when the episode ends
		if terminated or truncated:
			self.highest_checkpoint_reached = None 
			self.current_lap = 0
			self.total_frames = 0
			self.frames_off_road = 0
			
		return obs, custom_reward, terminated, truncated, info

class MarioKartRewardWrapperV2(gym.RewardWrapper):
    """V2: Time penalty + Sparse Checkpoints (Fixes circle driving)"""
    def __init__(self, env):
        super().__init__(env)
        self.highest_checkpoint_reached = None
        self.current_lap = 0
        self.total_frames = 0
        self.frames_off_road = 0
        self.frames_lazy = 0

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.total_frames += 1
        
        checkpoint = info.get('current_checkpoint', 0)
        lap = info.get('lap', 0)
        is_reversed = info.get('isTurnedAround', 0)
        speed = info.get('kart1_speed', 0)
        surface = info.get('surface', 64)
        
        absolute_progress = (lap * 12) + checkpoint
        custom_reward = 0.0

        if self.highest_checkpoint_reached is None:
            self.highest_checkpoint_reached = absolute_progress
            
        # 1. THE TIME PENALTY (The Circle Fix)
        # Bleed a tiny amount of reward every frame. 
        # The ONLY way to get positive points now is moving forward.
        custom_reward -= 0.01  
            
        # 2. THE CHECKPOINT REWARD
        if absolute_progress > self.highest_checkpoint_reached:
            self.highest_checkpoint_reached = absolute_progress
            custom_reward += 2.0  
            
        # 3. WRONG WAY CHECK
        if is_reversed > 0:
            truncated = True
            custom_reward -= 5.0  
            
        # 4. THE SURFACE CHECK
        if surface == 128:
            # Hit a wall: Death, but scaled down so it doesn't destroy the value network
            truncated = True
            custom_reward -= 5.0
            
        elif surface == 84:
            # Sand/Dirt: Start death timer, plus extra bleed penalty
            self.frames_off_road += 1
            custom_reward -= 0.05 
        else:
            self.frames_off_road = 0
            
        if self.frames_off_road > 15:
            truncated = True
            custom_reward -= 5.0

        # 5. LAZY TIMER
        # Give it 300 frames (5 seconds) to let Lakitu finish the starting countdown.
        if self.total_frames > 300:
            if speed < 10:
                self.frames_lazy += 1
            else:
                self.frames_lazy = 0
                
            if self.frames_lazy > 120:
                truncated = True
                custom_reward -= 5.0 
            
        # 6. TIME LIMIT CHECK
        if self.total_frames > 7200:
            truncated = True

        # Reset all trackers
        if terminated or truncated:
            self.highest_checkpoint_reached = None 
            self.current_lap = 0
            self.total_frames = 0
            self.frames_off_road = 0
            self.frames_lazy = 0
            
        return obs, custom_reward, terminated, truncated, info

class MarioKartRecordingWrapper(gym.Wrapper):
    """A specialized wrapper used ONLY for generating human demonstrations. 
    It intercepts all death conditions and forces the game to keep running smoothly."""
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Override the signals so the Vector Environment NEVER auto-resets!
        return obs, reward, False, False, info

class MarioKartRewardWrapperV3(gym.RewardWrapper):
    """V3: Pure Checkpoints + Time Decrement"""
    def __init__(self, env):
        super().__init__(env)
        self.highest_checkpoint_reached = None
        self.total_frames = 0

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.total_frames += 1
        
        checkpoint = info.get('current_checkpoint', 0)
        lap = info.get('lap', 0)
        
        # Assuming 12 checkpoints per lap based on previous wrappers
        absolute_progress = (lap * 12) + checkpoint
        custom_reward = 0.0

        # Lock in the starting line on Frame 1
        if self.highest_checkpoint_reached is None:
            self.highest_checkpoint_reached = absolute_progress
            
        # 1. THE TIME DECREMENT
        # Bleeds reward every single frame. The only way to survive is to move forward.
        custom_reward -= 0.01  
            
        # 2. THE CHECKPOINT REWARD
        # Massive reward for hitting a new checkpoint to offset the time penalty.
        if absolute_progress > self.highest_checkpoint_reached:
            self.highest_checkpoint_reached = absolute_progress
            custom_reward += 20.0  
            
        # 3. TIME LIMIT CHECK (Failsafe for infinite loops)
        if self.total_frames > 7200:
            truncated = True

        # Reset trackers when the episode ends
        if terminated or truncated:
            self.highest_checkpoint_reached = None 
            self.total_frames = 0
            
        return obs, custom_reward, terminated, truncated, info

class MarioKartTrainingWrapperV4(gym.RewardWrapper):
    """V4: Checkpoints + Time Decrement + Patience (Fast-Fail) with proper state management."""
    def __init__(self, env):
        super().__init__(env)

    def reset(self, **kwargs):
        # Properly reset internal state whenever the environment resets
        self.highest_checkpoint_reached = 0
        self.total_frames = 0
        self.frames_since_last_checkpoint = 0
        
        # Return standard reset values (obs, info)
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, base_reward, terminated, truncated, info = self.env.step(action)
        
        self.total_frames += 1
        self.frames_since_last_checkpoint += 1
        
        checkpoint = info.get('current_checkpoint', 0)
        lap = info.get('lap', 0)
        
        absolute_progress = (lap * 12) + checkpoint
        
        # Constant time bleed to encourage speed
        custom_reward = -0.01  

        # HITTING A CHECKPOINT
        if absolute_progress > self.highest_checkpoint_reached:
            self.highest_checkpoint_reached = absolute_progress
            custom_reward += 2.0  
            self.frames_since_last_checkpoint = 0  # Reset patience timer
            
        # EARLY STOPPING (The Patience Timer)
        # Give 1000 frames to start, then 300 frames (~5 seconds) between checkpoints
        patience_limit = 1000 if self.highest_checkpoint_reached == 0 else 300
        
        if self.frames_since_last_checkpoint > patience_limit:
            truncated = True  
            # CRITICAL: Punish the agent for timing out so it doesn't use death to escape the time bleed
            custom_reward -= 5.0  

        if self.total_frames > 7200:
            truncated = True

        return obs, custom_reward, terminated, truncated, info

class MarioKartOptimizedRewardV5(gym.RewardWrapper):
    """
    V5: Time Bleed + Sparse Checkpoints + Aggressive Anti-Wall/Stall Fast-Fail.
    """
    def __init__(self, env):
        super().__init__(env)

    def reset(self, **kwargs):
        self.highest_checkpoint_reached = 0
        self.total_frames = 0
        self.frames_since_last_checkpoint = 0
        self.stuck_frames = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, base_reward, terminated, truncated, info = self.env.step(action)
        
        self.total_frames += 1
        self.frames_since_last_checkpoint += 1
        
        checkpoint = info.get('current_checkpoint', 0)
        lap = info.get('lap', 0)
        speed = info.get('kart1_speed', info.get('speed', 0)) # Catch either key
        
        absolute_progress = (lap * 12) + checkpoint
        
        # 1. CONSTANT TIME BLEED (-0.01 per frame, -0.6 per second)
        custom_reward = -0.01  

        # 2. CHECKPOINT REWARD (+2.0)
        if absolute_progress > self.highest_checkpoint_reached:
            self.highest_checkpoint_reached = absolute_progress
            custom_reward += 20.0  
            self.frames_since_last_checkpoint = 0  
            
        # 3. ANTI-STUCK / ANTI-WALL FAST FAIL
        # Because the Action Wrapper holds the gas, if speed < 10, it is 100% stuck on a wall.
        if speed < 10:
            self.stuck_frames += 1
        else:
            self.stuck_frames = 0
            
        if self.stuck_frames > 30: # 0.5 seconds of being stuck on a wall
            truncated = True
            custom_reward -= 5.0

        # 4. PATIENCE TIMER (Did it get lost going in circles?)
        if self.frames_since_last_checkpoint > 300: # ~5 seconds to reach the next checkpoint
            truncated = True  
            custom_reward -= 5.0  

        # 5. HARD TIME LIMIT
        if self.total_frames > 7200:
            truncated = True

        return obs, custom_reward, terminated, truncated, info