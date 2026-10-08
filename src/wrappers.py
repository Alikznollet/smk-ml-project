import gymnasium as gym
import numpy as np

class MarioKartActionWrapper(gym.ActionWrapper):
    """
    Translates a simple discrete action into the 12-button MultiBinary array.
    SNES Order: [B, Y, Select, Start, Up, Down, Left, Right, A, X, L, R]
    """
    def __init__(self, env):
        super().__init__(env)
        
        # 8 core actions for full Mario Kart control
        self._actions = [
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], # 0: Do Nothing
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], # 1: Accelerate (B)
            [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0], # 2: Accel + Left (B + Left)
            [1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0], # 3: Accel + Right (B + Right)
            [1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0], # 4: Accel + Item (B + A)
            [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], # 5: Brake/Reverse (Y)
            [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], # 6: Accel + Left + Drift (B + Left + R)
            [1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1], # 7: Accel + Right + Drift (B + Right + R)
        ]
        
        # Update the discrete space to 8 choices
        self.action_space = gym.spaces.Discrete(len(self._actions))

    def action(self, action_idx):
        return np.array(self._actions[action_idx], dtype=np.int8)
