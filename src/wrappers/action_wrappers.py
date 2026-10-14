import gymnasium as gym
import numpy as np

class DefaultActionWrapper(gym.ActionWrapper):
    """Default Emulator Actions (Lua/JSON)"""
    def __init__(self, env):
        super().__init__(env)

    def action(self, action_idx):
        return action_idx

class SuperMarioKartActionWrapperV1(gym.ActionWrapper):
    """
    Improved SNES Mario Kart Action Wrapper.
    """

    # Standard SNES layout for gym-retro / stable-retro:
    # 0: B, 1: Y, 2: SELECT, 3: START, 4: UP, 5: DOWN, 6: LEFT, 7: RIGHT, 8: A, 9: X, 10: L, 11: R
    
    # Define the exact button order expected by the emulator
    BUTTONS = ["B", "Y", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A", "X", "L", "R"]

    def __init__(self, env, action_level="simple"):
        super().__init__(env)
        
        # Create a lookup dictionary mapping string names to their array index
        self.btn_idx = {btn: i for i, btn in enumerate(self.BUTTONS)}
        
        # Load the requested action set
        if action_level == "simple":
            self._actions = self._create_simple_actions()
        elif action_level == "complex":
            self._actions = self._create_complex_actions()
        else:
            raise ValueError("action_level must be 'simple' or 'complex'")
            
        # Update the discrete space to match the chosen action set
        self.action_space = gym.spaces.Discrete(len(self._actions))

    def _create_action(self, *pressed_buttons):
        """Helper to safely build the 12-dim multi-binary array from button names."""
        action = np.zeros(12, dtype=np.int8)
        for btn in pressed_buttons:
            if btn in self.btn_idx:
                action[self.btn_idx[btn]] = 1
        return action

    def _create_simple_actions(self):
        """Minimal actions for early RL training (driving and steering only)."""
        return [
            self._create_action(),                  # 0: Do Nothing
            self._create_action("B"),               # 1: Accelerate
            self._create_action("Y"),               # 2: Brake / Reverse
            self._create_action("B", "LEFT"),       # 3: Accel + Left
            self._create_action("B", "RIGHT"),      # 4: Accel + Right
        ]

    def _create_complex_actions(self):
        """Full toolkit including drifting, hopping, and directional item usage."""
        return [
            self._create_action(),                       # 0: Do Nothing
            self._create_action("B"),                    # 1: Accelerate
            self._create_action("B", "LEFT"),            # 2: Accel + Left
            self._create_action("B", "RIGHT"),           # 3: Accel + Right
            self._create_action("B", "R", "LEFT"),       # 4: Accel + Left + Drift
            self._create_action("B", "R", "RIGHT"),      # 5: Accel + Right + Drift
            self._create_action("Y"),                    # 6: Brake / Reverse
            self._create_action("Y", "LEFT"),            # 7: Reverse + Left
            self._create_action("Y", "RIGHT"),           # 8: Reverse + Right
            self._create_action("B", "A"),               # 9: Accel + Use Item
            self._create_action("B", "A", "UP"),         # 10: Accel + Throw Item Forward (Shells/Bananas)
            self._create_action("B", "A", "DOWN"),       # 11: Accel + Drop Item Backward
            self._create_action("B", "R"),               # 12: Hop (Useful for dodging ground obstacles)
        ]

    def action(self, action_idx):
        return self._actions[action_idx]

class SMKTimeTrialActionWrapperV1(gym.ActionWrapper):
    """
    Optimized Action Wrapper specifically for SNES Mario Kart Time Trials.
    Uses a Tuple for strict immutability and O(1) reference lookups.
    """
    BUTTONS = ["B", "Y", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A", "X", "L", "R"]

    def __init__(self, env):
        super().__init__(env)
        self.btn_idx = {btn: i for i, btn in enumerate(self.BUTTONS)}
        
        # Converted to a tuple for immutability
        self._actions = tuple(self._create_time_trial_actions())
        
        self.action_space = gym.spaces.Discrete(len(self._actions))

    def _create_action(self, *pressed_buttons):
        action = np.zeros(12, dtype=np.int8)
        for btn in pressed_buttons:
            if btn in self.btn_idx:
                action[self.btn_idx[btn]] = 1
                
        action[self.btn_idx["B"]] = 1 # Always accelerate
        return action

    def _create_time_trial_actions(self):
        # Yielding or returning a list here is fine, the __init__ converts it to a tuple
        return [
            self._create_action(),                        
            self._create_action("LEFT"),                  
            self._create_action("RIGHT"),                 
            self._create_action("R", "LEFT"),             
            self._create_action("R", "RIGHT"),            
            self._create_action("R"),                     
        ]

    def action(self, action_idx):
        # O(1) tuple lookup returning a reference to the existing np array
        return self._actions[action_idx]