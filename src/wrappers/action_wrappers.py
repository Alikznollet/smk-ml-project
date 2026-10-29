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

    CHOICES = {
        "action_level": ["simple", "complex"]
    }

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
    Agent must now explicitly choose to press "B" to accelerate.
    """
    BUTTONS = ["B", "Y", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A", "X", "L", "R"]

    def __init__(self, env):
        super().__init__(env)
        self.btn_idx = {btn: i for i, btn in enumerate(self.BUTTONS)}
        
        # Converted to a tuple for immutability
        self._actions = tuple(self._create_time_trial_actions())
        
        # Action space is still Discrete, but now size is 12 instead of 6
        self.action_space = gym.spaces.Discrete(len(self._actions))

    def _create_action(self, *pressed_buttons):
        action = np.zeros(12, dtype=np.int8)
        for btn in pressed_buttons:
            if btn in self.btn_idx:
                action[self.btn_idx[btn]] = 1
                
        # Removed: action[self.btn_idx["B"]] = 1 
        return action

    def _create_time_trial_actions(self):
        return [
            # --- NON-ACCELERATING ACTIONS ---
            self._create_action(),                        # 0: Coasting / No-op
            self._create_action("LEFT"),                  # 1: Steer Left
            self._create_action("RIGHT"),                 # 2: Steer Right
            self._create_action("R", "LEFT"),             # 3: Hop Left
            self._create_action("R", "RIGHT"),            # 4: Hop Right
            self._create_action("R"),                     # 5: Hop Straight
            
            # --- ACCELERATING ACTIONS ---
            self._create_action("B"),                     # 6: Accelerate Straight
            self._create_action("B", "LEFT"),             # 7: Accelerate + Steer Left
            self._create_action("B", "RIGHT"),            # 8: Accelerate + Steer Right
            self._create_action("B", "R", "LEFT"),        # 9: Accelerate + Drift Left
            self._create_action("B", "R", "RIGHT"),       # 10: Accelerate + Drift Right
            self._create_action("B", "R"),                # 11: Accelerate + Hop Straight
        ]


    def action(self, action_idx):
        # O(1) tuple lookup returning a reference to the existing np array
        return self._actions[action_idx]

class AlwaysAccelerateActionWrapper(gym.ActionWrapper):
    """
    Optimized for Time Trials. The 'B' (Accelerate) button is permanently held down.
    The agent only chooses how to steer and when to hop/drift.
    """
    BUTTONS = ["B", "Y", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A", "X", "L", "R"]

    def __init__(self, env):
        super().__init__(env)
        self.btn_idx = {btn: i for i, btn in enumerate(self.BUTTONS)}
        
        self._actions = [
            self._create_action(),             # 0: Drive Straight (B is auto-added)
            self._create_action("LEFT"),       # 1: Steer Left
            self._create_action("RIGHT"),      # 2: Steer Right
            self._create_action("R"),          # 3: Hop Straight
            self._create_action("R", "LEFT"),  # 4: Drift/Hop Left
            self._create_action("R", "RIGHT"), # 5: Drift/Hop Right
        ]
        
        self.action_space = gym.spaces.Discrete(len(self._actions))

    def _create_action(self, *pressed_buttons):
        action = np.zeros(12, dtype=np.int8)
        # 1. ALWAYS press B
        action[self.btn_idx["B"]] = 1 
        # 2. Add the agent's chosen steering/hopping
        for btn in pressed_buttons:
            action[self.btn_idx[btn]] = 1
        return action

    def action(self, action_idx):
        return self._actions[action_idx]