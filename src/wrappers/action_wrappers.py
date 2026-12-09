import gymnasium as gym
import numpy as np

class DefaultActionWrapper(gym.ActionWrapper):
    """Default Emulator Actions (Lua/JSON)"""
    def __init__(self, env):
        super().__init__(env)

    def action(self, action_idx):
        return action_idx

class SuperMarioKartActionWrapper(gym.ActionWrapper):
    """
    SNES Mario Kart Action Wrapper.\n
    Contains different action spaces for different levels of complexity, from simple driving to advanced drifting and item usage.
    """

    # Standard SNES layout for gym-retro / stable-retro:
    # 0: B, 1: Y, 2: SELECT, 3: START, 4: UP, 5: DOWN, 6: LEFT, 7: RIGHT, 8: A, 9: X, 10: L, 11: R
    
    # Define the exact button order expected by the emulator
    BUTTONS = ["B", "Y", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A", "X", "L", "R"]

    # Updated choices to include the intermediate curriculum steps
    CHOICES = {
        "action_level": [
            "gas_only",
            "gas_coast",
            "gas_coast_hop",
            "gas_drift",
            "simple", 
            "simple_drift", 
            "simple_hop", 
            "simple_item", 
            "complex"
        ]
    }

    def __init__(self, env, action_level="simple"):
        super().__init__(env)
        
        self.btn_idx = {btn: i for i, btn in enumerate(self.BUTTONS)}
        
        # Load the requested action set
        if action_level == "gas_only":
            self._actions = self._create_gas_only_actions()
        elif action_level == "gas_drift":
            self._actions = self._create_gas_drift_actions()
        elif action_level == "gas_coast":
            self._actions = self._create_gas_coast_actions()
        elif action_level == "gas_coast_hop":
            self._actions = self._create_gas_coast_hop_actions()
        elif action_level == "simple":
            self._actions = self._create_simple_actions()
        elif action_level == "simple_drift":
            self._actions = self._create_simple_drift_actions()
        elif action_level == "simple_hop":
            self._actions = self._create_simple_hop_actions()
        elif action_level == "simple_item":
            self._actions = self._create_simple_item_actions()
        elif action_level == "complex":
            self._actions = self._create_complex_actions()
        else:
            valid_choices = ", ".join(self.CHOICES["action_level"])
            raise ValueError(f"action_level must be one of: {valid_choices}")
            
        self.action_space = gym.spaces.Discrete(len(self._actions))

    def _create_action(self, *pressed_buttons):
        """Helper to safely build the 12-dim multi-binary array from button names."""
        action = np.zeros(12, dtype=np.int8)
        for btn in pressed_buttons:
            if btn in self.btn_idx:
                action[self.btn_idx[btn]] = 1
        return action

    def _create_gas_only_actions(self):
        """Constant gas: learn pure steering first (strict subset of all larger action sets)."""
        return [
            self._create_action("B"),               # 0: Accelerate
            self._create_action("B", "LEFT"),       # 1: Accel + Left
            self._create_action("B", "RIGHT"),      # 2: Accel + Right
        ]

    def _create_gas_coast_actions(self):
        """Constant gas + coast-steering (tightens turn radius on step 1 without brake/idle traps)."""
        return [
            self._create_action("B"),               # 0: Accelerate
            self._create_action("B", "LEFT"),       # 1: Accel + Left
            self._create_action("B", "RIGHT"),      # 2: Accel + Right
            self._create_action("LEFT"),            # 3: Coast + Left
            self._create_action("RIGHT"),           # 4: Coast + Right
        ]

    def _create_gas_coast_hop_actions(self):
        """gas_coast + neutral hop (clears bridge gaps and off-road bumps on step 1)."""
        actions = self._create_gas_coast_actions()
        actions.append(self._create_action("B", "R"))  # 5: Accel + Hop
        return actions

    def _create_gas_drift_actions(self):
        """Constant gas + directional drifting (no Do Nothing or brake traps)."""
        return [
            self._create_action("B"),               # 0: Accelerate
            self._create_action("B", "LEFT"),       # 1: Accel + Left
            self._create_action("B", "RIGHT"),      # 2: Accel + Right
            self._create_action("B", "R", "LEFT"),  # 3: Accel + Left + Drift
            self._create_action("B", "R", "RIGHT"), # 4: Accel + Right + Drift
        ]

    def _create_simple_actions(self):
        """Minimal actions for early RL training (driving and steering only)."""
        return [
            self._create_action(),                  # 0: Do Nothing
            self._create_action("B"),               # 1: Accelerate
            self._create_action("Y"),               # 2: Brake / Reverse
            self._create_action("B", "LEFT"),       # 3: Accel + Left
            self._create_action("B", "RIGHT"),      # 4: Accel + Right
        ]

    def _create_simple_drift_actions(self):
        """Simple actions + directional drifting."""
        actions = self._create_simple_actions()
        actions.extend([
            self._create_action("B", "R", "LEFT"),  # 5: Accel + Left + Drift
            self._create_action("B", "R", "RIGHT"), # 6: Accel + Right + Drift
        ])
        return actions

    def _create_simple_hop_actions(self):
        """Simple actions + neutral hopping."""
        actions = self._create_simple_actions()
        actions.extend([
            self._create_action("B", "R"),          # 5: Hop straight (no steering)
        ])
        return actions

    def _create_simple_item_actions(self):
        """Simple actions + directional item deployment."""
        actions = self._create_simple_actions()
        actions.extend([
            self._create_action("B", "A"),          # 5: Accel + Use Item (Neutral)
            self._create_action("B", "A", "UP"),    # 6: Accel + Throw Item Forward
            self._create_action("B", "A", "DOWN"),  # 7: Accel + Drop Item Backward
        ])
        return actions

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
            self._create_action("B", "A", "UP"),         # 10: Accel + Throw Item Forward
            self._create_action("B", "A", "DOWN"),       # 11: Accel + Drop Item Backward
            self._create_action("B", "R"),               # 12: Hop (dodging obstacles)
        ]

    def action(self, action_idx):
        return self._actions[action_idx]
