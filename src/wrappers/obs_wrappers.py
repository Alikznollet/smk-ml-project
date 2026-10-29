import gymnasium as gym
import numpy as np
from gymnasium import spaces
import src.config.config as cfg
import math

# Rom addresses for lists of checkpoints and their sizes.
TARGET_OFFSETS = {
    0: (0x60F5A, 90),   1: (0x61CA9, 111),  2: (0x6198E, 99),   3: (0x61AA1, 105),
    4: (0x61883, 105),  5: (0x61B96, 72),   6: (0x607C7, 135),  7: (0x6090B, 111),
    8: (0x60ABE, 198),  9: (0x6063F, 120), 10: (0x61626, 108), 11: (0x61348, 87),
    12: (0x61528, 69), 13: (0x6121D, 153), 14: (0x6175E, 123), 15: (0x61447, 105),
    16: (0x60E6E, 75), 17: (0x61093, 138), 18: (0x60C16, 87),  19: (0x60D48, 138)
}

class RetroImageObservationWrapper(gym.ObservationWrapper):
    """Standard Image"""

    def observation(self, obs):
        return obs

class NormalizedRamObservationWrapper(gym.ObservationWrapper):
    """Normalized RAM"""

    ram_vars = {
        "kart1_speed": 1200.0,
        "kart1_direction": 255.0, 
        "surface": 100.0, 
        "item_box": 15.0, 
        "coins": 10.0,
        "isTurnedAround": 1.0,
    }

    def __init__(self, env):
        super().__init__(env)
        _, ram = _probe(env)
        self.observation_space = spaces.Box(0, 255, shape=ram.shape, dtype=np.uint8)

    def observation(self, obs):
        return np.asarray(self.env.unwrapped.get_ram(), dtype=np.uint8)


class RetroImageRamObservationWrapper(gym.ObservationWrapper):
    """RAM + Image"""

    def __init__(self, env):
        super().__init__(env)
        _, ram = _probe(env)
        self.observation_space = spaces.Dict(
            {
                # Explicitly define the downscaled shape
                "image": spaces.Box(0, 255, shape=(84, 84, 1), dtype=np.uint8),
                "ram": spaces.Box(0, 255, shape=ram.shape, dtype=np.uint8),
            }
        )

    def observation(self, obs):
        retro_env = self.env.unwrapped
        
        # 1. Grab raw screen and apply the conversion
        raw_screen = retro_env.get_screen()
        gray = cv2.cvtColor(raw_screen, cv2.COLOR_RGB2GRAY)
        small_image = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
        
        return {
            "image": small_image[:, :, None], # Add channel dimension for CnnPolicy
            "ram": np.asarray(retro_env.get_ram(), dtype=np.uint8),
        }


# Optional: read only specific named variables (defined in the game's data.json)
# instead of the full RAM dump. Much smaller and far easier to learn from.
class RetroVariablesObservationWrapper(gym.ObservationWrapper):
    """Variables (Improved RAM)"""

    def __init__(self, env, names):
        super().__init__(env)
        self.names = list(names)
        env.reset()
        known = env.unwrapped.data.lookup_all()
        missing = [n for n in self.names if n not in known]
        if missing:
            raise KeyError(f"Variables not in data.json: {missing}. Available: {list(known)}")
        # 1. Parse the ROM once on startup
        self.track_waypoints = self._load_waypoints_from_rom(cfg.BASE_DIR.parent / "data/SuperMarioKart-Snes/rom.sfc")
        
        # Observation space: The RAM vars + 2 extra floats (relative_angle, distance)
        # Bounded perfectly between -1.0 and +1.0
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(len(self.ram_vars) + 2,), dtype=np.float32
        )

    def _load_waypoints_from_rom(self, rom_path: str) -> dict:
        waypoints = {}
        with open(rom_path, "rb") as f:
            for course_id, (offset, length) in TARGET_OFFSETS.items():
                f.seek(offset)
                raw_bytes = f.read(length)
                
                track_pts = []
                # Read 2 bytes at a time (X tile, Y tile)
                for i in range(0, length, 2):
                    if i + 1 < length:
                        # Convert tile coordinate to pixel coordinate (* 8)
                        x_pixel = raw_bytes[i] * 8
                        y_pixel = raw_bytes[i+1] * 8
                        track_pts.append((x_pixel, y_pixel))
                        
                waypoints[course_id] = track_pts
        return waypoints

    def _get_relative_angle(self, kart_x, kart_y, kart_heading, target_x, target_y):
        """Calculates the angle difference between where the kart is facing and the target."""
        # 1. Find the absolute angle to the target
        dy = target_y - kart_y
        dx = target_x - kart_x
        # math.atan2 returns radians between -pi and pi
        target_angle_rad = math.atan2(dy, dx)
        
        # 2. Convert kart heading (0-255) to radians (-pi to pi)
        # In SMK, 0 is usually facing East (Right), 64 is South, 128 is West, 192 is North
        kart_angle_rad = (kart_heading / 255.0) * (2 * math.pi)
        
        # 3. Calculate difference and wrap to [-pi, pi]
        angle_diff = target_angle_rad - kart_angle_rad
        angle_diff = (angle_diff + math.pi) % (2 * math.pi) - math.pi
        
        # 4. Normalize to [-1.0, 1.0] for the neural network
        return angle_diff / math.pi

    def observation(self, obs):
        info = self.env.unwrapped.data.lookup_all()
        ram_array = []
        
        # 1. Process standard variables exactly like before
        for name, max_val in self.ram_vars.items():
            scaled_val = (info.get(name, 0) / max_val) * 2.0 - 1.0
            ram_array.append(np.clip(scaled_val, -1.0, 1.0))
            
        # 2. Advanced GPS calculations!
        course_id = info.get("course", 0)
        cp_id = info.get("current_checkpoint", 0)
        
        # Fallback to zeros if course/checkpoint somehow goes out of bounds
        rel_angle = 0.0
        norm_dist = 0.0
        
        if course_id in self.track_waypoints:
            course_pts = self.track_waypoints[course_id]
            
            if 0 <= cp_id < len(course_pts):
                target_x, target_y = course_pts[cp_id]
                kart_x = info.get("kart1_X", 0)
                kart_y = info.get("kart1_Y", 0)
                kart_heading = info.get("kart1_direction", 0)
                
                # Compute Angle
                rel_angle = self._get_relative_angle(kart_x, kart_y, kart_heading, target_x, target_y)
                
                # Compute Distance
                raw_dist = math.sqrt((target_x - kart_x)**2 + (target_y - kart_y)**2)
                # Normalize distance (Assuming max distance on a 1024x1024 map is ~1448)
                norm_dist = np.clip((raw_dist / 1448.0) * 2.0 - 1.0, -1.0, 1.0)
                
        # 3. Append our new "GPS" metrics to the state vector
        ram_array.extend([rel_angle, norm_dist])
        
        return np.array(ram_array, dtype=np.float32)

class HybridImageRamWrapper(gym.ObservationWrapper):
    """Hybrid Image & Normalized RAM"""

    def __init__(self, env):
        super().__init__(env)
        
        # Instantiate the RAM wrapper NOT as part of the environment chain, 
        # but purely as a helper object to reuse its __init__ and observation() logic.
        self.ram_helper = NormalizedRamObservationWrapper(env)
        
        # Build the Dict space using the current env's space (Image) 
        # and the helper's space (RAM)
        self.observation_space = spaces.Dict({
            "image": env.observation_space,
            "ram": self.ram_helper.observation_space
        })

    def observation(self, obs):
        # 'obs' here is the image array passed up from the environment
        return {
            "image": obs,
            "ram": self.ram_helper.observation(obs)
        }
