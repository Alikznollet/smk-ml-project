import dearpygui.dearpygui as dpg
import numpy as np
from abc import ABC, abstractmethod
from enum import Enum
from collections import deque

class Dock(Enum):
	CENTER = "dock_center"
	TOP = "dock_top"
	BOTTOM = "dock_bottom"
	LEFT = "dock_left"
	RIGHT = "dock_right"

class DPGWidget(ABC):
	@abstractmethod
	def build(self, parent_tag: str):
		pass

	def update(self, obs: np.ndarray, action: np.ndarray, info: dict, reward: float):
		pass

#
# Widgets
#

class GameScreenWidget(DPGWidget):
	def __init__(self, frame_height: int, frame_width: int, scale: int = 2):
		self.h = frame_height
		self.w = frame_width
		self.scale = scale
		self.texture_tag = f"tex_game_{id(self)}"
		self.image_tag = f"img_game_{id(self)}"
		self.parent_tag = None

	def _format_frame(self, obs: np.ndarray) -> np.ndarray:
		# Convert RGB uint8 to normalized RGBA float32 flat buffer
		img = obs.astype(np.float32) / 255.0
		alpha = np.ones((self.h, self.w, 1), dtype=np.float32)
		return np.concatenate((img, alpha), axis=2).flatten()

	def build(self, parent_tag: str):
		self.parent_tag = parent_tag
		# Create blank initial texture in the texture registry
		blank = np.zeros(self.h * self.w * 4, dtype=np.float32)
		with dpg.texture_registry(show=False):
			dpg.add_dynamic_texture(
				width=self.w, height=self.h,
				default_value=blank, tag=self.texture_tag
			)
		dpg.add_image(
			self.texture_tag,
			parent=parent_tag, 
			tag=self.image_tag
		)

	def update(self, obs: np.ndarray, action: np.ndarray, info: dict, reward: float):
		dpg.set_value(self.texture_tag, self._format_frame(obs))

		# --- DYNAMIC AUTO-SCALING ---
		# 1. Ask DPG how big the window currently is
		# We subtract a few pixels to account for the window's borders and title bar
		avail_w = dpg.get_item_width(self.parent_tag) - 16  
		avail_h = dpg.get_item_height(self.parent_tag) - 36 

		if avail_w > 0 and avail_h > 0:
			# 2. Calculate the absolute largest scale we can use without distorting Mario
			scale = min(avail_w / self.w, avail_h / self.h)
			
			new_w = int(self.w * scale)
			new_h = int(self.h * scale)
			
			# 3. Force the image to stretch to the new dimensions
			dpg.configure_item(self.image_tag, width=new_w, height=new_h)

class SpeedometerWidget(DPGWidget):
    def __init__(self, expected_max_speed: float = 1200.0, history_len: int = 150):
        # We track max speed to normalize the progress bar gauge (0.0 to 1.0)
        self.max_speed = expected_max_speed
        self.history = deque([0.0] * history_len, maxlen=history_len)
        
        # Unique DPG tags based on instance ID to prevent collisions
        self.txt_tag = f"spd_txt_{id(self)}"
        self.bar_tag = f"spd_bar_{id(self)}"
        self.plot_tag = f"spd_plot_{id(self)}"

    def build(self, parent_tag: str):
        with dpg.group(parent=parent_tag):
            dpg.add_text("SPEEDOMETER", color=(50, 250, 150))
            dpg.add_separator()
            
            # 1. Digital Readout
            dpg.add_text("Current Speed: 0", tag=self.txt_tag)
            
            dpg.add_spacer(height=5)
            
            # 2. Instant RPM/Throttle Gauge (Fills up as kart accelerates)
            # width=-1 forces it to span the entire width of its parent window
            dpg.add_progress_bar(
                tag=self.bar_tag, 
                default_value=0.0, 
                width=-1, 
                height=20,
                overlay="Acceleration"
            )
            
            dpg.add_spacer(height=10)
            
            # 3. Rolling Time-Series Plot (Visualizes momentum loss on corners)
            dpg.add_simple_plot(
                label="Trajectory Momentum", 
                tag=self.plot_tag, 
                default_value=list(self.history), 
                height=-1, 
                width=-1 
            )

    def update(self, obs: np.ndarray, action: np.ndarray, info: dict, reward: float):
        # Extract raw speed from RAM
        speed = float(info.get('kart1_speed', 0))
        
        # 1. Update text
        dpg.set_value(self.txt_tag, f"Current Speed: {int(speed)}")
        
        # 2. Update horizontal gauge
        # Clamp the value between 0.0 and 1.0 so the bar doesn't break if speed spikes
        normalized_speed = max(0.0, min(speed / self.max_speed, 1.0))
        dpg.set_value(self.bar_tag, normalized_speed)
        
        # 3. Update rolling plot
        self.history.append(speed)
        dpg.set_value(self.plot_tag, list(self.history))

