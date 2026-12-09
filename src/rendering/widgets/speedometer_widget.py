from src.rendering.dpg_widget import DPGWidget
import numpy as np
import dearpygui.dearpygui as dpg

class SpeedometerWidget(DPGWidget):
	def __init__(self, expected_max_speed: float = 1200.0, history_len: int = 150):
		# We track max speed to normalize the progress bar gauge (0.0 to 1.0)
		self.max_speed = expected_max_speed
		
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
			
	def update(self, obs: np.ndarray, action: np.ndarray, info: dict, reward: float):
		# Extract raw speed from RAM
		speed = float(info.get('kart1_speed', 0))
		
		# 1. Update text
		dpg.set_value(self.txt_tag, f"Current Speed: {int(speed)}")
		
		# 2. Update horizontal gauge
		# Clamp the value between 0.0 and 1.0 so the bar doesn't break if speed spikes
		normalized_speed = max(0.0, min(speed / self.max_speed, 1.0))
		dpg.set_value(self.bar_tag, normalized_speed)
