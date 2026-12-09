from src.rendering.dpg_widget import DPGWidget
import numpy as np
import dearpygui.dearpygui as dpg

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
		rect_size = dpg.get_item_rect_size(self.parent_tag)
		avail_w = rect_size[0]
		avail_h = rect_size[1]

		if avail_w > 0 and avail_h > 0:
			# 2. Calculate the absolute largest scale we can use without distorting Mario
			scale = min(avail_w / self.w, avail_h / self.h)
			
			new_w = int(self.w * scale)
			new_h = int(self.h * scale)
			
			# 3. Force the image to stretch to the new dimensions
			dpg.configure_item(self.image_tag, width=new_w, height=new_h)
