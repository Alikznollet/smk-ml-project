from src.rendering.dpg_widget import DPGWidget
import numpy as np
import dearpygui.dearpygui as dpg
import src.config.config as cfg
import datetime
import cv2

class RecorderWidget(DPGWidget):
		def __init__(self, frame_height: int, frame_width: int, fps: int = 60, export_scale: int = 3):
				self.export_w = frame_width * export_scale
				self.export_h = frame_height * export_scale
				self.fps = fps
				
				self.is_recording = False
				self.writer = None
				self.out_path = cfg.VIDEO_DIR / f"{datetime.datetime.now().isoformat()}.mp4"
				
				self.btn_tag = f"rec_btn_{id(self)}"
				self.status_tag = f"rec_status_{id(self)}"

		def build(self, parent_tag: str):
				with dpg.group(parent=parent_tag):
						dpg.add_text("VIDEO EXPORT (WITH HUD)", color=(250, 150, 50))
						dpg.add_separator()
						dpg.add_button(
								label="Start Recording", tag=self.btn_tag, 
								width=-1, height=40, callback=self.toggle_recording
						)
						dpg.add_text("Status: STANDBY", tag=self.status_tag, color=(150, 150, 150))
						dpg.add_spacer(height=10)

		def toggle_recording(self):
				self.is_recording = not self.is_recording
				
				if self.is_recording:
						fourcc = cv2.VideoWriter_fourcc(*'mp4v')
						self.writer = cv2.VideoWriter(str(self.out_path), fourcc, self.fps, (self.export_w, self.export_h))
						
						dpg.configure_item(self.btn_tag, label="Stop Recording")
						dpg.set_value(self.status_tag, f"Status: RECORDING to {self.out_path.name}")
						dpg.configure_item(self.status_tag, color=(250, 50, 50))
				else:
						self._close_writer()
						dpg.configure_item(self.btn_tag, label="Start Recording")
						dpg.set_value(self.status_tag, f"Status: SAVED {self.out_path.name}")
						dpg.configure_item(self.status_tag, color=(50, 250, 50))

		def _draw_hud(self, frame: np.ndarray, action: np.ndarray, info: dict) -> np.ndarray:
				"""Burns a clean racing HUD directly onto the video frame."""
				# Setup coordinates relative to our upscaled frame size
				pad = 20
				font = cv2.FONT_HERSHEY_SIMPLEX
				
				# 1. Draw a dark translucent backdrop at the bottom for readability
				hud_bg = frame.copy()
				cv2.rectangle(hud_bg, (0, self.export_h - 80), (self.export_w, self.export_h), (0, 0, 0), -1)
				# Blend the backdrop (70% opacity)
				frame = cv2.addWeighted(hud_bg, 0.7, frame, 0.3, 0)

				# 2. Extract telemetry
				speed = int(info.get('kart1_speed', 0))
				lap = info.get('lap', 1)
				
				# 3. Draw Speed and Lap Text
				cv2.putText(frame, f"SPEED: {speed}", (pad, self.export_h - pad - 10), font, 1.0, (255, 255, 255), 2)
				cv2.putText(frame, f"LAP: {lap}/5", (pad, self.export_h - pad - 45), font, 0.8, (200, 200, 200), 2)

				# 4. Draw Input Status (Assuming action map: [B/Gas(0), Y/Brake(1), ..., Left(6), Right(7)])
				# We will draw simple colored boxes that light up when the AI presses them
				
				# Action mappings based on your earlier configuration
				is_gas = action[0] > 0
				is_brake = action[1] > 0
				is_left = action[6] > 0
				is_right = action[7] > 0

				# Draw Gas (Green)
				gas_color = (0, 255, 0) if is_gas else (50, 50, 50)
				cv2.rectangle(frame, (self.export_w - 200, self.export_h - 60), (self.export_w - 150, self.export_h - pad), gas_color, -1)
				cv2.putText(frame, "GAS", (self.export_w - 195, self.export_h - 35), font, 0.6, (0,0,0) if is_gas else (255,255,255), 2)

				# Draw Brake (Red)
				brake_color = (0, 0, 255) if is_brake else (50, 50, 50)
				cv2.rectangle(frame, (self.export_w - 260, self.export_h - 60), (self.export_w - 210, self.export_h - pad), brake_color, -1)
				cv2.putText(frame, "BRK", (self.export_w - 258, self.export_h - 35), font, 0.6, (255,255,255), 2)

				# Draw Steering Indicators (Blue Arrows)
				steer_color = (255, 150, 50) # BGR (Blueish)
				if is_left:
						cv2.arrowedLine(frame, (self.export_w - 320, self.export_h - 40), (self.export_w - 360, self.export_h - 40), steer_color, 4, tipLength=0.5)
				if is_right:
						cv2.arrowedLine(frame, (self.export_w - 320, self.export_h - 40), (self.export_w - 280, self.export_h - 40), steer_color, 4, tipLength=0.5)

				return frame

		def update(self, obs: np.ndarray, action: np.ndarray, info: dict, reward: float):
				if self.is_recording and self.writer is not None:
						# 1. Format array
						frame = obs
						if frame.dtype != np.uint8:
								frame = (frame * 255).astype(np.uint8) if frame.max() <= 1.0 else frame.astype(np.uint8)
						
						# 2. RGB to BGR for OpenCV
						bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
						
						# 3. Upscale FIRST (so our text doesn't look pixelated!)
						bgr_frame = cv2.resize(bgr_frame, (self.export_w, self.export_h), interpolation=cv2.INTER_NEAREST)
						
						# 4. Burn the HUD into the high-res frame
						final_frame = self._draw_hud(bgr_frame, action, info)
								
						self.writer.write(final_frame)

		def _close_writer(self):
				if self.writer is not None:
						self.writer.release()
						self.writer = None

		def close(self):
				self._close_writer()
				self.is_recording = False
