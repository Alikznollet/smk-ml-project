import cv2
import numpy as np
import dearpygui.dearpygui as dpg
import datetime
import imageio
import src.config.config as cfg
from src.rendering.dpg_widget import DPGWidget

class RecorderWidget(DPGWidget):
    def __init__(self, frame_height: int, frame_width: int, fps: int = 60, export_scale: int = 3):
        self.fps = fps
        self.is_recording = False
        self.writer = None
        
        # Safely format ISO time for Windows host compatibility and use .mp4
        safe_time = datetime.datetime.now().isoformat().replace(':', '-')
        self.out_path = cfg.VIDEO_DIR / f"{safe_time}.mp4"

        # Set exact video dimensions (e.g., 256x224 scaled by 3 -> 768x672)
        self.export_w = frame_width * export_scale
        self.export_h = frame_height * export_scale

        self.btn_tag = f"rec_btn_{id(self)}"
        self.status_tag = f"rec_status_{id(self)}"

    def build(self, parent_tag: str):
        with dpg.group(parent=parent_tag):
            dpg.add_text("GAMEPLAY RECORDER", color=(250, 150, 50))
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
            # Use imageio with the H.264 codec to guarantee Discord/VS Code playback without lag
            self.writer = imageio.get_writer(
                self.out_path, 
                fps=self.fps, 
                codec='libx264',
                quality=8,
                macro_block_size=None
            )
            dpg.configure_item(self.btn_tag, label="Stop Recording")
            dpg.set_value(self.status_tag, f"Status: RECORDING to {self.out_path.name}")
            dpg.configure_item(self.status_tag, color=(250, 50, 50))
        else:
            self._close_writer()
            dpg.configure_item(self.btn_tag, label="Start Recording")
            dpg.set_value(self.status_tag, f"Status: SAVED {self.out_path.name}")
            dpg.configure_item(self.status_tag, color=(50, 250, 50))

    def _draw_controller_overlay(self, frame: np.ndarray, action: np.ndarray) -> np.ndarray:
        """Burns a translucent SNES controller directly over the bottom of the video."""
        overlay = frame.copy()
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        # Position the controller at the bottom center of the game screen
        cx = self.export_w // 2
        cy = self.export_h - 70

        # Draw a translucent gray background for the controller shell
        cv2.rectangle(overlay, (cx - 150, cy - 50), (cx + 150, cy + 50), (30, 30, 30), -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        is_pressed = lambda idx: action[idx] > 0 if (isinstance(action, np.ndarray) and action.size >= 12) else False
        
        # Colors are naturally in RGB format because imageio doesn't require BGR hacks
        on_color = (50, 255, 50)  # Neon Green
        off_color = (90, 90, 90)  # Dull Gray

        def draw_btn(x, y, label, active, is_circle=False):
            color = on_color if active else off_color
            text_color = (0, 0, 0) if active else (200, 200, 200)
            if is_circle:
                cv2.circle(frame, (x, y), 12, color, -1, cv2.LINE_AA)
                cv2.putText(frame, label, (x - 6, y + 4), font, 0.4, text_color, 2 if active else 1)
            else:
                cv2.rectangle(frame, (x - 12, y - 12), (x + 12, y + 12), color, -1)
                if label:
                    cv2.putText(frame, label, (x - 10, y + 4), font, 0.4, text_color, 2 if active else 1)

        # Bumpers (Drawn slightly above the shell base)
        draw_btn(cx - 110, cy - 65, "L", is_pressed(10))
        draw_btn(cx + 110, cy - 65, "R", is_pressed(11))
        
        # D-Pad
        draw_btn(cx - 110, cy - 20, "U", is_pressed(4))
        draw_btn(cx - 110, cy + 20, "D", is_pressed(5))
        draw_btn(cx - 130, cy, "L", is_pressed(6))
        draw_btn(cx - 90, cy, "R", is_pressed(7))
        cv2.rectangle(frame, (cx - 118, cy - 10), (cx - 102, cy + 10), on_color if any([is_pressed(4),is_pressed(5),is_pressed(6),is_pressed(7)]) else off_color, -1)
        
        # Center Start/Select
        draw_btn(cx - 20, cy + 10, "SEL", is_pressed(2))
        draw_btn(cx + 20, cy + 10, "SRT", is_pressed(3))
        
        # Face Buttons
        draw_btn(cx + 110, cy - 20, "X", is_pressed(9), True)
        draw_btn(cx + 110, cy + 20, "B", is_pressed(0), True)
        draw_btn(cx + 90, cy, "Y", is_pressed(1), True)
        draw_btn(cx + 130, cy, "A", is_pressed(8), True)

        return frame

    def update(self, obs: np.ndarray, action: np.ndarray, info: dict, reward: float):
        if self.is_recording and self.writer is not None:
            # 1. Format to uint8
            frame = obs
            if frame.dtype != np.uint8:
                frame = (frame * 255).astype(np.uint8) if frame.max() <= 1.0 else frame.astype(np.uint8)
                
            # 2. Upscale the game feed FIRST so the controller graphics draw at HD resolution
            # Note: No cvtColor RGB2BGR needed! imageio expects native RGB.
            upscaled = cv2.resize(frame, (self.export_w, self.export_h), interpolation=cv2.INTER_NEAREST)
            
            # 3. Burn the translucent controller directly onto the upscaled feed
            final_frame = self._draw_controller_overlay(upscaled, action)
            
            # 4. Write the frame to the video file using append_data
            self.writer.append_data(final_frame)

    def _close_writer(self):
        if self.writer is not None:
            # imageio uses .close() instead of cv2's .release()
            self.writer.close()
            self.writer = None

    def close(self):
        self._close_writer()
        self.is_recording = False
