import numpy as np
import dearpygui.dearpygui as dpg
from src.rendering.dpg_widget import DPGWidget

class ControllerStateWidget(DPGWidget):
    def __init__(self):
        self.btns = ["B", "Y", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A", "X", "L", "R"]
        self.btn_idx = {btn: i for i, btn in enumerate(self.btns)}
        self.tags = {btn: f"ctrl_draw_{btn}_{id(self)}" for btn in self.btns}

    def build(self, parent_tag: str):
        with dpg.group(parent=parent_tag):
            dpg.add_text("LIVE CONTROLLER INPUTS", color=(150, 250, 250))
            dpg.add_separator()

            # Create a drawing canvas
            with dpg.drawlist(width=320, height=140):
                # Controller Shell Background
                dpg.draw_rectangle((10, 20), (310, 130), color=(100, 100, 100), fill=(40, 40, 40), rounding=40)

                # --- BUMPERS ---
                dpg.draw_rectangle((40, 10), (100, 25), tag=self.tags["L"], color=(0,0,0), fill=(80,80,80), rounding=5)
                dpg.draw_text((65, 8), "L", size=14)
                
                dpg.draw_rectangle((220, 10), (280, 25), tag=self.tags["R"], color=(0,0,0), fill=(80,80,80), rounding=5)
                dpg.draw_text((245, 8), "R", size=14)

                # --- D-PAD (Left Side) ---
                dpg.draw_rectangle((60, 45), (80, 65), tag=self.tags["UP"], color=(0,0,0), fill=(80,80,80))
                dpg.draw_rectangle((60, 85), (80, 105), tag=self.tags["DOWN"], color=(0,0,0), fill=(80,80,80))
                dpg.draw_rectangle((40, 65), (60, 85), tag=self.tags["LEFT"], color=(0,0,0), fill=(80,80,80))
                dpg.draw_rectangle((80, 65), (100, 85), tag=self.tags["RIGHT"], color=(0,0,0), fill=(80,80,80))
                dpg.draw_rectangle((60, 65), (80, 85), color=(0,0,0), fill=(80,80,80)) # Center gap filler

                # --- MIDDLE (Select / Start) ---
                dpg.draw_rectangle((120, 80), (145, 90), tag=self.tags["SELECT"], color=(0,0,0), fill=(80,80,80), rounding=4)
                dpg.draw_text((118, 95), "SEL", size=11)
                
                dpg.draw_rectangle((165, 80), (190, 90), tag=self.tags["START"], color=(0,0,0), fill=(80,80,80), rounding=4)
                dpg.draw_text((163, 95), "SRT", size=11)

                # --- FACE BUTTONS (Right Side Diamond) ---
                dpg.draw_circle((250, 50), 12, tag=self.tags["X"], color=(0,0,0), fill=(80,80,80))
                dpg.draw_text((245, 43), "X", size=14)
                
                dpg.draw_circle((250, 100), 12, tag=self.tags["B"], color=(0,0,0), fill=(80,80,80))
                dpg.draw_text((245, 93), "B", size=14)
                
                dpg.draw_circle((225, 75), 12, tag=self.tags["Y"], color=(0,0,0), fill=(80,80,80))
                dpg.draw_text((220, 68), "Y", size=14)
                
                dpg.draw_circle((275, 75), 12, tag=self.tags["A"], color=(0,0,0), fill=(80,80,80))
                dpg.draw_text((270, 68), "A", size=14)

    def update(self, obs: np.ndarray, action: np.ndarray, info: dict, reward: float):
        if isinstance(action, np.ndarray) and action.size >= 12:
            for btn, idx in self.btn_idx.items():
                is_pressed = action[idx] > 0
                # Neon green if pressed, dull gray if resting
                color = (50, 255, 50, 255) if is_pressed else (80, 80, 80, 255)
                
                # In DPG drawlists, we update the 'fill' property
                dpg.configure_item(self.tags[btn], fill=color)
