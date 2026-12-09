import dearpygui.dearpygui as dpg
import numpy as np
from collections import deque
from src.rendering.dpg_widget import DPGWidget

class ActionProbabilityWidget(DPGWidget):
    """Displays progress bars for the network's top 3 action choices."""
    def __init__(self):
        self.bars = []

    def build(self, parent_tag: str):
        with dpg.group(parent=parent_tag):
            dpg.add_text("ACTION CONFIDENCE", color=(50, 200, 250))
            for i in range(3):
                tag = f"prob_bar_{i}_{id(self)}"
                self.bars.append(tag)
                # DPG progress bars take a value from 0.0 to 1.0
                dpg.add_progress_bar(tag=tag, width=-1, default_value=0.0, overlay="Action ID: -- (0%)")
            dpg.add_spacer(height=5)

    def update(self, obs: np.ndarray, action: np.ndarray, info: dict, reward: float):
        probs = info.get("action_probs", [])
        if len(probs) > 0:
            # Get indices of the top 3 highest probabilities
            top_3_idx = np.argsort(probs)[-3:][::-1]
            
            for i, action_idx in enumerate(top_3_idx):
                prob_val = probs[action_idx]
                overlay_text = f"Action ID: {action_idx} ({prob_val * 100:.1f}%)"
                dpg.set_value(self.bars[i], float(prob_val))
                dpg.configure_item(self.bars[i], overlay=overlay_text)
