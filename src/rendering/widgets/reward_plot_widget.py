import dearpygui.dearpygui as dpg
import numpy as np
from collections import deque
from src.rendering.dpg_widget import DPGWidget

class RewardPlotWidget(DPGWidget):
    """Scrolling line plot displaying instantaneous step reward."""
    def __init__(self, max_frames: int = 300):
        self.max_frames = max_frames
        self.x_data = deque(maxlen=max_frames)
        self.y_data = deque(maxlen=max_frames)
        self.frame_step = 0
        
        self.xaxis_tag = f"xaxis_reward_{id(self)}"
        self.yaxis_tag = f"yaxis_reward_{id(self)}"
        self.series_tag = f"series_reward_{id(self)}"

    def build(self, parent_tag: str):
        with dpg.group(parent=parent_tag):
            dpg.add_text("INSTANTANEOUS REWARD", color=(100, 250, 100))
            with dpg.plot(height=100, width=-1):
                dpg.add_plot_axis(dpg.mvXAxis, show=False, tag=self.xaxis_tag)
                with dpg.plot_axis(dpg.mvYAxis, tag=self.yaxis_tag):
                    dpg.add_line_series([], [], tag=self.series_tag)
            dpg.add_spacer(height=5)

    def update(self, obs: np.ndarray, action: np.ndarray, info: dict, reward: float):
        self.frame_step += 1
        self.x_data.append(self.frame_step)
        self.y_data.append(reward)
        
        dpg.set_value(self.series_tag, [list(self.x_data), list(self.y_data)])
        dpg.fit_axis_data(self.yaxis_tag)
        dpg.fit_axis_data(self.xaxis_tag)
