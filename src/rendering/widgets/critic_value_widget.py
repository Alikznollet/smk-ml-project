import dearpygui.dearpygui as dpg
import numpy as np
from collections import deque
from src.rendering.dpg_widget import DPGWidget

class CriticValueWidget(DPGWidget):
    """Scrolling line plot displaying the AI's real-time future reward prediction."""
    def __init__(self, max_frames: int = 300):
        self.max_frames = max_frames
        self.x_data = deque(maxlen=max_frames)
        self.y_data = deque(maxlen=max_frames)
        self.frame_step = 0
        
        self.plot_tag = f"plot_critic_{id(self)}"
        self.xaxis_tag = f"xaxis_critic_{id(self)}"
        self.yaxis_tag = f"yaxis_critic_{id(self)}"
        self.series_tag = f"series_critic_{id(self)}"

    def build(self, parent_tag: str):
        with dpg.group(parent=parent_tag):
            dpg.add_text("CRITIC VALUE (ANXIETY)", color=(200, 100, 250))
            with dpg.plot(height=120, width=-1, tag=self.plot_tag):
                dpg.add_plot_axis(dpg.mvXAxis, show=False, tag=self.xaxis_tag)
                with dpg.plot_axis(dpg.mvYAxis, tag=self.yaxis_tag):
                    dpg.add_line_series([], [], tag=self.series_tag)

    def update(self, obs: np.ndarray, action: np.ndarray, info: dict, reward: float):
        value = info.get("critic_value", 0.0)
        self.frame_step += 1
        self.x_data.append(self.frame_step)
        self.y_data.append(value)
        
        dpg.set_value(self.series_tag, [list(self.x_data), list(self.y_data)])
        dpg.fit_axis_data(self.yaxis_tag)
        dpg.fit_axis_data(self.xaxis_tag)
