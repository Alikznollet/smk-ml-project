import dearpygui.dearpygui as dpg
import numpy as np

from src.rendering.widgets.game_screen_widget import GameScreenWidget
from src.rendering.widgets.recorder_widget import RecorderWidget
from src.rendering.widgets.speedometer_widget import SpeedometerWidget
from src.rendering.widgets.controller_state_widget import ControllerStateWidget
from src.rendering.widgets.critic_value_widget import CriticValueWidget
from src.rendering.widgets.reward_plot_widget import RewardPlotWidget
from src.rendering.widgets.action_probability_widget import ActionProbabilityWidget
from src.rendering.widgets.ram_state_widget import RamStateWidget
from src.rendering.dpg_widget import Dock, DPGWidget
from src.rendering.widgets.minimap_widget import MinimapWidget

class TelemetryDashboard:
	def __init__(self, title: str = "PPO Telemetry Station"):
		self.title = title
		self.widgets: list[tuple[Dock, DPGWidget]] = []
		
		dpg.create_context()

	def register_widget(self, dock: Dock, widget: DPGWidget):
		"""Attaches any modular widget class to any directional dock."""
		self.widgets.append((dock, widget))
		return widget

	def setup(self):
		"""Initializes the DPG 4-way docking grid and builds all widgets."""
		# 1. Instantiate the 5 docking parent windows
		with dpg.window(tag="PrimaryWindow"):
			with dpg.group(horizontal=True):
				with dpg.child_window(tag=Dock.GAME.value, width=-350, border=False):
					pass
				with dpg.child_window(tag=Dock.TELEMETRY.value, width=340, border=True):
					pass

		# 2. Let each registered widget build its UI inside its target dock
		for dock, widget in self.widgets:
			widget.build(parent_tag=dock.value)

		# 3. Create full-screen/maximized viewport
		dpg.create_viewport(title=self.title)
		dpg.setup_dearpygui()

		dpg.set_primary_window("PrimaryWindow", True)
		dpg.show_viewport()

	def update(self, obs: np.ndarray, action: np.ndarray, info: dict, reward: float):
		"""Broadcasts step updates to all registered widgets and renders the frame."""
		for _, widget in self.widgets:
			widget.update(obs, action, info, reward)
		dpg.render_dearpygui_frame()

	def is_running(self) -> bool:
		return dpg.is_dearpygui_running()

	def close(self):
		# Safely shut down any widgets that hold file descriptors (e.g. video writers)
		for _, widget in self.widgets:
			if hasattr(widget, "close"):
				widget.close()
		dpg.destroy_context()

def get_dashboard(height: int, width: int) -> TelemetryDashboard:
	"""Returns the default dashboard for analysis."""
	dashboard = TelemetryDashboard(title="Mario Kart ML Evaluation")
	
	dashboard.register_widget(Dock.GAME, GameScreenWidget(frame_height=height, frame_width=width, scale=2))

	dashboard.register_widget(Dock.TELEMETRY, RecorderWidget(frame_height=height, frame_width=width))
	dashboard.register_widget(Dock.TELEMETRY, MinimapWidget(display_size=256))
	dashboard.register_widget(Dock.TELEMETRY, ControllerStateWidget())
	dashboard.register_widget(Dock.TELEMETRY, SpeedometerWidget(1000))
	dashboard.register_widget(Dock.TELEMETRY, ActionProbabilityWidget())
	dashboard.register_widget(Dock.TELEMETRY, CriticValueWidget())
	dashboard.register_widget(Dock.TELEMETRY, RewardPlotWidget())
	dashboard.register_widget(Dock.TELEMETRY, RamStateWidget())
	
	dashboard.setup()

	return dashboard
