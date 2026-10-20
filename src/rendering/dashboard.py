import dearpygui.dearpygui as dpg
import numpy as np
from src.rendering.widgets import Dock, DPGWidget, GameScreenWidget, SpeedometerWidget

class TelemetryDashboard:
	def __init__(self, title: str = "PPO Telemetry Station", ini_file: str = "layout.ini"):
		self.title = title
		self.ini_file = ini_file
		self.widgets: list[tuple[Dock, DPGWidget]] = []
		
		dpg.create_context()
		dpg.configure_app(docking=True, docking_space=True, init_file=self.ini_file, load_init_file=True)

	def register_widget(self, dock: Dock, widget: DPGWidget):
		"""Attaches any modular widget class to any directional dock."""
		self.widgets.append((dock, widget))
		return widget

	def setup(self):
		"""Initializes the DPG 4-way docking grid and builds all widgets."""
		# 1. Instantiate the 5 docking parent windows
		with dpg.window(label="Emulator Feed", tag=Dock.CENTER.value, width=540, height=480):
			pass
		with dpg.window(label="Top", tag=Dock.TOP.value, width=800, height=90):
			pass
		with dpg.window(label="Bottom", tag=Dock.BOTTOM.value, width=800, height=200):
			pass
		with dpg.window(label="Left", tag=Dock.LEFT.value, width=220, height=400):
			pass
		with dpg.window(label="Right", tag=Dock.RIGHT.value, width=220, height=400):
			pass

		# 2. Let each registered widget build its UI inside its target dock
		for dock, widget in self.widgets:
			widget.build(parent_tag=dock.value)

		# 3. Create full-screen/maximized viewport
		dpg.create_viewport(title=self.title)
		dpg.setup_dearpygui()
		dpg.show_viewport()
		dpg.maximize_viewport()

	def update(self, obs: np.ndarray, action: np.ndarray, info: dict, reward: float):
		"""Broadcasts step updates to all registered widgets and renders the frame."""
		for _, widget in self.widgets:
			widget.update(obs, action, info, reward)
		dpg.render_dearpygui_frame()

	def is_running(self) -> bool:
		return dpg.is_dearpygui_running()

	def close(self):
		dpg.save_init_file(self.ini_file)
		# Safely shut down any widgets that hold file descriptors (e.g. video writers)
		for _, widget in self.widgets:
			if hasattr(widget, "close"):
				widget.close()
		dpg.destroy_context()

def get_dashboard(height: int, width: int) -> TelemetryDashboard:
	"""Returns the default dashboard for analysis."""
	dashboard = TelemetryDashboard(title="Mario Kart ML Evaluation")
	
	dashboard.register_widget(Dock.CENTER, GameScreenWidget(frame_height=height, frame_width=width, scale=2))
	dashboard.register_widget(Dock.BOTTOM, SpeedometerWidget(expected_max_speed=1000))
	
	dashboard.setup()

	return dashboard
