import time
import gzip
from pathlib import Path
import questionary
import dearpygui.dearpygui as dpg
import stable_retro
import numpy as np

# Assuming you imported the DPG Dashboard and Widgets from the previous step
from src.rendering.dashboard import get_dashboard
import src.config.config as cfg
from src.wrappers.termination_wrappers import RaceTerminationWrapper

def get_dpg_action(num_players: int = 1):
	"""Replaces pygame.key.get_pressed() to build your action array using DPG."""
	action = np.zeros(12, dtype=np.int8)
	# Action map: [B, Y, Select, Start, Up, Down, Left, Right, A, X, L, R]
	
	# Example Keyboard Mapping (Adjust to your liking)
	if dpg.is_key_down(dpg.mvKey_Z):     action[0] = 1   # B (Gas)
	if dpg.is_key_down(dpg.mvKey_X):     action[1] = 1   # Y (Brake)
	if dpg.is_key_down(dpg.mvKey_Up):    action[4] = 1   # D-Pad Up
	if dpg.is_key_down(dpg.mvKey_Down):  action[5] = 1   # D-Pad Down
	if dpg.is_key_down(dpg.mvKey_Left):  action[6] = 1   # D-Pad Left
	if dpg.is_key_down(dpg.mvKey_Right): action[7] = 1   # D-Pad Right
	if dpg.is_key_down(dpg.mvKey_C):     action[11] = 1  # R (Hop)
	
	# If using 2 players, you would expand this array to size 24 and map more keys
	return action

def play_manual(num_players: int = 1):
	state = cfg.choose_single_state()
	data_dir = (cfg.BASE_DIR.parent / "data").resolve()
	stable_retro.data.Integrations.add_custom_path(str(data_dir))

	base_env = stable_retro.make(
		game="SuperMarioKart-Snes",
		inttype=stable_retro.data.Integrations.CUSTOM,
		state=state,
		render_mode="rgb_array",
		players=num_players,
	)
	env = RaceTerminationWrapper(
		base_env,
		finish_lap=5,
		max_bad_frames=1_000_000,
		max_frames=1_000_000,
	)

	obs, info = env.reset()
	h, w, _ = obs.shape

	# 1. Initialize DPG Dashboard
	dashboard = get_dashboard(h, w)

	# Target FPS constraints
	target_fps = 60
	frame_time = 1.0 / target_fps

	# 2. Main Game Loop
	while dashboard.is_running():
		start_time = time.perf_counter()

		# Build action array from DPG key states
		action = get_dpg_action(num_players)

		# 3. Handle Save State Event (Replaces pygame.KEYDOWN)
		if dpg.is_key_pressed(dpg.mvKey_S):
			state_data = env.unwrapped.em.get_state()

			# Note: questionary will momentarily freeze the DPG window until you answer in the terminal.
			# This is completely fine for a one-off save prompt!
			file_name = (questionary.text(
				"Enter a name for the new state (e.g. BowsersCastle1):"
			).ask()).strip()
			
			if not file_name.endswith(".state"):
				file_name += ".state"

			file_path: Path = cfg.BASE_DIR.parent / "data" / "SuperMarioKart-Snes" / file_name
			override = True
			
			if file_path.exists():
				override = questionary.select(
					"Do you want to override the existing state?",
					choices=[
						questionary.Choice(title="Yes", value=True),
						questionary.Choice(title="No", value=False),
					],
				).ask()

			if override:
				# Ensure directory exists just in case
				file_path.parent.mkdir(parents=True, exist_ok=True)
				with gzip.open(file_path, "wb") as f:
					f.write(state_data)
				print(f"\n[SUCCESS] Saved state to {file_path}!")

		# 4. Step the Environment
		obs, reward, terminated, truncated, info = env.step(action)
		if terminated or truncated:
			obs, info = env.reset()

		# 5. Push telemetry and render the UI (Replaces surfarray & blit)
		info = dict(info)
		info["ram"] = env.unwrapped.get_ram()
		dashboard.update(obs, action, info, reward=0)

		# 6. FPS Limiter (Replaces pygame.time.Clock.tick)
		elapsed = time.perf_counter() - start_time
		time_to_sleep = frame_time - elapsed
		if time_to_sleep > 0:
			time.sleep(time_to_sleep)

	# Cleanup
	dashboard.close()
	env.close()
