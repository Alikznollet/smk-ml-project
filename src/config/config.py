import json
import datetime
from dataclasses import dataclass, asdict, field
from pathlib import Path
import importlib
import questionary
import inspect
import gymnasium as gym
import stable_retro

import src.wrappers.action_wrappers as actions
import src.wrappers.obs_wrappers as observations
import src.wrappers.reward_wrappers as rewards

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = (BASE_DIR.parent / "models").resolve()
VIDEO_DIR = (BASE_DIR.parent / "videos").resolve()
MODELS_DIR.mkdir(parents=True, exist_ok=True) # Auto-create if it doesn't exist

def get_and_select_wrapper(wrappers_script, wrapper_type: type[gym.Wrapper]) -> str:
	"""Prompts the user and returns the exact string name of the chosen wrapper."""
	menu_choices = []
	
	for class_name, cls in inspect.getmembers(wrappers_script, inspect.isclass):
		if issubclass(cls, wrapper_type) and cls is not wrapper_type:
			label = cls.__doc__.strip() if cls.__doc__ else class_name
			menu_choices.append(questionary.Choice(title=label, value=f"{wrappers_script.__name__}.{class_name}"))

	return questionary.select(
		f"Select an {wrapper_type.__name__}:",
		choices=menu_choices
	).ask()

HYPERPARAM_PRESETS = {
	"Default (SB3)": {},
	"Stable pixels": dict(learning_rate=1e-4, n_steps=2048, batch_size=256,
						  n_epochs=4, target_kl=0.03, ent_coef=0.01),
	"Fast / noisy": dict(learning_rate=3e-4, n_steps=1024, batch_size=128,
						 n_epochs=10, ent_coef=0.0),
}

@dataclass
class ExperimentConfig:
	wrappers: list[str]
	total_timesteps_trained: int = 0
	hyperparams: dict = field(default_factory=dict)
	reward_history: list[dict] = field(default_factory=list)

	def get_wrappers(self) -> list[type]:
		inst_wrappers: list[type] = []
		for wrapper in self.wrappers:
			inst_wrappers.append(str_to_class(wrapper))
		return inst_wrappers

	def get_reward(self) -> type:
		return str_to_class(self.reward_history[-1]["reward"])

	def set_reward(self) -> None:
		reward = get_and_select_wrapper(rewards, gym.RewardWrapper)
		self.reward_history.append({
			"reward": reward,
			"steps": 0
		})

	def add_steps(self, steps: int) -> None:
		self.total_timesteps_trained += steps
		self.reward_history[-1]["steps"] += steps

	def get_environment(self, render_mode: str | None = None):
		"""
		Initializes the Super Mario Kart environment with the following specifications.

		- The render mode used.
		- An user defined Action Wrapper.
		"""
		data_dir = (BASE_DIR.parent / "data").resolve()
		stable_retro.data.Integrations.add_custom_path(str(data_dir))
		
		# We will add Observation and Action Wrappers here later!
		env = stable_retro.make(
			game="SuperMarioKart-Snes",
			inttype=stable_retro.data.Integrations.CUSTOM,
			render_mode=render_mode,
		)

		# Wrap the environment using specific action combinations.
		for wrapper in self.get_wrappers():
			env = wrapper(env)

		env = self.get_reward()(env)

		# If the render mode was provided and is rgb_array we will record.
		if render_mode == "rgb_array":
			env = gym.wrappers.RecordVideo(
				env,
				video_folder=f"{VIDEO_DIR}/{datetime.datetime.now().isoformat()}",
				name_prefix="eval",
				episode_trigger=lambda x: True
			)

		return env

	def save(self, filepath: Path | str) -> None:
		with open(filepath, "w") as f:
			json.dump(asdict(self), f, indent=4)

	@classmethod
	def load(cls, filepath: Path | str) -> "ExperimentConfig":
		with open(filepath, "r") as f:
			data = json.load(f)

		return cls(**data)

	@classmethod
	def build(cls) -> "ExperimentConfig":
		# Get all of the wrappers
		action = get_and_select_wrapper(actions, gym.ActionWrapper)
		obs = get_and_select_wrapper(observations, gym.ObservationWrapper)

		hyperparams = questionary.select("PPO hyperparameters:", choices=list(HYPERPARAM_PRESETS)).ask()

		# TODO: Based on Observation choice here alter models.

		return cls(
			[action, obs],
			hyperparams=HYPERPARAM_PRESETS[hyperparams]
		)

#
# String To Class conversion
#

def str_to_class(class_path: str) -> type:
	if not class_path or class_path == "Default":
		return None

	module_name, class_name = class_path.rsplit(".", 1)
	module = importlib.import_module(module_name)
	return getattr(module, class_name)

