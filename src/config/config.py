import json
import datetime
from dataclasses import dataclass, asdict, field
from pathlib import Path
import importlib
import questionary
import inspect
import gymnasium as gym
import stable_retro
from rich.console import Console
from rich.table import Table

import src.wrappers.action_wrappers as actions
import src.wrappers.obs_wrappers as observations
import src.wrappers.reward_wrappers as rewards

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = (BASE_DIR.parent / "models").resolve()
VIDEO_DIR = (BASE_DIR.parent / "videos").resolve()
LOGS_DIR = (BASE_DIR.parent / "tensorboard-logs").resolve()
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

def choose_state() :
		data_dir = (BASE_DIR.parent / "data").resolve()
		stable_retro.data.Integrations.add_custom_path(str(data_dir))
		states = stable_retro.data.list_states(
			"SuperMarioKart-Snes",
			inttype=stable_retro.data.Integrations.CUSTOM,
		)

		chosen_state = questionary.select(
				"Choose a starting state.",
				choices=states
		).ask()
		return chosen_state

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
	n_framestack: int = 1
	hyperparams: dict = field(default_factory=dict)

	# History of states, rewards and the amount of steps spent on them.
	history: list[dict] = field(default_factory=list)

	def get_wrappers(self) -> list[type]:
		inst_wrappers: list[type] = []
		for wrapper in self.wrappers:
			inst_wrappers.append(str_to_class(wrapper))
		return inst_wrappers

	def get_reward(self) -> type:
		return str_to_class(self.history[-1]["reward"])

	def get_state(self):
		return self.history[-1]["state"]

	def set_reward_and_state(self) -> None:
		# Prints the previous rewards.
		if len(self.history) > 0:
			print() # Some breathing room.
			console = Console()
			table = Table(title="Training Reward History", show_header=True, header_style="bold magenta")

			table.add_column("Reward Wrapper", style="cyan")
			table.add_column("Steps Trained", justify="right", style="green")
			table.add_column("State", style="yellow")
			table.add_column("Steps Trained", justify="right", style="green")

			for history in self.history:
				wrapper_name = history["reward"].split('.')[-1]
				table.add_row(wrapper_name, f"{history['steps']:,}")

			console.print(table)
			print() # Adds some breathng room.

			# Ask the user if they want to keep going, or start a new phase
			choice = questionary.select(
				"How would you like to proceed?",
				choices=[
					"Continue current phase (Keep existing state & reward)",
					"Start new curriculum phase (Change state/reward)"
				]
			).ask()

			# If they just want to resume, exit the function early!
			if "Continue" in choice:
				return

		reward = get_and_select_wrapper(rewards, gym.RewardWrapper)
		state = choose_state()
		self.history.append({
			"reward": reward,
			"state": state,
			"steps": 0
		})

	def add_steps(self, steps: int) -> None:
		"""
		Steps here is supposed to be the currently performed steps in that training session.
		"""
		self.total_timesteps_trained += steps
		self.history[-1]["steps"] += steps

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
			state=self.get_state(),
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

		n_framestack = int(questionary.text(
			f"How frames to stack?",
			default=str(4),
			validate=lambda text: text.isdigit() and int(text) >= 1
		).ask())

		# TODO: Based on Observation choice here alter models.

		return cls(
			[action, obs],
			hyperparams=HYPERPARAM_PRESETS[hyperparams],
			n_framestack=n_framestack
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

