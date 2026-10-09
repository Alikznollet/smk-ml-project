import json
from dataclasses import dataclass, asdict
from enum import Enum
from pathlib import Path
import importlib
import questionary
import inspect
import gymnasium as gym
import stable_retro

import wrappers.action_wrappers as actions
import wrappers.obs_wrappers as observations
import wrappers.reward_wrappers as rewards

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = (BASE_DIR.parent / "models").resolve()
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

@dataclass
class ExperimentConfig:
  wrappers: list[str]
  total_timesteps_trained: int = 0

  def get_wrappers(self) -> list[type]:
    inst_wrappers: list[type] = []
    for wrapper in self.wrappers:
      inst_wrappers.append(str_to_class(wrapper))
    return inst_wrappers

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
    print("\n--- Model Configuration ---")

    # Get all of the wrappers
    action = get_and_select_wrapper(actions, gym.ActionWrapper)
    obs = get_and_select_wrapper(observations, gym.ObservationWrapper)
    reward = get_and_select_wrapper(rewards, gym.RewardWrapper)

    # TODO: Based on Observation choice here alter models.

    return cls(
      [action, obs, reward],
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

