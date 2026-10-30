import json
from dataclasses import dataclass, asdict, field
from pathlib import Path
import importlib
import questionary
import inspect
import gymnasium as gym
import stable_retro
from rich.console import Console
from rich.table import Table
from functools import partial
import ast

import src.wrappers.action_wrappers as actions
import src.wrappers.obs_wrappers as observations
import src.wrappers.reward_wrappers as rewards
from src.wrappers.frameskip import SkipFrame

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = (BASE_DIR.parent / "models").resolve()
VIDEO_DIR = (BASE_DIR.parent / "videos").resolve()
LOGS_DIR = (BASE_DIR.parent / "tensorboard-logs").resolve()
MODELS_DIR.mkdir(parents=True, exist_ok=True)

def get_wrapper_params(wrapper_cls: type[gym.Wrapper]) -> dict:
    """Returns a dict of {param_name: default_value} for a wrapper class."""
    if hasattr(wrapper_cls, "PARAMS") and isinstance(wrapper_cls.PARAMS, dict):
        return dict(wrapper_cls.PARAMS)

    params = {}
    sig = inspect.signature(wrapper_cls.__init__)
    for name, param in sig.parameters.items():
        if name in ("self", "env", "waypoints"):
            continue
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if param.default is not inspect.Parameter.empty:
            params[name] = param.default

    return params


def parse_cli_value(raw: str, default_val):
    """Safely converts a CLI string into the right Python type (handles None, tuples, ints, floats, strings)."""
    raw = raw.strip()
    if raw == "" or raw == str(default_val):
        return default_val
    if raw.lower() == "none":
        return None

    # For tuples, lists, dicts, or when the default is None, try literal_eval first (e.g. "(84, 84)" -> (84, 84))
    if isinstance(default_val, (tuple, list, dict)) or default_val is None:
        try:
            val = ast.literal_eval(raw)
            return tuple(val) if isinstance(default_val, tuple) and isinstance(val, list) else val
        except (ValueError, SyntaxError):
            return raw

    target_type = type(default_val)
    return target_type(raw)


_NONE_SENTINEL = "__NONE__"


def prompt_wrapper_kwargs(wrapper_cls: type[gym.Wrapper]) -> dict:
    """Interactive CLI prompt: uses dropdown choices if defined in wrapper_cls.CHOICES, else safe text/confirm."""
    defaults = get_wrapper_params(wrapper_cls)
    if not defaults:
        return {}

    param_choices = getattr(wrapper_cls, "CHOICES", {})

    print(f"\n--- Configure {wrapper_cls.__name__} ---")
    custom_kwargs = {}

    for name, default_val in defaults.items():
        if name in param_choices:
            options = param_choices[name]
            # questionary.Choice falls back to returning `title` if `value is None`,
            # so we swap None with _NONE_SENTINEL and restore it after .ask()
            if isinstance(options, dict):
                q_choices = [
                    questionary.Choice(title=k, value=_NONE_SENTINEL if v is None else v)
                    for k, v in options.items()
                ]
            else:
                q_choices = [
                    questionary.Choice(title=str(v), value=_NONE_SENTINEL if v is None else v)
                    for v in options
                ]

            target_default = _NONE_SENTINEL if default_val is None else default_val
            default_choice = next((c for c in q_choices if c.value == target_default), None)

            ans = questionary.select(
                f"  {name}:",
                choices=q_choices,
                default=default_choice,
            ).ask()

            custom_kwargs[name] = None if ans == _NONE_SENTINEL else ans

        elif isinstance(default_val, bool):
            custom_kwargs[name] = questionary.confirm(
                f"  {name}:", default=default_val
            ).ask()

        else:
            raw = questionary.text(
                f"  {name}:", default=str(default_val)
            ).ask()
            custom_kwargs[name] = parse_cli_value(raw, default_val) if raw is not None else default_val

    return custom_kwargs

def get_and_select_wrapper(wrappers_script, wrapper_type: type[gym.Wrapper]) -> dict:
    """Prompts the user for a wrapper and its parameters, returning a JSON-serializable dict."""
    menu_choices = []

    for class_name, cls in inspect.getmembers(wrappers_script, inspect.isclass):
        if issubclass(cls, wrapper_type) and cls is not wrapper_type:
            label = cls.__doc__.strip().splitlines()[0] if cls.__doc__ else class_name
            menu_choices.append(
                questionary.Choice(title=label, value=f"{wrappers_script.__name__}.{class_name}")
            )

    wrapper_path = questionary.select(
        f"Select an {wrapper_type.__name__}:",
        choices=menu_choices,
    ).ask()

    # Convert string path to actual class so we can inspect its __init__ parameters
    wrapper_cls = str_to_class(wrapper_path)
    kwargs = prompt_wrapper_kwargs(wrapper_cls)

    # Return a JSON-friendly dictionary that stores both the class path and custom kwargs
    return {
        "name": wrapper_path,
        "kwargs": kwargs,
    }


def choose_state():
    data_dir = (BASE_DIR.parent / "data").resolve()
    stable_retro.data.Integrations.add_custom_path(str(data_dir))
    states = stable_retro.data.list_states(
        "SuperMarioKart-Snes",
        inttype=stable_retro.data.Integrations.CUSTOM,
    )

    chosen_state = questionary.select(
        "Choose a starting state.",
        choices=states,
    ).ask()
    return chosen_state


HYPERPARAM_PRESETS = {
    "Default (SB3)": {},
    "Stable pixels": dict(
        learning_rate=1e-4, n_steps=2048, batch_size=256,
        n_epochs=4, target_kl=0.03, ent_coef=0.01
    ),
    "Fast / noisy": dict(
        learning_rate=3e-4, n_steps=1024, batch_size=128,
        n_epochs=10, ent_coef=0.0
    ),
    "RAM Optimized": dict(
        learning_rate=3e-4, n_steps=2048, batch_size=64,
        n_epochs=10, ent_coef=0.05, target_kl=0.05
    ),
}


@dataclass
class ExperimentConfig:
    # Each entry can be {"name": "module.Class", "kwargs": {...}} or a legacy "module.Class" string
    wrappers: list[dict | str]
    total_timesteps_trained: int = 0
    n_framestack: int = 1
    n_frameskip: int = 1
    hyperparams: dict = field(default_factory=dict)

    # History of states, rewards and the amount of steps spent on them.
    history: list[dict] = field(default_factory=list)

    def get_wrappers(self) -> list[partial]:
        return [spec_to_callable(w) for w in self.wrappers]

    def get_reward(self) -> partial:
        return spec_to_callable(self.history[-1]["reward"])

    def get_state(self):
        return self.history[-1]["state"]

    def set_reward_and_state(self) -> None:
        if len(self.history) > 0:
            print()
            console = Console()
            table = Table(title="Training Reward History", show_header=True, header_style="bold magenta")

            table.add_column("Reward Wrapper", style="cyan")
            table.add_column("Parameters", style="yellow")
            table.add_column("State", style="blue")
            table.add_column("Steps Trained", justify="right", style="green")

            for entry in self.history:
                reward_spec = entry["reward"]
                if isinstance(reward_spec, dict):
                    wrapper_name = reward_spec["name"].split(".")[-1]
                    params_str = ", ".join(f"{k}={v}" for k, v in reward_spec.get("kwargs", {}).items()) or "defaults"
                else:
                    wrapper_name = reward_spec.split(".")[-1]
                    params_str = "defaults"

                table.add_row(wrapper_name, params_str, entry.get("state", "-"), f"{entry['steps']:,}")

            console.print(table)
            print()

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
            "steps": 0,
        })

    def add_steps(self, steps: int) -> None:
        """Steps here is supposed to be the currently performed steps in that training session."""
        self.total_timesteps_trained += steps
        self.history[-1]["steps"] += steps

    def get_environment(self, render_mode: str | None = None, custom_state = None):
        """Initializes the Super Mario Kart environment with configured wrappers and parameters."""
        data_dir = (BASE_DIR.parent / "data").resolve()
        stable_retro.data.Integrations.add_custom_path(str(data_dir))

        env = stable_retro.make(
            game="SuperMarioKart-Snes",
            inttype=stable_retro.data.Integrations.CUSTOM,
            state=self.get_state() if not custom_state else custom_state,
            render_mode=render_mode,
        )

        for wrapper in self.get_wrappers():
            env = wrapper(env)

        env = self.get_reward()(env)

        # Apply frameskip
        if self.n_frameskip > 1:
            env = SkipFrame(env, skip=self.n_frameskip)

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
        action = get_and_select_wrapper(actions, gym.ActionWrapper)
        obs = get_and_select_wrapper(observations, gym.ObservationWrapper)

        hyperparams = questionary.select(
            "PPO hyperparameters:", choices=list(HYPERPARAM_PRESETS)
        ).ask()

        n_frameskip = int(
            questionary.text(
                "How many frames to skip?",
                default=str(4),
                validate=lambda text: text.isdigit() and int(text) >= 1,
            ).ask()
        )

        n_framestack = int(
            questionary.text(
                "How many frames to stack?",
                default=str(4),
                validate=lambda text: text.isdigit() and int(text) >= 1,
            ).ask()
        )

        return cls(
            [action, obs],
            hyperparams=HYPERPARAM_PRESETS[hyperparams],
            n_framestack=n_framestack,
            n_frameskip=n_frameskip
        )


#
# String / Spec To Class conversion
#

def str_to_class(class_path: str) -> type:
    if not class_path or class_path == "Default":
        return None

    module_name, class_name = class_path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def spec_to_callable(spec: dict | str) -> partial | type:
    """Converts either a {'name': ..., 'kwargs': ...} dict or a legacy class path string into a callable."""
    if isinstance(spec, dict):
        cls = str_to_class(spec["name"])
        kwargs = spec.get("kwargs", {})
        return partial(cls, **kwargs)
    return str_to_class(spec)
