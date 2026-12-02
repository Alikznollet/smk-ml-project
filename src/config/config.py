import json
import sys
import math
import ast
import copy
import inspect
import importlib
import importlib.util
import hashlib
from dataclasses import dataclass, asdict, field
from pathlib import Path
from functools import partial
from datetime import datetime

import questionary
import gymnasium as gym
import stable_retro
from rich.console import Console
from rich.table import Table

import src.wrappers.action_wrappers as actions
import src.wrappers.obs_wrappers as observations
import src.wrappers.reward_wrappers as rewards
from src.wrappers.frameskip import SkipFrame
from src.wrappers.state_wrappers import RandomStateWrapper
from src.wrappers.termination_wrappers import RaceTerminationWrapper, IgnoreStuckTruncationWrapper
from src.wrappers.augment_wrappers import RandomMirrorWrapper

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = (BASE_DIR.parent / "models").resolve()
VIDEO_DIR = (BASE_DIR.parent / "videos").resolve()
LOGS_DIR = (BASE_DIR.parent / "tensorboard-logs").resolve()
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Layout inside a model directory:
#   <model_name>/config.json                    <- training settings only (frameskip, framestack, hyperparams, total steps)
#   <model_name>/notes.md                       <- one commit-style line per note
#   <model_name>/wrappers/manifest.json         <- wrapper specs, track history, and data hashes
#   <model_name>/wrappers/observation.py        <- snapshot of the observation wrapper's module
#   <model_name>/wrappers/action.py             <- snapshot of the action wrapper's module
#   <model_name>/wrappers/termination.py        <- snapshot of the episode-boundary wrapper's module
#   <model_name>/wrappers/rewards/reward_0.py   <- one snapshot per reward in the history
#   <model_name>/wrappers/rewards/reward_1.py
WRAPPERS_SUBDIR = "wrappers"
REWARDS_SUBDIR = "rewards"
MANIFEST_NAME = "manifest.json"

# Dataclass fields that live in the manifest instead of config.json
MANIFEST_FIELDS = ("observation_wrapper", "action_wrapper", "termination_wrapper", "history")
DEFAULT_TERMINATION_WRAPPER = ("src.wrappers.termination_wrappers.RaceTerminationWrapper", {})
GAME_NAME = "SuperMarioKart-Snes"
GAME_DATA_DIR = (BASE_DIR.parent / "data" / GAME_NAME).resolve()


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


def get_and_select_wrapper(wrappers_script, wrapper_type: type[gym.Wrapper]) -> tuple[str, dict]:
    """Prompts the user for a wrapper and its parameters, returning a JSON-serializable tuple."""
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

    # Return a JSON-friendly pair that stores both the class path and custom kwargs
    return wrapper_path, kwargs


def list_states(include_bank: bool = False) -> list[str]:
    """Return the custom Super Mario Kart track states available in data/."""
    data_dir = (BASE_DIR.parent / "data").resolve()
    stable_retro.data.Integrations.add_custom_path(str(data_dir))
    states = sorted(str(state) for state in stable_retro.data.list_states(
        GAME_NAME,
        inttype=stable_retro.data.Integrations.CUSTOM,
    ))
    if not include_bank:
        states = [s for s in states if "@cp" not in s]
    return states


def list_bank_states(base_states: list[str]) -> list[str]:
    """Return base states plus any harvested <Track>@cp<N> bank states for them."""
    all_states = list_states(include_bank=True)
    result = list(base_states)
    for base in base_states:
        prefix = f"{base}@cp"
        result.extend(s for s in all_states if s.startswith(prefix))
    return list(dict.fromkeys(result))


def choose_states(
    exclude: list[str] | None = None,
    allow_empty: bool = False,
    prompt: str | None = None,
) -> list[str]:
    """Interactively select one or more tracks."""
    excluded = set(exclude or [])
    states = [s for s in list_states() if s not in excluded]
    if not states:
        if allow_empty:
            return []
        raise RuntimeError(f"No {GAME_NAME} states were found in {(BASE_DIR.parent / 'data')}")

    message = prompt or "Choose one or more tracks for training (Space to toggle, Enter to confirm)."
    selected = questionary.checkbox(message, choices=states).ask()
    if selected is None:
        raise KeyboardInterrupt
    selected = list(dict.fromkeys(selected))
    if not selected and not allow_empty:
        raise ValueError("Select at least one track before training.")
    return selected


def choose_single_state() -> str:
    """Select one track for manual evaluation/playback."""
    states = list_states()
    if not states:
        raise RuntimeError(f"No {GAME_NAME} states were found in {(BASE_DIR.parent / 'data')}")
    selected = questionary.select("Choose a starting state.", choices=states).ask()
    if selected is None:
        raise KeyboardInterrupt
    return str(selected)


def normalize_states(value) -> list[str]:
    """Normalize both the new list form and legacy single-state manifest values."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    return list(dict.fromkeys(str(state) for state in value if state))


def _state_file_path(state: str) -> Path:
    filename = state if state.endswith(".state") else f"{state}.state"
    return GAME_DATA_DIR / filename


def hash_state_files(states: list[str]) -> dict[str, str | None]:
    """Hash each selected savestate at the start of a training-history entry."""
    hashes: dict[str, str | None] = {}
    for state in states:
        path = _state_file_path(state)
        if not path.is_file():
            hashes[state] = None
            continue
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        hashes[state] = digest.hexdigest()
    return hashes


def hash_data_directory() -> str | None:
    """Hash the complete game integration directory for model provenance."""
    if not GAME_DATA_DIR.is_dir():
        return None
    digest = hashlib.sha256()
    for path in sorted(item for item in GAME_DATA_DIR.rglob("*") if item.is_file()):
        digest.update(path.relative_to(GAME_DATA_DIR).as_posix().encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()

def _linear_schedule(start: float, end: float):
    def schedule(progress_remaining: float) -> float:
        return end + (start - end) * progress_remaining
    return schedule

HYPERPARAM_PRESETS = {
    "Default (SB3)": {},
    "Stable pixels": dict(
        learning_rate=1e-4, target_rollout=8192, batch_size=256,
        n_epochs=4, target_kl=0.03, ent_coef=0.01,
    ),
    "Fast / noisy": dict(
        learning_rate=3e-4, target_rollout=4096, batch_size=128,
        n_epochs=10, ent_coef=0.0,
    ),
    "RAM Optimized": dict(
        learning_rate=3e-4, learning_rate_end=5e-5, target_rollout=4096, batch_size=256,
        n_epochs=6, ent_coef=0.01, target_kl=0.05, gamma=0.99,
        policy_kwargs=dict(net_arch=[256, 256]),
    ),
    "RAM IL Expand": dict(
        learning_rate=2e-4, target_rollout=4096, batch_size=256,
        n_epochs=4, ent_coef=0.01, target_kl=0.04, gamma=0.99,
        policy_kwargs=dict(net_arch=[256, 256]),
    ),
    "RAM Fine-Tune": dict(
        learning_rate=1e-4, target_rollout=8192, batch_size=256,
        n_epochs=4, ent_coef=0.005, target_kl=0.02, gamma=0.99,
        policy_kwargs=dict(net_arch=[256, 256]),
    ),
    "RAM Large": dict(
        learning_rate=3e-4, learning_rate_end=5e-5, target_rollout=4096, batch_size=256,
        n_epochs=6, ent_coef=0.01, target_kl=0.05, gamma=0.99,
        policy_kwargs=dict(net_arch=[512, 256]),
    ),
    "RAM + Minimap": dict(
        learning_rate=3e-4, learning_rate_end=5e-5, target_rollout=4096, batch_size=256,
        n_epochs=6, ent_coef=0.015, target_kl=0.04, gamma=0.99,
        policy_kwargs=dict(
            features_extractor_class="src.utils.extractors.MinimapCombinedExtractor",
            features_extractor_kwargs=dict(cnn_out_dim=32, dropout=0.15, map_noise_p=0.03),
            net_arch=[256, 256],
        ),
    ),
    "RAM + BEV": dict(
        learning_rate=3e-4, learning_rate_end=5e-5, target_rollout=4096, batch_size=256,
        n_epochs=6, ent_coef=0.015, target_kl=0.04, gamma=0.99,
        policy_kwargs=dict(
            features_extractor_class="src.utils.extractors.BEVCombinedExtractor",
            features_extractor_kwargs=dict(cnn_out_dim=48, dropout=0.15, map_noise_p=0.02, cutout_p=0.25),
            net_arch=[256, 256],
        ),
    ),
    "RAM + BEV (Hi-Res)": dict(
        learning_rate=3e-4, learning_rate_end=5e-5, target_rollout=4096, batch_size=256,
        n_epochs=6, ent_coef=0.015, target_kl=0.04, gamma=0.99,
        policy_kwargs=dict(
            features_extractor_class="src.utils.extractors.BEVCombinedExtractor",
            features_extractor_kwargs=dict(
                cnn_out_dim=48, dropout=0.15, map_noise_p=0.02, cutout_p=0.25, first_stride=1
            ),
            net_arch=[256, 256],
        ),
    ),
    "RAM + Dual-Scale BEV (Ultimate)": dict(
        learning_rate=3e-4, learning_rate_end=5e-5, target_rollout=4096, batch_size=256,
        n_epochs=6, ent_coef=0.015, target_kl=0.04, gamma=0.99,
        policy_kwargs=dict(
            features_extractor_class="src.utils.extractors.DualScaleBEVExtractor",
            features_extractor_kwargs=dict(
                near_out_dim=48, far_out_dim=32, dropout=0.15,
                map_noise_p=0.015, cutout_p=0.20, use_coord_conv=True,
            ),
            net_arch=[256, 256],
        ),
    ),
}


_INT_HP_KEYS = {"target_rollout", "batch_size", "n_epochs"}
_FLOAT_HP_KEYS = {"learning_rate", "learning_rate_end", "ent_coef", "target_kl", "gamma", "clip_range", "gae_lambda"}
_EDITABLE_HP_KEYS = (
    "learning_rate",
    "learning_rate_end",
    "ent_coef",
    "target_kl",
    "target_rollout",
    "batch_size",
    "n_epochs",
    "gamma",
)


def prompt_hyperparams(current_hp: dict | None = None, allow_arch_change: bool = True) -> dict:
    """Pick a preset and/or tweak individual PPO hyperparameters interactively."""
    hp = copy.deepcopy(current_hp or {})

    if current_hp is not None:
        action = questionary.select(
            "How would you like to configure PPO hyperparameters?",
            choices=[
                questionary.Choice("Tweak individual values", value="tweak"),
                questionary.Choice("Switch to a preset", value="preset"),
                questionary.Choice("Keep current", value="keep"),
            ],
        ).ask()
        if action is None:
            raise KeyboardInterrupt
        if action == "keep":
            return hp
    else:
        action = "preset"

    if action == "preset":
        preset_name = questionary.select(
            "PPO hyperparameters:", choices=list(HYPERPARAM_PRESETS)
        ).ask()
        if preset_name is None:
            raise KeyboardInterrupt
        new_hp = copy.deepcopy(HYPERPARAM_PRESETS[preset_name])
        if not allow_arch_change and "policy_kwargs" in hp:
            # Lock net_arch when continuing an existing model so PPO.load stays valid.
            new_hp["policy_kwargs"] = copy.deepcopy(hp["policy_kwargs"])
        hp = new_hp
        if not questionary.confirm("Also tweak any individual values?", default=False).ask():
            return hp

    selected = questionary.checkbox(
        "Select hyperparameters to change (Space to toggle, Enter to confirm):",
        choices=[
            questionary.Choice(f"{k} (current: {hp.get(k)})", value=k)
            for k in _EDITABLE_HP_KEYS
        ],
    ).ask()
    if selected is None:
        raise KeyboardInterrupt

    for key in selected:
        cur = hp.get(key)
        default_str = "" if cur is None else str(cur)
        prompt_msg = (
            f"  {key} (leave blank to unset):"
            if key == "learning_rate_end"
            else f"  {key}:"
        )
        raw = questionary.text(prompt_msg, default=default_str).ask()
        if raw is None:
            raise KeyboardInterrupt
        raw = raw.strip()
        if raw == "":
            if key == "learning_rate_end":
                hp.pop(key, None)
            continue
        try:
            if key in _INT_HP_KEYS:
                hp[key] = int(raw)
            elif key in _FLOAT_HP_KEYS:
                hp[key] = float(raw)
            else:
                hp[key] = parse_cli_value(raw, cur)
        except ValueError:
            print(f"[WARNING] Invalid value '{raw}' for {key}; keeping {cur}.")

    return hp


def resolve_hyperparams(hyperparams: dict, num_envs: int, min_n_steps: int = 128) -> dict:
    """Convert target_rollout into a per-env n_steps that divides evenly by batch_size."""
    hp = dict(hyperparams)
    if isinstance(hp.get("policy_kwargs"), dict):
        pk = dict(hp["policy_kwargs"])
        if isinstance(pk.get("features_extractor_class"), str):
            pk["features_extractor_class"] = str_to_class(pk["features_extractor_class"])
        hp["policy_kwargs"] = pk

    lr_end = hp.pop("learning_rate_end", None)
    if lr_end is not None and isinstance(hp.get("learning_rate"), (int, float)):
        hp["learning_rate"] = _linear_schedule(float(hp["learning_rate"]), float(lr_end))

    target_rollout = hp.pop("target_rollout", None)
    if target_rollout is None:
        return hp

    num_envs = max(int(num_envs), 1)
    batch_size = int(hp.get("batch_size", 64))

    # Any multiple of step_unit guarantees (n_steps * num_envs) % batch_size == 0.
    step_unit = batch_size // math.gcd(batch_size, num_envs)
    min_k = max(1, math.ceil(min_n_steps / step_unit))
    target_k = max(1, round(target_rollout / (num_envs * step_unit)))

    hp["n_steps"] = max(min_k, target_k) * step_unit
    return hp


#
# Spec helpers
#
# A "spec" is always a (class_path, kwargs) pair. JSON turns tuples into lists,
# so everything coming from disk is normalised back through normalize_spec().
#

def normalize_spec(spec) -> tuple[str, dict]:
    """Accepts (path, kwargs), [path, kwargs], {'name':..., 'kwargs':...} or a legacy path string."""
    if isinstance(spec, str):
        return spec, {}
    if isinstance(spec, dict):
        return spec["name"], dict(spec.get("kwargs", {}))
    return spec[0], dict(spec[1])


def restore_kwargs(cls: type, kwargs: dict) -> dict:
    """JSON turns tuples into lists; use the class defaults to turn them back where needed."""
    defaults = get_wrapper_params(cls)
    restored = {}
    for k, v in kwargs.items():
        if isinstance(v, list) and isinstance(defaults.get(k), tuple):
            v = tuple(v)
        restored[k] = v
    return restored


def load_class_from_file(file_path: Path | str, class_name: str) -> type:
    """Imports a backed-up wrapper module from disk and returns the requested class from it."""
    file_path = Path(file_path).resolve()
    module_name = f"_wrapper_snapshot_{abs(hash(str(file_path)))}"

    if module_name in sys.modules:
        return getattr(sys.modules[module_name], class_name)

    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module  # needed so dataclasses / inspect inside the module work
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return getattr(module, class_name)


def wrapper_relpath(role: str, index: int | None = None) -> Path:
    """Where (relative to <model>/wrappers) the snapshot for a given wrapper lives."""
    if role == "reward":
        return Path(REWARDS_SUBDIR) / f"reward_{index}.py"
    return Path(f"{role}.py")  # observation.py, action.py, termination.py


@dataclass
class ExperimentConfig:
    observation_wrapper: tuple[str, dict]
    action_wrapper: tuple[str, dict]
    termination_wrapper: tuple[str, dict] = field(
        default_factory=lambda: (DEFAULT_TERMINATION_WRAPPER[0], dict(DEFAULT_TERMINATION_WRAPPER[1]))
    )
    n_framestack: int = 1
    n_frameskip: int = 1

    total_timesteps_trained: int = 0
    hyperparams: dict = field(default_factory=dict)

    # Per-run training log persisted in config.json (one entry per NEW/CLONE/CONTINUE/IL leg).
    runs: list[dict] = field(default_factory=list)

    # History of selected track sets, rewards, provenance hashes, and training steps.
    # Each entry: {"reward": (class_path, kwargs), "states": [str], "state_hashes": {}, "steps": int}
    history: list[dict] = field(default_factory=list)

    def __post_init__(self):
        # Not a dataclass field, so it never gets written out.
        # When set (by load()), wrappers are rebuilt from the backed-up code instead of live src/.
        self._snapshot_dir: Path | None = None

        self.observation_wrapper = normalize_spec(self.observation_wrapper)
        self.action_wrapper = normalize_spec(self.action_wrapper)
        self.termination_wrapper = normalize_spec(self.termination_wrapper)
        for entry in self.history:
            entry["reward"] = normalize_spec(entry["reward"])
            # Backward compatibility for pre-track-randomization history entries.
            if "states" not in entry:
                entry["states"] = normalize_states(entry.get("state"))
            else:
                entry["states"] = normalize_states(entry["states"])
            entry["eval_states"] = normalize_states(entry.get("eval_states"))
            entry.pop("state", None)
            entry.setdefault("state_hashes", {})
            entry.setdefault("data_sha256", None)

    #
    # Backups
    #

    def _save_wrapper_code(self, model_dir: Path | str) -> None:
        """
        Snapshots every wrapper used by this experiment under <model_dir>/wrappers and
        (re)writes manifest.json, which is the only place their class paths and kwargs are stored.

        Snapshot files are write-once: if a file already exists it is the code the model
        was actually trained with, so it is never overwritten by later (edited) src code.
        The manifest is rewritten on every save (steps trained change, rewards get appended).
        """
        wrappers_dir = Path(model_dir) / WRAPPERS_SUBDIR
        (wrappers_dir / REWARDS_SUBDIR).mkdir(parents=True, exist_ok=True)

        manifest = {
            "observation": self._save_single_wrapper(self.observation_wrapper, wrappers_dir, "observation"),
            "action": self._save_single_wrapper(self.action_wrapper, wrappers_dir, "action"),
            "termination": self._save_single_wrapper(self.termination_wrapper, wrappers_dir, "termination"),
            "data_sha256": hash_data_directory(),
            "rewards": [],
        }

        for i, entry in enumerate(self.history):
            info = self._save_single_wrapper(entry["reward"], wrappers_dir, "reward", index=i)
            info["states"] = normalize_states(entry.get("states"))
            info["eval_states"] = normalize_states(entry.get("eval_states"))
            info["state_hashes"] = dict(entry.get("state_hashes", {}))
            info["data_sha256"] = entry.get("data_sha256")
            info["steps"] = entry.get("steps", 0)
            manifest["rewards"].append(info)

        with open(wrappers_dir / MANIFEST_NAME, "w") as f:
            json.dump(manifest, f, indent=4, default=str)

    def _save_single_wrapper(
        self, spec: tuple[str, dict], wrappers_dir: Path, role: str, index: int | None = None
    ) -> dict:
        """Writes the wrapper's whole module to disk (once) and returns its manifest entry."""
        class_path, kwargs = normalize_spec(spec)
        class_name = class_path.rsplit(".", 1)[1]
        rel = wrapper_relpath(role, index)
        dest = wrappers_dir / rel

        if not dest.exists():
            try:
                wrapper_cls = str_to_class(class_path)
                module = sys.modules[wrapper_cls.__module__]
                # Whole module, not just the class: keeps its imports and helper functions,
                # so the backup can be imported on its own later.
                source = inspect.getsource(module)
                with open(dest, "w") as f:
                    f.write(f"# Auto-backed up from {wrapper_cls.__module__} (class {class_name})\n\n")
                    f.write(source)
            except Exception as e:
                print(f"[Warning] Could not backup source for {class_path}: {e}")

        return {
            "file": rel.as_posix(),
            "class_path": class_path,
            "kwargs": kwargs,
        }

    def _snapshot_file(self, role: str, index: int | None = None) -> Path | None:
        if self._snapshot_dir is None:
            return None
        path = self._snapshot_dir / WRAPPERS_SUBDIR / wrapper_relpath(role, index)
        return path if path.exists() else None

    def _resolve(self, spec: tuple[str, dict], role: str, index: int | None = None) -> partial:
        """Builds partial(cls, **kwargs), preferring the backed-up code when available."""
        class_path, kwargs = normalize_spec(spec)
        snapshot = self._snapshot_file(role, index)

        if snapshot is not None:
            cls = load_class_from_file(snapshot, class_path.rsplit(".", 1)[1])
        else:
            cls = str_to_class(class_path)

        return partial(cls, **restore_kwargs(cls, kwargs))

    @staticmethod
    def load_manifest(model_dir: Path | str) -> dict:
        """Read and migrate wrapper manifest fields from older project versions."""
        with open(Path(model_dir) / WRAPPERS_SUBDIR / MANIFEST_NAME) as f:
            manifest = json.load(f)

        # Models created before Python-side episode boundaries have no termination
        # entry.  They now receive the current fixed wrapper and will snapshot it
        # on their next save.
        manifest.setdefault("termination", None)
        for reward_entry in manifest.get("rewards", []):
            if "states" not in reward_entry:
                reward_entry["states"] = normalize_states(reward_entry.get("state"))
            else:
                reward_entry["states"] = normalize_states(reward_entry["states"])
            reward_entry["eval_states"] = normalize_states(reward_entry.get("eval_states"))
            reward_entry.pop("state", None)
            reward_entry.setdefault("state_hashes", {})
            reward_entry.setdefault("data_sha256", None)
        return manifest

    #
    # Notes
    #

    def add_note(self, model_dir: Path | str, message: str | None = None) -> None:
        """Appends one commit-style line to <model_dir>/notes.md. Empty message = skip."""
        if message is None:
            message = questionary.text("Note for this save (Enter to skip):").ask()
        if not message or not message.strip():
            return

        message = " ".join(message.split())  # keep it to a single line

        if self.history:
            idx = len(self.history) - 1
            class_path, _ = normalize_spec(self.history[-1]["reward"])
            states = ", ".join(normalize_states(self.history[-1].get("states"))) or "no track"
            context = f"#{idx} {class_path.split('.')[-1]} @ {states}"
        else:
            context = "no reward yet"

        stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        line = f"- {stamp} | {context} | {self.total_timesteps_trained:,} steps | {message}\n"

        notes_path = Path(model_dir) / "notes.md"
        is_new = not notes_path.exists()
        with open(notes_path, "a", encoding="utf-8") as f:
            if is_new:
                f.write("# Notes\n\n")
            f.write(line)

    @staticmethod
    def read_notes(model_dir: Path | str) -> list[str]:
        """Returns the note lines (without the '# Notes' header) from <model_dir>/notes.md."""
        notes_path = Path(model_dir) / "notes.md"
        if not notes_path.exists():
            return []
        return [l.rstrip() for l in notes_path.read_text(encoding="utf-8").splitlines() if l.startswith("- ")]

    @staticmethod
    def print_notes(model_dir: Path | str, last: int = 5) -> None:
        notes = ExperimentConfig.read_notes(model_dir)
        if not notes:
            return
        print("\nRecent notes:")
        for l in notes[-last:]:
            print(f"  {l}")
    #
    # Accessors
    #

    def get_wrappers(self) -> list[partial]:
        return [
            self._resolve(self.observation_wrapper, "observation"),
            self._resolve(self.action_wrapper, "action"),
        ]

    def get_termination_wrapper(self) -> partial:
        return self._resolve(self.termination_wrapper, "termination")

    def get_reward(self, index: int = -1) -> partial:
        index = index % len(self.history)
        return self._resolve(self.history[index]["reward"], "reward", index)

    def get_states(self) -> list[str]:
        """Return the list of tracks selected for the current reward-history entry."""
        if not self.history:
            raise ValueError("No training history exists; select a reward and track set first.")
        states = normalize_states(self.history[-1].get("states"))
        if not states:
            raise ValueError("The current training history entry contains no track states.")
        return states

    def get_eval_states(self) -> list[str]:
        """Return held-out evaluation tracks for the current history entry (may be empty)."""
        if not self.history:
            return []
        return normalize_states(self.history[-1].get("eval_states"))

    def set_reward_and_state(self) -> None:
        if len(self.history) > 0:
            print()
            console = Console()
            table = Table(title="Training Reward History", show_header=True, header_style="bold magenta")

            table.add_column("#", justify="right")
            table.add_column("Reward Wrapper", style="cyan")
            table.add_column("Parameters", style="yellow")
            table.add_column("States", style="blue")
            table.add_column("Eval States", style="dark_orange")
            table.add_column("Steps Trained", justify="right", style="green")

            for i, entry in enumerate(self.history):
                class_path, kwargs = normalize_spec(entry["reward"])
                wrapper_name = class_path.split(".")[-1]
                params_str = ", ".join(f"{k}={v}" for k, v in kwargs.items()) or "defaults"

                states_text = ", ".join(normalize_states(entry.get("states"))) or "-"
                eval_states_text = ", ".join(normalize_states(entry.get("eval_states"))) or "-"
                table.add_row(str(i), wrapper_name, params_str, states_text, eval_states_text, f"{entry['steps']:,}")

            console.print(table)
            print()

        reward = get_and_select_wrapper(rewards, gym.RewardWrapper)
        states = choose_states()
        eval_states = choose_states(
            exclude=states, # Can only choose states different from the training ones.
            allow_empty=True,
            prompt="Choose held-out tracks for generalization eval (Enter to skip)."
        )
        self.history.append({
            "reward": reward,
            "states": states,
            "eval_states": eval_states,
            "state_hashes": hash_state_files(states),
            "data_sha256": hash_data_directory(),
            "steps": 0,
        })

    def add_steps(self, steps: int) -> None:
        """Steps here is supposed to be the currently performed steps in that training session."""
        self.total_timesteps_trained += steps
        self.history[-1]["steps"] += steps

    def get_environment(
        self,
        render_mode: str | None = None,
        custom_state=None,
        state_mode: str = "random",
        use_eval_states: bool = False,
        use_start_bank: bool = False,
        free_drive: bool = False,
        augment: bool = False
    ):
        """Build the environment with state selection and episode boundaries innermost."""
        if state_mode not in {"random", "cycle"}:
            raise ValueError("state_mode must be 'random' or 'cycle'")

        data_dir = (BASE_DIR.parent / "data").resolve()
        stable_retro.data.Integrations.add_custom_path(str(data_dir))

        if custom_state is not None:
            selected_states = [str(custom_state)]
        elif use_eval_states:
            selected_states = self.get_eval_states()
            if not selected_states:
                raise ValueError("No held-out eval_states configured.")
        else:
            selected_states = self.get_states()
            if use_start_bank:
                selected_states = list_bank_states(selected_states)

        env = stable_retro.make(
            game=GAME_NAME,
            inttype=stable_retro.data.Integrations.CUSTOM,
            state=selected_states[0],
            scenario=None,
            render_mode=render_mode,
        )

        if custom_state is None and len(selected_states) > 1:
            env = RandomStateWrapper(
                env,
                states=selected_states,
                mode=state_mode,
                inttype=stable_retro.data.Integrations.CUSTOM,
            )
        
        term_fn = self.get_termination_wrapper()
        if free_drive:
            env = term_fn.func(
                env,
                finish_lap=5,
                max_bad_frames=1_000_000,
                max_frames=1_000_000,
            )
        else:
            env = term_fn(env)

        for wrapper in self.get_wrappers():
            env = wrapper(env)
        env = self.get_reward()(env)
        if free_drive:
            env = IgnoreStuckTruncationWrapper(env) # Ignore being stuck when free driving.

        if self.n_frameskip > 1:
            env = SkipFrame(env, skip=self.n_frameskip, record_frames=render_mode is not None)

        if augment:
            curr = env
            while curr is not None:
                if "apply_jitter" in curr.__dict__:
                    curr.apply_jitter = True
                    break
                curr = curr.__dict__.get("env")
            env = RandomMirrorWrapper(env, p=0.5)

        return env

    #
    # Persistence
    #

    def save(self, dir: Path | str, note: str | None = None, prompt_note: bool = True) -> None:
        """
        Writes the model directory:
          config.json   - training settings only
          wrappers/     - snapshots + manifest.json (wrapper classes, kwargs, reward history)
          notes.md      - appended to if `note` is given, or if prompt_note=True (asks interactively, Enter skips)
        """
        dir = Path(dir)
        dir.mkdir(parents=True, exist_ok=True)

        # Wrapper specs and the reward history live in the manifest, so they're left out here.
        config = asdict(self)
        for key in MANIFEST_FIELDS:
            config.pop(key)

        with open(dir / "config.json", "w") as f:
            json.dump(config, f, indent=4)

        self._save_wrapper_code(dir)

        if note is not None or prompt_note:
            self.add_note(dir, note)

    @classmethod
    def load(cls, filepath: Path | str, use_snapshots: bool = True) -> "ExperimentConfig":
        """
        Loads a config from a model directory or its config.json, merging in the wrapper
        specs and reward history from wrappers/manifest.json.

        With use_snapshots=True (default) wrappers are rebuilt from the code saved in
        <model_dir>/wrappers, so editing src/ afterwards doesn't change old experiments.
        Rewards added after loading (no snapshot yet) fall back to the live src code.
        Pass use_snapshots=False to deliberately run the current src code instead.
        """
        filepath = Path(filepath)
        if filepath.is_dir():
            filepath = filepath / "config.json"
        model_dir = filepath.parent

        with open(filepath, "r") as f:
            data = json.load(f)

        manifest = cls.load_manifest(model_dir)
        data["observation_wrapper"] = (manifest["observation"]["class_path"], manifest["observation"]["kwargs"])
        data["action_wrapper"] = (manifest["action"]["class_path"], manifest["action"]["kwargs"])
        termination = manifest.get("termination")
        data["termination_wrapper"] = (
            (termination["class_path"], termination.get("kwargs", {}))
            if termination else DEFAULT_TERMINATION_WRAPPER
        )
        data["history"] = [
            {
                "reward": (r["class_path"], r.get("kwargs", {})),
                "states": normalize_states(r.get("states", r.get("state"))),
                "eval_states": normalize_states(r.get("eval_states")),
                "state_hashes": dict(r.get("state_hashes", {})),
                "data_sha256": r.get("data_sha256"),
                "steps": r.get("steps", 0),
            }
            for r in manifest.get("rewards", [])
        ]

        config = cls(**data)
        if use_snapshots:
            config._snapshot_dir = model_dir
        return config

    @classmethod
    def build(cls) -> "ExperimentConfig":
        action = get_and_select_wrapper(actions, gym.ActionWrapper)
        obs = get_and_select_wrapper(observations, gym.ObservationWrapper)
        term_kwargs = prompt_wrapper_kwargs(RaceTerminationWrapper)
        termination = (DEFAULT_TERMINATION_WRAPPER[0], term_kwargs)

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
            observation_wrapper=obs,
            action_wrapper=action,
            termination_wrapper=termination,
            hyperparams=HYPERPARAM_PRESETS[hyperparams],
            n_framestack=n_framestack,
            n_frameskip=n_frameskip
        )

    @classmethod
    def clone_from(cls, template: "ExperimentConfig") -> "ExperimentConfig":
        """Create a fresh ExperimentConfig from an existing model, modifying only chosen parts."""
        obs = (template.observation_wrapper[0], copy.deepcopy(template.observation_wrapper[1]))
        action = (template.action_wrapper[0], copy.deepcopy(template.action_wrapper[1]))
        termination = (template.termination_wrapper[0], copy.deepcopy(template.termination_wrapper[1]))
        hyperparams = copy.deepcopy(template.hyperparams)
        n_frameskip = template.n_frameskip
        n_framestack = template.n_framestack

        last_entry = template.history[-1] if template.history else {}
        reward = (
            (last_entry["reward"][0], copy.deepcopy(last_entry["reward"][1]))
            if "reward" in last_entry
            else None
        )
        states = normalize_states(last_entry.get("states"))
        eval_states = normalize_states(last_entry.get("eval_states"))

        # Show what is being cloned
        console = Console()
        table = Table(title="Cloned Settings", show_header=True, header_style="bold cyan")
        table.add_column("Setting", style="bold")
        table.add_column("Value")
        table.add_row("Action", f"{action[0].split('.')[-1]} {action[1]}")
        table.add_row("Observation", f"{obs[0].split('.')[-1]} {obs[1]}")
        table.add_row("Termination", f"{termination[0].split('.')[-1]} {termination[1]}")
        table.add_row("Hyperparams", str(hyperparams or "Default (SB3)"))
        table.add_row("Skip / Stack", f"{n_frameskip} / {n_framestack}")
        table.add_row("Reward", f"{reward[0].split('.')[-1]} {reward[1]}" if reward else "-")
        table.add_row("Train tracks", ", ".join(states) or "-")
        table.add_row("Held-out tracks", ", ".join(eval_states) or "-")
        console.print(table)

        to_edit = questionary.checkbox(
            "Select any settings to change (Enter with none selected to keep all):",
            choices=[
                questionary.Choice("Action wrapper", value="action"),
                questionary.Choice("Observation wrapper", value="obs"),
                questionary.Choice("Termination wrapper", value="termination"),
                questionary.Choice("Hyperparameters", value="hyperparams"),
                questionary.Choice("Frameskip / Framestack", value="frame"),
                questionary.Choice("Reward wrapper", value="reward"),
                questionary.Choice("Train & Held-out tracks", value="tracks"),
            ],
        ).ask()
        if to_edit is None:
            raise KeyboardInterrupt
        to_edit = set(to_edit)

        if "action" in to_edit:
            action = get_and_select_wrapper(actions, gym.ActionWrapper)
        if "obs" in to_edit:
            obs = get_and_select_wrapper(observations, gym.ObservationWrapper)
        if "termination" in to_edit:
            term_kwargs = prompt_wrapper_kwargs(RaceTerminationWrapper)
            termination = (DEFAULT_TERMINATION_WRAPPER[0], term_kwargs)
        if "hyperparams" in to_edit:
            hyperparams = prompt_hyperparams(hyperparams, allow_arch_change=True)
        if "frame" in to_edit:
            n_frameskip = int(
                questionary.text(
                    "How many frames to skip?",
                    default=str(n_frameskip),
                    validate=lambda text: text.isdigit() and int(text) >= 1,
                ).ask()
            )
            n_framestack = int(
                questionary.text(
                    "How many frames to stack?",
                    default=str(n_framestack),
                    validate=lambda text: text.isdigit() and int(text) >= 1,
                ).ask()
            )
        if "reward" in to_edit or reward is None:
            reward = get_and_select_wrapper(rewards, gym.RewardWrapper)
        if "tracks" in to_edit or not states:
            states = choose_states()
            eval_states = choose_states(
                exclude=states,
                allow_empty=True,
                prompt="Choose held-out tracks for generalization eval (Enter to skip).",
            )

        # Fresh ExperimentConfig has _snapshot_dir = None, so it uses current live src/ code.
        return cls(
            observation_wrapper=obs,
            action_wrapper=action,
            termination_wrapper=termination,
            hyperparams=hyperparams,
            n_framestack=n_framestack,
            n_frameskip=n_frameskip,
            history=[{
                "reward": reward,
                "states": states,
                "eval_states": eval_states,
                "state_hashes": hash_state_files(states + eval_states),
                "data_sha256": hash_data_directory(),
                "steps": 0,
            }],
        )

    def configure_continue(self) -> None:
        """Show active settings and let the user tweak hyperparams, reward, or tracks independently."""
        last_entry = self.history[-1] if self.history else {}
        reward = normalize_spec(last_entry["reward"]) if "reward" in last_entry else None
        states = normalize_states(last_entry.get("states"))
        eval_states = normalize_states(last_entry.get("eval_states"))

        console = Console()
        table = Table(title="Current Model Settings", show_header=True, header_style="bold cyan")
        table.add_column("Setting", style="bold")
        table.add_column("Value")
        table.add_row("Total steps", f"{self.total_timesteps_trained:,}")
        table.add_row("Hyperparams", str(self.hyperparams or "Default (SB3)"))
        table.add_row("Reward", f"{reward[0].split('.')[-1]} {reward[1]}" if reward else "-")
        table.add_row("Train tracks", ", ".join(states) or "-")
        table.add_row("Held-out tracks", ", ".join(eval_states) or "-")
        console.print(table)

        to_edit = questionary.checkbox(
            "Select any settings to change for this run (Enter with none to keep all):",
            choices=[
                questionary.Choice("Hyperparameters", value="hyperparams"),
                questionary.Choice("Reward wrapper", value="reward"),
                questionary.Choice("Train & Held-out tracks", value="tracks"),
            ],
        ).ask()
        if to_edit is None:
            raise KeyboardInterrupt
        to_edit = set(to_edit)

        if "hyperparams" in to_edit:
            self.hyperparams = prompt_hyperparams(self.hyperparams, allow_arch_change=False)

        if "reward" in to_edit or "tracks" in to_edit:
            new_reward = (
                get_and_select_wrapper(rewards, gym.RewardWrapper)
                if "reward" in to_edit or reward is None
                else (reward[0], copy.deepcopy(reward[1]))
            )
            if "tracks" in to_edit or not states:
                new_states = choose_states()
                new_eval_states = choose_states(
                    exclude=new_states,
                    allow_empty=True,
                    prompt="Choose held-out tracks for generalization eval (Enter to skip).",
                )
            else:
                new_states = list(states)
                new_eval_states = list(eval_states)

            self.history.append({
                "reward": new_reward,
                "states": new_states,
                "eval_states": new_eval_states,
                "state_hashes": hash_state_files(new_states + new_eval_states),
                "data_sha256": hash_data_directory(),
                "steps": 0,
            })

    def start_run(
        self,
        mode: str,
        start_timesteps: int,
        steps_requested: int,
        use_start_bank: bool | None = None,
        weights_source: str | None = None,
    ) -> dict:
        """Append a new per-run audit entry to self.runs and return it for completion update."""
        entry = {
            "run_id": len(self.runs) + 1,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "mode": mode,
            "weights_source": weights_source,
            "use_start_bank": use_start_bank,
            "reward_index": len(self.history) - 1 if self.history else None,
            "start_timesteps": int(start_timesteps),
            "steps_requested": int(steps_requested),
            "steps_done": 0,
            "hyperparams": copy.deepcopy(self.hyperparams),
        }
        self.runs.append(entry)
        return entry


#
# String / Spec To Class conversion
#

def str_to_class(class_path: str) -> type:
    if not class_path or class_path == "Default":
        return None

    module_name, class_name = class_path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def spec_to_callable(spec: tuple | list | str) -> partial | type:
    """Converts a (path, kwargs) pair (tuple or list) or a legacy class path string into a callable, using live src code."""
    if isinstance(spec, (tuple, list)):
        cls = str_to_class(spec[0])
        return partial(cls, **restore_kwargs(cls, spec[1]))
    return str_to_class(spec)
