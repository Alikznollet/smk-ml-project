import questionary
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecTransposeImage, DummyVecEnv, VecFrameStack
from stable_baselines3.common.monitor import Monitor
import gymnasium as gym
import signal
from pathlib import Path
import re

from src.config import config as cfg

def build_vectorized_env(
    config: cfg.ExperimentConfig,
    num_envs=1,
    render_mode=None,
    custom_state=None,
    state_mode: str = "random",
    use_eval_states: bool = False,
    use_start_bank: bool = False,
    free_drive: bool = False,
    augment: bool = False
):
    """Build vectorized environments with random/cycling track selection."""
    if isinstance(custom_state, (list, tuple)):
        states_per_env = list(custom_state)
        num_envs = len(states_per_env)
    else:
        states_per_env = [custom_state] * num_envs

    def make_env(state):
        def _init():
            if not render_mode:
                # Let the main process catch Ctrl+C and close workers cleanly via env.close().
                signal.signal(signal.SIGINT, signal.SIG_IGN)
            e = config.get_environment(
                render_mode=render_mode,
                custom_state=state,
                state_mode=state_mode,
                use_eval_states=use_eval_states,
                use_start_bank=use_start_bank,
                free_drive=free_drive,
                augment=augment
            )
            return e if render_mode else Monitor(e)
        return _init

    if render_mode:
        vec_env = DummyVecEnv([make_env(states_per_env[0])])
    else:
        vec_env = SubprocVecEnv([make_env(s) for s in states_per_env])

    obs_space = vec_env.observation_space
    is_image = isinstance(obs_space, gym.spaces.Box) and len(obs_space.shape) == 3
    is_dict_with_image = isinstance(obs_space, gym.spaces.Dict) and any(
        isinstance(s, gym.spaces.Box) and len(s.shape) == 3 for s in obs_space.spaces.values()
    )

    if is_image or is_dict_with_image:
        vec_env = VecTransposeImage(vec_env)

    if config.n_framestack > 1:
        vec_env = VecFrameStack(vec_env, n_stack=config.n_framestack)

    return vec_env

def save_model(name: str, model: PPO, config: cfg.ExperimentConfig) -> str:
    model_dir = cfg.MODELS_DIR / name
    model_dir.mkdir(parents=True, exist_ok=True)

    # Define file paths.
    model_path = model_dir / "model"
    config_path = model_dir

    # Save all.
    model.save(str(model_path))
    config.save(config_path)

    print(f"[SYSTEM] Model and config saved to: {model_dir}")
    return model_dir

def load_config(name: str) -> cfg.ExperimentConfig:
    """Fetch the model's DNA so we can build its specific environment."""
    config_path = cfg.MODELS_DIR / name
    if not config_path.exists():
        print(f"\n[!] ERROR: Missing config file at {config_path}")
        raise Exception
        
    return cfg.ExperimentConfig.load(config_path)

def choose_model_weights(model_name: str) -> Path:
    """Prompt to pick best_heldout_model.zip, best_model.zip, model.zip, or a checkpoint."""
    model_dir = cfg.MODELS_DIR / model_name
    candidates: list[tuple[str, Path]] = []

    for label, fname in [
        ("best_heldout_model.zip (best generalization)", "best_heldout_model.zip"),
        ("best_model.zip (best train eval)", "best_model.zip"),
        ("model.zip (final weights)", "model.zip"),
    ]:
        p = model_dir / fname
        if p.exists():
            candidates.append((label, p))

    ckpt_dir = model_dir / "checkpoints"
    if ckpt_dir.exists():
        for p in sorted(ckpt_dir.glob("model_*_steps.zip")):
            candidates.append((f"checkpoint: {p.name}", p))

    if not candidates:
        raise FileNotFoundError(f"No model weight files found in {model_dir}")
    if len(candidates) == 1:
        return candidates[0][1]

    selected = questionary.select(
        "Which weights file do you want to load?",
        choices=[questionary.Choice(title=lbl, value=path) for lbl, path in candidates],
    ).ask()
    if selected is None:
        raise KeyboardInterrupt
    return selected


def load_model(name: str, env, config: cfg.ExperimentConfig, weights_path: Path | str | None = None) -> PPO:
    """Load the AI's brain into the fully prepared environment."""
    hp = cfg.resolve_hyperparams(config.hyperparams, env.num_envs)
    hp.pop("policy_kwargs", None)  # Architecture already stored in the zip.
    device = "cpu" if policy_for(env.observation_space) == "MlpPolicy" else "auto"

    if weights_path is not None:
        return PPO.load(weights_path, env=env, device=device, **hp)

    best_path = cfg.MODELS_DIR / name / "best_model.zip"
    model_path = cfg.MODELS_DIR / name / "model.zip"
    if model_path.exists():
        return PPO.load(model_path, env=env, device=device, **hp)
    if best_path.exists():
        return PPO.load(best_path, env=env, device=device, **hp)
    raise FileNotFoundError(f"Missing model weights at {model_path}")

def policy_for(space) -> str:
    if isinstance(space, gym.spaces.Dict):
        return "MultiInputPolicy"
    if len(space.shape) == 3:
        return "CnnPolicy"
    return "MlpPolicy"

def _natural_key(path: Path):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]

def get_available_models():
    """
    Returns a naturally sorted list of all pre-trained models.
    """
    return [
        folder.name + (" (ONGOING)" if not (folder / "model.zip").exists() else "")
        for folder in sorted(cfg.MODELS_DIR.iterdir(), key=_natural_key)
        if folder.is_dir()
        and ((folder / "model.zip").exists() or (folder / "best_model.zip").exists())
        and (folder / "config.json").exists()
    ]

def choose_model() -> str:
    models = get_available_models()
    if len(models) == 0:
        print("[WARNING] No models found on disk.")
        raise Exception

    choices = []
    for m in models:
        name = m.split(" ")[0]
        notes = cfg.ExperimentConfig.read_notes(cfg.MODELS_DIR / name)

        title = m
        if notes:
            parts = [p.strip() for p in notes[-1][2:].split(" | ")]   # date | context | steps | message
            message = parts[-1] if len(parts) > 1 else ""
            if len(message) > 60:
                message = message[:57] + "..."
            title = f"{m}  |  {parts[0]}: {message}"

        choices.append(questionary.Choice(title=title, value=name))

    name = questionary.select("Choose a model", choices=choices).ask()
    if name is None:        # Ctrl-C
        raise Exception

    cfg.ExperimentConfig.print_notes(cfg.MODELS_DIR / name)
    return name

