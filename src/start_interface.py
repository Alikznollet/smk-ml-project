import os
import types
import sys
import inspect
from pathlib import Path
import questionary
import stable_retro
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
import gymnasium as gym
import time
from enum import Enum

import config.config as cfg

import wrappers.action_wrappers as action_wrappers

class ProcessType(str, Enum):
    TRAIN = "TRAIN"
    EVALUATE = "EVALUATE"
    EXIT = "EXIT"

def get_and_select_wrapper(wrappers_script: types.ModuleType, wrapper_type: type[gym.Wrapper]) -> tuple[str, type]:
    """
    Get the wrappers from the scrip provided and then prompt the user to choose one of them.
   
    Args:
        wrappers_script (types.ModuleType): The imported module containing the wrappers.
        wrapper_type (type[gym.Wrapper]): The type of wrapper we want to be grabbing from the module.
    
    Returns:
        tuple[str, type]: A tuple of the class name and the class instantiator.
    """
    WRAPPERS = {}
    menu_choices: list[questionary.Choice] = []

    for class_name, cls in inspect.getmembers(wrappers_script, inspect.isclass):
        if issubclass(cls, wrapper_type) and cls is not wrapper_type:
            desc = cls.__doc__.strip() if cls.__doc__ else class_name
            label = f"{desc}"

            WRAPPERS[class_name] = cls
            menu_choices.append(questionary.Choice(title=label, value=class_name))

    selected_class_name = questionary.select(
        f"Select an {wrapper_type.__name__}:",
        choices=menu_choices
    ).ask()

    return selected_class_name, WRAPPERS[selected_class_name]

def save_model(name: str, model: PPO, config: cfg.ExperimentConfig) -> str:
    model_dir = cfg.MODELS_DIR / name
    model_dir.mkdir(parents=True, exist_ok=True)

    # Define file paths.
    model_path = model_dir / "model"
    config_path = model_dir / "config.json"

    # Save all.
    model.save(str(model_path))
    config.save(config_path)

    print(f"[SYSTEM] Model and config saved to: {model_dir}")
    return model_dir

def load_config(name: str) -> cfg.ExperimentConfig:
    """Fetch the model's DNA so we can build its specific environment."""
    config_path = cfg.MODELS_DIR / name / "config.json"
    if not config_path.exists():
        print(f"\n[!] ERROR: Missing config file at {config_path}")
        sys.exit(1)
        
    return cfg.ExperimentConfig.load(config_path)

def load_model(name: str, env, config: cfg.ExperimentConfig) -> PPO:
    """Load the AI's brain into the fully prepared environment."""
    model_path = cfg.MODELS_DIR / name / "model.zip"
    if not model_path.exists():
        print(f"\n[!] ERROR: Missing model weights at {model_path}")
        sys.exit(1)
        
    return PPO.load(model_path, env=env, **config.hyperparams)

def policy_for(space) -> str:
    if isinstance(space, gym.spaces.Dict):
        return "MultiInputPolicy"
    if len(space.shape) == 3:
        return "CnnPolicy"
    return "MlpPolicy"

def get_available_models():
    """
    Returns a list of all pre-trained models.
    """
    return [
        folder.name
        for folder in cfg.MODELS_DIR.iterdir()
        if folder.is_dir()
        and (folder / "model.zip").exists()
        and (folder / "config.json").exists()
    ]

def choose_model() -> str:
    models = get_available_models()
    if len(models) == 0:
        print("[WARNING] No models found on disk.")
        sys.exit(0)

    return questionary.select(
        "Choose a model",
        choices=models
    ).ask()

def main():
    print("=" * 50)
    print("      SUPER MARIO KART - RL PIPELINE")
    print("=" * 50)

    # Prompt the user what they want to do.
    process_type = questionary.select(
        "What would you like to do?",
        choices=[
            questionary.Choice(title="Train", value=ProcessType.TRAIN),
            questionary.Choice(title="Evaluate", value=ProcessType.EVALUATE),
            questionary.Choice(title="Exit", value=ProcessType.EXIT)
        ]
    ).ask()

    match process_type:
        case ProcessType.EXIT:
            sys.exit(0)
        
        case ProcessType.TRAIN:
            new: bool = questionary.confirm("Do you want to train a NEW model?").ask()

            # If we want a new model we'll first build the config, then 
            model_name: str
            config: cfg.ExperimentConfig
            env: stable_retro.RetroEnv
            model: PPO
            if new:
                config = cfg.ExperimentConfig.build()
                config.set_reward()
                env = config.get_environment()

                model_name = (questionary.text(
                    "What do you want to call the model?",
                ).ask()).strip()
                model = PPO(policy_for(env.observation_space), env, verbose=1, **config.hyperparams)
            else:
                # Otherwise we grab the model name.
                model_name = choose_model()
                config = load_config(model_name)
                config.set_reward()
                env = config.get_environment()
                model = load_model(model_name, env, config)

            # Now get how much steps to continue training for.
            timesteps = int(questionary.text(
                "How many timesteps to train?", 
                default="50000",
                validate=lambda text: text.isdigit()
            ).ask())

            # Actually train the model.
            train_model(model_name, model, config, env, timesteps)
        
        case ProcessType.EVALUATE:
            model_name = choose_model()
            config = load_config(model_name)
            env = config.get_environment("human")
            model = load_model(model_name, env, config)

            evaluate_model(model_name, model, env)

def train_model(model_name: str, model: PPO, config: cfg.ExperimentConfig, env, timesteps: int) -> None:
    checkpoint_dir = cfg.MODELS_DIR / model_name / "checkpoints"
    callback = CheckpointCallback(
        save_freq=50_000,
        save_path=str(checkpoint_dir),
        name_prefix="model",
    )

    try:
        model.learn(total_timesteps=timesteps, reset_num_timesteps=False, callback=callback)
        config.add_steps(model.num_timesteps)
        dir = save_model(model_name, model, config)
        print(f"[TRAIN] Successfully saved to {dir}")

    except KeyboardInterrupt:
        print("\n[SYSTEM] Run interrupted by user. Cleaning up...")

        # Do the Bookkeeping.
        config.add_steps(model.num_timesteps)
        save_model(model_name, model, config)
    finally:
        env.close()
        print("[SYSTEM] Environment closed.")

def evaluate_model(model_name: str, model: PPO, env) -> None:
    try:
        print(f"[EVAL] Loading {model_name} for evaluation...")
        
        obs, info = env.reset()
        
        # Target FPS settings
        target_fps = 60
        frame_time = 1.0 / target_fps
        
        while True:
            # Start the stopwatch for this frame
            start_time = time.perf_counter() 
            
            # The AI looks at the observation and predicts the best button to press
            ai_action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(ai_action)
            
            elapsed = time.perf_counter() - start_time
            time_to_sleep = frame_time - elapsed
            
            # Sleep just enough to lock it to 30 FPS
            if time_to_sleep > 0:
                time.sleep(time_to_sleep)
            
            if terminated or truncated:
                print("Episode finished. Resetting...")
                obs, info = env.reset()
                break # Remove break to loop indefinitely
    except KeyboardInterrupt:
        print("\n[SYSTEM] Run interrupted by user. Cleaning up...")
    finally:
        env.close()
        print("[SYSTEM] Environment closed.")

if __name__ == "__main__":
    main()
