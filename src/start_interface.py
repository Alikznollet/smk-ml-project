import os
import types
import sys
import inspect
from pathlib import Path
import questionary
import stable_retro
from stable_baselines3 import PPO
import gymnasium as gym
import time

from config.config import ExperimentConfig

import wrappers.action_wrappers as action_wrappers

ACTION_WRAPPERS = {}
for class_name, cls in inspect.getmembers(action_wrappers, inspect.isclass):
    if issubclass(cls, gym.ActionWrapper) and cls is not gym.ActionWrapper:
        desc = cls.__doc__.strip() if cls.__doc__ else class_name
        label = f"{desc}"

        ACTION_WRAPPERS[label] = cls

# --- DIRECTORY SETUP ---
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = (BASE_DIR.parent / "models").resolve()
MODELS_DIR.mkdir(parents=True, exist_ok=True) # Auto-create if it doesn't exist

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

def save_model(name: str, model: PPO, config: ExperimentConfig) -> None:
    model_dir = MODELS_DIR / name
    model_dir.mkdir(parents=True, exist_ok=True)

    # Define file paths.
    model_path = model_dir / "model"
    config_path = model_dir / "config.json"

    # Save all.
    model.save(str(model_path))
    config.save(config_path)

    print(f"[SYSTEM] Model and config saved to: {model_dir}")

def load_config(name: str) -> ExperimentConfig:
    """Fetch the model's DNA so we can build its specific environment."""
    config_path = MODELS_DIR / name / "config.json"
    if not config_path.exists():
        print(f"\n[!] ERROR: Missing config file at {config_path}")
        sys.exit(1)
        
    return ExperimentConfig.load(config_path)

def load_model(name: str, env) -> PPO:
    """Load the AI's brain into the fully prepared environment."""
    model_path = MODELS_DIR / name / "model.zip"
    if not model_path.exists():
        print(f"\n[!] ERROR: Missing model weights at {model_path}")
        sys.exit(1)
        
    return PPO.load(model_path, env=env)

def get_available_models():
    """
    Returns a list of all pre-trained models.
    """
    valid_exts = {".zip"} # SB3 uses .zip for PPO models
    return [f.name for f in MODELS_DIR.iterdir() if f.is_file() and f.suffix in valid_exts]

def setup_environment(render_mode, wrappers: list[gym.Wrapper]):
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
        render_mode=render_mode
    )

    # Wrap the environment using specific action combinations.
    for wrapper in wrappers:
        env = wrapper(env)

    return env

def main():
    print("=" * 50)
    print("      SUPER MARIO KART - RL PIPELINE")
    print("=" * 50)

    # 1. MAIN MENU: Choose the operational mode
    action = questionary.select(
        "What would you like to do?",
        choices=[
            "Train a NEW model",
            "Resume training an EXISTING model",
            "Evaluate/Watch a trained model",
            "Exit"
        ]
    ).ask()

    if not action or action == "Exit":
        sys.exit(0)

    # 2. MODEL SELECTION & CONFIGURATION
    model_path = None
    timesteps = 0

    if action == "Train a NEW model":
        model_name = questionary.text("Enter a name for the new model (e.g., ppo_mario_v1):").ask()
        if not model_name: sys.exit(0)
        model_path = MODELS_DIR / f"{model_name}.zip"
        
        timesteps = int(questionary.text(
            "How many timesteps to train?", 
            default="100000",
            validate=lambda text: text.isdigit() and int(text) > 0
        ).ask())

    elif action in ["Resume training an EXISTING model", "Evaluate/Watch a trained model"]:
        available_models = get_available_models()
        if not available_models:
            print("\n[!] No models found. Please train a new model first.")
            sys.exit(1)
            
        selected_model = questionary.select("Select a model:", choices=available_models).ask()
        if not selected_model: sys.exit(0)
        model_path = MODELS_DIR / selected_model
        
        if "Resume" in action:
            timesteps = int(questionary.text(
                "How many additional timesteps to train?", 
                default="50000",
                validate=lambda text: text.isdigit()
            ).ask())

    # Get ALL needed wrappers
    action_wrapper_name, action_wrapper = get_and_select_wrapper(action_wrappers, gym.ActionWrapper)

    # 3. GRAPHICS TOGGLE
    # Headless is required for fast training. rgb_array is used for recording/OpenCV.
    render_choice = questionary.select(
        "Select Graphics Mode:",
        choices=[
            "Headless (Fastest, required for training)",
            "Record to MP4 (rgb_array)",
            "Live Window (human/OpenCV)"
        ]
    ).ask()
    
    if not render_choice: sys.exit(0)
    
    render_mode = None
    if "rgb_array" in render_choice: render_mode = "rgb_array"
    if "Live Window" in render_choice: render_mode = "human" # Or "rgb_array" if using the OpenCV script

    # ==========================================
    # EXECUTION BLOCKS
    # ==========================================
    print(f"\n[SYSTEM] Initializing environment with render_mode='{render_mode}'...")
    env = setup_environment(render_mode, [
        action_wrapper
    ])

    try:
        # --- TRAIN NEW ---
        if action == "Train a NEW model":
            print(f"[TRAIN] Creating new PPO model: {model_path.name}")
            model = PPO("CnnPolicy", env, verbose=1, tensorboard_log="./tensorboard_logs/")
            model.learn(total_timesteps=timesteps)
            model.save(str(model_path).replace(".zip", ""))
            print(f"[TRAIN] Successfully saved to {model_path}")

        # --- RESUME TRAINING ---
        elif action == "Resume training an EXISTING model":
            print(f"[TRAIN] Loading {model_path.name} to continue training...")
            model = PPO.load(model_path, env=env)
            model.learn(total_timesteps=timesteps, reset_num_timesteps=False)
            model.save(str(model_path).replace(".zip", ""))
            print(f"[TRAIN] Successfully updated and saved to {model_path}")

        # --- EVALUATE / WATCH ---
        elif action == "Evaluate/Watch a trained model":
            print(f"[EVAL] Loading {model_path.name} for evaluation...")
            model = PPO.load(model_path)
            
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
                
                # --- FPS LIMITER LOGIC ---
                # Only delay if we are actually watching it live
                if render_mode == "human":
                    # Calculate how long the prediction and environment step took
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
