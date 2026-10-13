import sys
import numpy as np
import pygame
import questionary
import stable_retro
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecTransposeImage, DummyVecEnv, VecFrameStack
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
import gymnasium as gym
import time
import multiprocessing
from enum import Enum
from pathlib import Path
import gzip

# TODO: Add a way for ourselves to play the game.

# Project specific imports
from src.config import config as cfg

class ProcessType(str, Enum):
    TRAIN = "TRAIN"
    EVALUATE = "EVALUATE"
    PLAY = "PLAY"
    EXIT = "EXIT"

def build_vectorized_env(config: cfg.ExperimentConfig, num_envs=1, render_mode=None):
    """Builds a multiprocess environment, applies transposes, and stacks frames."""
    def make_env():
        e = config.get_environment(render_mode=render_mode)
        # Monitor is required for training/eval stats, but gets in the way of manual watching
        return e if render_mode else Monitor(e)
        
    # Use SubprocVecEnv for training (bypasses the 1-emulator limit).
    # Use DummyVecEnv for manual evaluation (keeps the window in the main OS thread).
    if render_mode:
        vec_env = DummyVecEnv([make_env])
    else:
        vec_env = SubprocVecEnv([make_env for _ in range(num_envs)])
        
    # Dynamic check to fix dimensions.
    obs_space = vec_env.observation_space
    is_image = isinstance(obs_space, gym.spaces.Box) and len(obs_space.shape) == 3
    is_dict_with_image = isinstance(obs_space, gym.spaces.Dict) and any(
        isinstance(s, gym.spaces.Box) and len(s.shape) == 3 for s in obs_space.spaces.values()
    )

    # If we are working with an image model we have to transpose it.
    if is_image or is_dict_with_image:
        vec_env = VecTransposeImage(vec_env)
        
    # Stacks the last n frames together so the AI can perceive velocity and turn direction.
    if config.n_framestack > 1:
        vec_env = VecFrameStack(vec_env, n_stack=config.n_framestack)
    
    return vec_env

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
    best_path = cfg.MODELS_DIR / name / "best_model.zip"
    model_path = cfg.MODELS_DIR / name / "model.zip"

    if model_path.exists():
        return PPO.load(model_path, env=env, **config.hyperparams)
    elif best_path.exists():
        return PPO.load(best_path, env=env, **config.hyperparams)
    else:
        print(f"\n[!] ERROR: Missing model weights at {model_path}")
        sys.exit(1)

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
        folder.name + (" (ONGOING)" if not (folder / "model.zip").exists() else "")
        for folder in cfg.MODELS_DIR.iterdir()
        if folder.is_dir()
        and ((folder / "model.zip").exists() or (folder / "best_model.zip").exists())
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
    ).ask().split(" ")[0]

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
            questionary.Choice(title="Play", value=ProcessType.PLAY),
            questionary.Choice(title="Exit", value=ProcessType.EXIT)
        ]
    ).ask()

    match process_type:
        case ProcessType.EXIT:
            sys.exit(0)
        
        case ProcessType.TRAIN:
            new: bool = questionary.select("Do you want to train a NEW model?", 
                choices=[
                    questionary.Choice(title="Yes", value=True),
                    questionary.Choice(title="No", value=False)
                ]
            ).ask() # We do it this way as to not have to leave the arrow keys.

            # We'll ask the user how many cores to use.
            max_cores = multiprocessing.cpu_count()
            recommended = max(1, max_cores - 2) # Leave at least 2 cores alive.

            num_envs = int(questionary.text(
                f"How many parallel environments? (Max: {max_cores}, Recommended: {recommended})",
                default=str(recommended),
                validate=lambda text: text.isdigit() and 1 <= int(text) <= max_cores
            ).ask())

            # If we want a new model we'll first build the config, then 
            model_name: str
            config: cfg.ExperimentConfig
            env: stable_retro.RetroEnv
            model: PPO
            if new:
                config = cfg.ExperimentConfig.build()
                config.set_reward_and_state()
                env = build_vectorized_env(config=config, num_envs=num_envs)

                model_name = (questionary.text(
                    "What do you want to call the model?",
                ).ask()).strip()
                model = PPO(policy_for(env.observation_space), env, verbose=1, **config.hyperparams)
            else:
                # Otherwise we grab the model name.
                model_name = choose_model()
                config = load_config(model_name)
                config.set_reward_and_state()
                env = build_vectorized_env(config=config, num_envs=num_envs)
                model = load_model(model_name, env, config)

            # Add a logger to the model
            model_log_path = str(cfg.MODELS_DIR / model_name / "logs")
            logger = configure(model_log_path, ["stdout", "tensorboard"])
            model.set_logger(logger=logger)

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
            env = build_vectorized_env(config, render_mode="rgb_array") # Will trigger recording and live view.
            model = load_model(model_name, env, config)

            evaluate_model(model_name, model, env)

        case ProcessType.PLAY:
            play_manual()

def play_manual():
    data_dir = (cfg.BASE_DIR.parent / "data").resolve()
    stable_retro.data.Integrations.add_custom_path(str(data_dir))
    
    # We will add Observation and Action Wrappers here later!
    env = stable_retro.make(
        game="SuperMarioKart-Snes",
        inttype=stable_retro.data.Integrations.CUSTOM,
        state=stable_retro.State.NONE,
        render_mode="rgb_array",
    )

    print(f"BUTTON MAP: {env.buttons}")

    obs, info = env.reset()

    # Initialize pygame
    pygame.init()
    screen = pygame.display.set_mode((obs.shape[1] * 2, obs.shape[0] * 2))
    pygame.display.set_caption("Manual Debug Mode")
    clock = pygame.time.Clock()

    running = True
    while running:
        action = np.zeros(12, dtype=np.int8)
        keys = pygame.key.get_pressed()

        if keys[pygame.K_w]: action[0] = 1       # 'Z' key -> B button (Gas)
        if keys[pygame.K_x]: action[1] = 1       # 'X' key -> Y button (Brake)
        if keys[pygame.K_UP]: action[4] = 1      # Up Arrow
        if keys[pygame.K_DOWN]: action[5] = 1    # Down Arrow
        if keys[pygame.K_LEFT]: action[6] = 1    # Left Arrow
        if keys[pygame.K_RIGHT]: action[7] = 1   # Right Arrow
        if keys[pygame.K_SPACE]: action[11] = 1  # Spacebar -> R button (Hop/Drift)
        if keys[pygame.K_RETURN]: action[3] = 1  # Enter -> Start (To skip menus)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_s:
                    state_data = env.em.get_state()

                    file_name = (questionary.text(
                        "Enter a name for the new state (e.g. BowsersCastle1):",
                    ).ask()).strip()
                    if not file_name.endswith(".state"):
                        file_name += ".state"

                    # Check whether the state already exists.
                    file_path: Path = cfg.BASE_DIR.parent / "data" / "SuperMarioKart-Snes" / file_name
                    override: bool = True
                    if file_path.exists():
                        override = questionary.select("Do you want to override the existing state?", 
                            choices=[
                                questionary.Choice(title="Yes", value=True),
                                questionary.Choice(title="No", value=False)
                            ]
                        ).ask()

                    if override:
                        # Save the state
                        with gzip.open(file_path, "wb") as f:
                            f.write(state_data)
                        print(f"[SUCCESS] Saved state to {file_path}!")

        obs, reward, terminated, truncated, info = env.step(action)

        # Render the game
        surface = pygame.surfarray.make_surface(np.transpose(obs, (1, 0, 2)))
        surface = pygame.transform.scale(surface, (obs.shape[1] * 2, obs.shape[0] * 2))
        screen.blit(surface, (0, 0))
        pygame.display.flip()

        # Diagnostics
        speed = info.get("kart1_speed", 0)
        surface_val = info.get("surface", 0)
        lap = info.get("lap", 0)
        current_checkpoint = info.get("current_checkpoint", 0)
        total_checkpoints = info.get("totalCheckpoints", 0)


        print(f"Speed: {speed} | Surface: {surface_val} | Lap: {lap} | Checkpoint: {current_checkpoint} | Total Checkpoints: {total_checkpoints}", end="\r")

        clock.tick(60)

    env.close()
    pygame.quit()
        
def train_model(model_name: str, model: PPO, config: cfg.ExperimentConfig, env, timesteps: int) -> None:
    # First of all write the current config.json
    config.save(cfg.MODELS_DIR / model_name / "config.json")

    checkpoint_dir = cfg.MODELS_DIR / model_name / "checkpoints"
    checkpoint_callback = CheckpointCallback(
        save_freq=max(50_000 // env.num_envs, 1), # Total comes to 50000 then.
        save_path=str(checkpoint_dir),
        name_prefix="model",
    )

    eval_env = build_vectorized_env(config, num_envs=1)
    eval_callback = EvalCallback(
        eval_env=eval_env,
        best_model_save_path=str(cfg.MODELS_DIR / model_name),
        log_path=str(cfg.MODELS_DIR / model_name / "logs"),
        eval_freq=max(10_000 // env.num_envs, 1), # Total comes to 10000 then.
        deterministic=True,
        render=False
    )

    try:
        model.learn(
            total_timesteps=timesteps, 
            reset_num_timesteps=False, 
            callback=[checkpoint_callback, eval_callback],
            progress_bar=True
        )

        config.add_steps(model.num_timesteps - config.total_timesteps_trained)
        dir = save_model(model_name, model, config)
        print(f"[TRAIN] Successfully saved to {dir}")

    except KeyboardInterrupt:
        print("\n[SYSTEM] Run interrupted by user. Cleaning up...")

        # Do the Bookkeeping.
        config.add_steps(model.num_timesteps - config.total_timesteps_trained)
        save_model(model_name, model, config)
    finally:
        env.close()
        eval_env.close()
        print("[SYSTEM] Environment closed.")

def evaluate_model(model_name: str, model: PPO, env) -> None:
    try:
        print(f"[EVAL] Loading {model_name} for evaluation...")
        obs = env.reset()

        # Initialize pygame
        pygame.init()
        screen = pygame.display.set_mode((768, 672))
        pygame.display.set_caption(f"Evaluating: {model_name}")
        
        # Target FPS settings
        target_fps = 60
        frame_time = 1.0 / target_fps
        
        while True:
            # Start the stopwatch for this frame
            start_time = time.perf_counter() 
            
            # The AI looks at the observation and predicts the best button to press
            ai_action, _states = model.predict(obs, deterministic=True)
            obs, rewards, dones, infos = env.step(ai_action)

            frame = env.render()
            if frame is not None:
                # Pygame expects the array rotated to (Width, Height, Channels)
                rotated_frame = np.transpose(frame, (1, 0, 2))
                surface = pygame.surfarray.make_surface(rotated_frame)
                
                # Scale the image and draw it to the screen
                scaled_surface = pygame.transform.scale(surface, (768, 672))
                screen.blit(scaled_surface, (0, 0))
                pygame.display.flip()
                
                # Prevent the window from freezing in the OS
                pygame.event.pump()

                # Check for any window events.
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        env.close()
                        pygame.quit()
                        return
            
            elapsed = time.perf_counter() - start_time
            time_to_sleep = frame_time - elapsed
            
            # Sleep just enough to lock it to 30 FPS
            if time_to_sleep > 0:
                time.sleep(time_to_sleep)
            
            if dones[0]:
                print("Episode finished. Resetting...")
                # Without break here the game will go until closed.

    except KeyboardInterrupt:
        print("\n[SYSTEM] Run interrupted by user. Cleaning up...")
    finally:
        env.close()
        pygame.quit()
        print("[SYSTEM] Environment closed.")

if __name__ == "__main__":
    main()
