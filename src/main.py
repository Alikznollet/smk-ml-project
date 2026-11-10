import sys
import questionary
import stable_retro
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
import multiprocessing
from enum import Enum
import subprocess
import webbrowser
import time
import os
from pathlib import Path
import multiprocessing as mp
import numpy as np
import gc

from imitation.algorithms import bc
from imitation.data import rollout
from src.modes import evaluate, play, train
from src.config import config as cfg
from src.utils import utils

class ProcessType(str, Enum):
    TRAIN = "TRAIN"
    EVALUATE = "EVALUATE"
    PLAY = "PLAY"
    EXIT = "EXIT"

def start_tensorboard(log_dir: str | Path, port: int = 6006):
    """Spawns TensorBoard in the background and opens the browser."""
    url = f"http://localhost:{port}"
    print(f"[SYSTEM] Booting TensorBoard on {url} ...")
    try:
        # Popen runs the process in the background without blocking Python
        subprocess.Popen(
            ["tensorboard", "--logdir", str(log_dir), "--port", str(port), "--reload_interval", "15"],
            stdout=subprocess.DEVNULL, 
            stderr=subprocess.DEVNULL
        )
        # Give the server 2 seconds to spin up before opening the browser
        time.sleep(2)

        # Try to open natively or via pwsh
        if "WSL_DISTRO_NAME" in os.environ:
            # We are in WSL: Ask Windows PowerShell to open the URL
            subprocess.run(["powershell.exe", "-Command", f"Start-Process '{url}'"])
        else:
            # We are on a native OS: Use the standard Python library
            webbrowser.open(url)

    except FileNotFoundError:
        print("[Warning] TensorBoard is not installed or not in PATH. Skipping.")
    except Exception as e:
        print(f"[Warning] Could not start TensorBoard: {e}")

def main():
    start_tensorboard(cfg.MODELS_DIR)

    while True:
        print()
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

        try:
            match process_type:
                case None | ProcessType.EXIT:
                    print("[SYSTEM] Shutting Down...")
                    break
                
                case ProcessType.TRAIN:
                    train_mode = questionary.select(
                        "How would you like to initialize the model?", 
                        choices=[
                            questionary.Choice(title="Start a NEW model from scratch", value="NEW"),
                            questionary.Choice(title="CONTINUE training an existing model", value="CONTINUE"),
                            questionary.Choice(title="IMITATION LEARNING (Pre-train a new model from an expert)", value="IL")
                        ]
                    ).ask()

                    if not train_mode:
                        continue # User cancelled

                    # Ask user how many cores to use
                    max_cores = multiprocessing.cpu_count()
                    recommended = max(1, max_cores - 2)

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

                    if train_mode == "NEW":
                        config = cfg.ExperimentConfig.build()
                        config.set_reward_and_state()
                        env = utils.build_vectorized_env(config=config, num_envs=num_envs)

                        model_name = (questionary.text("What do you want to call the model?").ask()).strip()

                        policy_type = utils.policy_for(env.observation_space)
                        optimal_device = "cpu" if policy_type == "MlpPolicy" else "auto"
                        model = PPO(policy=policy_type, env=env, device=optimal_device, verbose=1, **config.hyperparams)

                    elif train_mode == "CONTINUE":
                        model_name = utils.choose_model()
                        config = utils.load_config(model_name)
                        config.set_reward_and_state()
                        env = utils.build_vectorized_env(config=config, num_envs=num_envs)
                        model = utils.load_model(model_name, env, config)

                    elif train_mode == "IL":
                        print("\n[SYSTEM] --- Select the TEACHER ---")
                        teacher_name = utils.choose_model()
                        teacher_config = utils.load_config(teacher_name)
                        # Build the environment directly using the loaded config
                        teacher_env = utils.build_vectorized_env(config=teacher_config, num_envs=num_envs)
                        teacher_model = utils.load_model(teacher_name, teacher_env, teacher_config)

                        print("\n[SYSTEM] --- Configure the STUDENT ---")
                        model_name = (questionary.text("What do you want to call the NEW student model?").ask()).strip()
                        config = cfg.ExperimentConfig.build()
                        config.set_reward_and_state()
                        env = utils.build_vectorized_env(config=config, num_envs=num_envs)
                        
                        policy_type = utils.policy_for(env.observation_space)
                        optimal_device = "cpu" if policy_type == "MlpPolicy" else "auto"
                        model = PPO(policy=policy_type, env=env, device=optimal_device, verbose=1, **config.hyperparams)

                        chunks = 10
                        episodes_per_chunk = 1 # up this as much as your ram allows.
                        epochs_per_chunk = 2 # Train a couple of epochs per chunk

                        print(f"\n[SYSTEM] Starting iterative simulation and IL pre-training ({chunks} chunks)...")

                        for i in range(chunks):
                            print(f"\n--- IL Chunk {i+1}/{chunks} ---")
                            
                            #  Collect a small batch of trajectories
                            print("Simulating expert...")
                            transitions = rollout.rollout(
                                teacher_model,
                                teacher_env,
                                rollout.make_sample_until(min_timesteps=None, min_episodes=episodes_per_chunk),
                                rng=np.random.default_rng(),
                                unwrap=False # otherwise unwraps itself and bypasses our wrappers.
                            )

                            #  Wrap the SAME student policy in a new BC trainer
                            print("Training student on batch...")
                            bc_trainer = bc.BC(
                                observation_space=env.observation_space,
                                action_space=env.action_space,
                                demonstrations=transitions,
                                policy=model.policy, # Crucial: Refers to the underlying PPO policy
                                rng=np.random.default_rng(),
                                device=optimal_device
                            )
                            
                            # Train on this chunk
                            bc_trainer.train(n_epochs=epochs_per_chunk)

                            # Aggressively free up RAM before the next simulation (laptop no ram has)
                            del transitions
                            del bc_trainer
                            gc.collect()

                        print("\n[SYSTEM] Imitation Learning complete. Handing over to PPO...")
                        teacher_env.close()

                    # Add a logger to the model
                    model_log_path = str(cfg.MODELS_DIR / model_name / "logs")
                    logger = configure(model_log_path, ["stdout", "tensorboard"])
                    model.set_logger(logger=logger)

                    # Now get how much steps to continue training for.
                    timesteps = int(questionary.text(
                        "How many RL timesteps to train?", 
                        default="50000",
                        validate=lambda text: text.isdigit()
                    ).ask())

                    # Actually train the model.
                    train.train_model(model_name, model, config, env, timesteps)
                
                case ProcessType.EVALUATE:
                    model_name = utils.choose_model() # Prompt the model name.
                    state_name = utils.choose_state()
                    ctx = mp.get_context("spawn")

                    # Run the eval in a seperate process.
                    p = ctx.Process(
                        target=evaluate.evaluate_model,
                        args=(model_name, state_name,)
                    )
                    p.start()
                    p.join()

                case ProcessType.PLAY:
                    play.play_manual()

        except KeyboardInterrupt:
            print("\n[SYSTEM] Task interrupted by user. Returning to Main Menu...")
        except Exception as e:
            print(f"\n[ERROR] The task crashed: {e}")
            print("Returning to Main Menu...")

if __name__ == "__main__":
    sys.exit(main())
