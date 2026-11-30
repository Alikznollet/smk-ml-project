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
from src.modes import evaluate, play, train, pre_training, benchmark, harvest
from src.config import config as cfg
from src.utils import utils

class ProcessType(str, Enum):
    TRAIN = "TRAIN"
    EVALUATE = "EVALUATE"
    BENCHMARK = "BENCHMARK"
    HARVEST = "HARVEST"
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
                questionary.Choice(title="Benchmark", value=ProcessType.BENCHMARK),
                questionary.Choice(title="Harvest", value=ProcessType.HARVEST),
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
                            questionary.Choice(title="CLONE settings from an existing model (new weights)", value="CLONE"),
                            questionary.Choice(title="CONTINUE training an existing model", value="CONTINUE"),
                            questionary.Choice(title="IMITATION LEARNING (Pre-train a new model from an expert)", value="IL"),
                        ],
                    ).ask()

                    if not train_mode:
                        continue # User cancelled

                    # Ask user how many cores to use
                    max_cores = multiprocessing.cpu_count()
                    recommended = max(1, max_cores - 2)

                    num_envs = int(questionary.text(
                        f"How many parallel environments? (Max: {max_cores}, Recommended: {recommended})\n"
                        "note: Each thread will consume about 2 gb of ram, so choose wisely.",
                        default=str(recommended),
                        validate=lambda text: text.isdigit() and 1 <= int(text) <= max_cores
                    ).ask())

                    # If we want a new model we'll first build the config, then 
                    model_name: str
                    config: cfg.ExperimentConfig
                    env: stable_retro.RetroEnv
                    model: PPO

                    use_start_bank = None
                    weights_source = None

                    if train_mode == "NEW":
                        config = cfg.ExperimentConfig.build()
                        config.set_reward_and_state()
                        use_start_bank = questionary.confirm(
                            "Include harvested mid-race start bank states (@cp) for training?",
                            default=False,
                        ).ask()
                        mirror_augment = questionary.confirm(
                            "Enable random left-right mirror augmentation during training?",
                            default=True,
                        ).ask()
                        env = utils.build_vectorized_env(
                            config=config, num_envs=num_envs, use_start_bank=use_start_bank, augment=mirror_augment
                        )
                        model_name = (questionary.text("What do you want to call the model?").ask()).strip()
                        policy_type = utils.policy_for(env.observation_space)
                        optimal_device = "cpu" if policy_type == "MlpPolicy" else "auto"
                        hp = cfg.resolve_hyperparams(config.hyperparams, num_envs)
                        model = PPO(policy=policy_type, env=env, device=optimal_device, verbose=1, **hp)
                        weights_source = "scratch"

                    elif train_mode == "CLONE":
                        print("\n[SYSTEM] Select a model to copy settings from:")
                        template_name = utils.choose_model()
                        template_config = utils.load_config(template_name)
                        config = cfg.ExperimentConfig.clone_from(template_config)

                        use_start_bank = questionary.confirm(
                            "Include harvested mid-race start bank states (@cp) for training?",
                            default=False,
                        ).ask()
                        mirror_augment = questionary.confirm(
                            "Enable random left-right mirror augmentation during training?",
                            default=True,
                        ).ask()
                        env = utils.build_vectorized_env(
                            config=config, num_envs=num_envs, use_start_bank=use_start_bank, augment=mirror_augment
                        )
                        model_name = (questionary.text("What do you want to call the new model?").ask()).strip()
                        policy_type = utils.policy_for(env.observation_space)
                        optimal_device = "cpu" if policy_type == "MlpPolicy" else "auto"
                        hp = cfg.resolve_hyperparams(config.hyperparams, num_envs)
                        model = PPO(policy=policy_type, env=env, device=optimal_device, verbose=1, **hp)
                        weights_source = f"clone:{template_name}"

                    elif train_mode == "CONTINUE":
                        model_name = utils.choose_model()
                        weights_path = utils.choose_model_weights(model_name)
                        config = utils.load_config(model_name)
                        config.configure_continue()
                        use_start_bank = questionary.confirm(
                            "Include harvested mid-race start bank states (@cp) for training?",
                            default=False,
                        ).ask()
                        mirror_augment = questionary.confirm(
                            "Enable random left-right mirror augmentation during training?",
                            default=True,
                        ).ask()
                        env = utils.build_vectorized_env(
                            config=config, num_envs=num_envs, use_start_bank=use_start_bank, augment=mirror_augment
                        )
                        model = utils.load_model(model_name, env, config, weights_path=weights_path)
                        weights_source = weights_path.name

                    elif train_mode == "IL":
                        model_name, model, config, env = pre_training.run_imitation_learning(num_envs)
                        weights_source = "bc_pretrained.zip"

                    # Add a logger to the model
                    model_log_path = str(cfg.MODELS_DIR / model_name / "logs")
                    logger = configure(model_log_path, ["stdout", "tensorboard"])
                    model.set_logger(logger=logger)

                    timesteps = int(questionary.text(
                        "How many RL timesteps to train?", 
                        default="50000",
                        validate=lambda text: text.isdigit()
                    ).ask())

                    train.train_model(
                        model_name,
                        model,
                        config,
                        env,
                        timesteps,
                        run_mode=train_mode,
                        use_start_bank=use_start_bank,
                        weights_source=weights_source,
                    )
                
                case ProcessType.EVALUATE:
                    model_name = utils.choose_model()
                    weights_path = utils.choose_model_weights(model_name)
                    state_name = cfg.choose_single_state()
                    ctx = mp.get_context("spawn")
                    p = ctx.Process(
                        target=evaluate.evaluate_model,
                        args=(model_name, state_name, str(weights_path)),
                    )
                    p.start()
                    p.join()

                case ProcessType.BENCHMARK:
                    benchmark.run_benchmark()

                case ProcessType.HARVEST:
                    harvest.run_harvest()

                case ProcessType.PLAY:
                    play.play_manual()

        except KeyboardInterrupt:
            print("\n[SYSTEM] Task interrupted by user. Returning to Main Menu...")
        except Exception as e:
            print(f"\n[ERROR] The task crashed: {e}")
            print("Returning to Main Menu...")

if __name__ == "__main__":
    sys.exit(main())
