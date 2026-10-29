import sys
import questionary
import stable_retro
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
import multiprocessing
from enum import Enum

from src.modes import evaluate, play, train
from src.config import config as cfg
from src.utils import utils

class ProcessType(str, Enum):
    TRAIN = "TRAIN"
    EVALUATE = "EVALUATE"
    PLAY = "PLAY"
    EXIT = "EXIT"

def choose_state():
    data_dir = (cfg.BASE_DIR.parent / "data").resolve()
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
            # use at most 8 cores as RAM balloons too much otherwise.
            max_cores = min(8, multiprocessing.cpu_count() - 2)
            recommended = max(1, max_cores)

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
                env = utils.build_vectorized_env(config=config, num_envs=num_envs)

                model_name = (questionary.text(
                    "What do you want to call the model?",
                ).ask()).strip()
                if "policy_kwargs" not in config.hyperparams:
                    config.hyperparams["policy_kwargs"] = {}
                config.hyperparams["policy_kwargs"]["share_features_extractor"] = False
                config.hyperparams["policy_kwargs"]["net_arch"] = {"pi": [256, 256], "vf": [256, 256]}

                policy_type = utils.policy_for(env.observation_space)
                optimal_device = "cpu" if policy_type == "MlpPolicy" else "auto"
                model = PPO(policy=policy_type, env=env, device=optimal_device, verbose=1, **config.hyperparams)
            else:
                # Otherwise we grab the model name.
                model_name = utils.choose_model()
                config = utils.load_config(model_name)
                config.set_reward_and_state()
                env = utils.build_vectorized_env(config=config, num_envs=num_envs)
                model = utils.load_model(model_name, env, config)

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
            train.train_model(model_name, model, config, env, timesteps)
        
        case ProcessType.EVALUATE:
            model_name = utils.choose_model()
            config = utils.load_config(model_name)

            state = choose_state() # Choose a custom state.
            env = utils.build_vectorized_env(config, render_mode="rgb_array", custom_state=state) # Will trigger recording and live view.
            model = utils.load_model(model_name, env, config)

            evaluate.evaluate_model(model_name, model, env)

        case ProcessType.PLAY:
            play.play_manual()

if __name__ == "__main__":
    main()
