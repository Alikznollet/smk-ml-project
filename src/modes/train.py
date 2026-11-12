from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback

from src.callbacks.track_logging import TrackLoggingCallback

from src.config import config as cfg
from src.utils import utils

def train_model(model_name: str, model: PPO, config: cfg.ExperimentConfig, env, timesteps: int) -> None:
    # First of all write the current config.json
    config.save(cfg.MODELS_DIR / model_name, note=None, prompt_note=False) # Just save temp config so intermediate eval works.

    checkpoint_dir = cfg.MODELS_DIR / model_name / "checkpoints"
    checkpoint_callback = CheckpointCallback(
        save_freq=max(50_000 // env.num_envs, 1), # Total comes to 50000 then.
        save_path=str(checkpoint_dir),
        name_prefix="model",
    )

    eval_env = utils.build_vectorized_env(config, num_envs=1, state_mode="cycle")
    eval_callback = EvalCallback(
        eval_env=eval_env,
        n_eval_episodes=len(config.get_states()),
        best_model_save_path=str(cfg.MODELS_DIR / model_name),
        log_path=str(cfg.MODELS_DIR / model_name / "logs"),
        eval_freq=max(10_000 // env.num_envs, 1), # Total comes to 10000 then.
        deterministic=True,
        render=False
    )

    track_logging_callback = TrackLoggingCallback()

    try:
        model.learn(
            total_timesteps=timesteps, 
            reset_num_timesteps=False, 
            callback=[checkpoint_callback, eval_callback, track_logging_callback],
            progress_bar=True
        )

        config.add_steps(model.num_timesteps - config.total_timesteps_trained)
        dir = utils.save_model(model_name, model, config)
        print(f"[TRAIN] Successfully saved to {dir}")

    except KeyboardInterrupt:
        print("\n[SYSTEM] Run interrupted by user. Cleaning up...")

        # Do the Bookkeeping.
        config.add_steps(model.num_timesteps - config.total_timesteps_trained)
        utils.save_model(model_name, model, config)
    finally:
        env.close()
        eval_env.close()
        print("[SYSTEM] Environment closed.")
