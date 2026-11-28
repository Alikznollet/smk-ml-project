from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
import signal

from src.callbacks.track_logging import TrackLoggingCallback, HeldOutEvalCallback
from src.callbacks.adaptive_weights import AdaptiveTrackWeightCallback

from src.config import config as cfg
from src.utils import utils

class GracefulStopCallback(BaseCallback):
    """Stop training cleanly at the end of the current step on the first Ctrl+C."""

    def __init__(self):
        super().__init__()
        self.stop_requested = False
        self._prev_handler = None

    def _handle_sigint(self, signum, frame):
        if not self.stop_requested:
            self.stop_requested = True
            print(
                "\n[SYSTEM] Ctrl+C received — stopping after current step and saving cleanly... "
                "(Press Ctrl+C again to force quit)"
            )
        else:
            # Second Ctrl+C: restore default handler and raise KeyboardInterrupt immediately.
            self.restore()
            raise KeyboardInterrupt

    def install(self):
        self._prev_handler = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, self._handle_sigint)

    def restore(self):
        if self._prev_handler is not None:
            signal.signal(signal.SIGINT, self._prev_handler)
            self._prev_handler = None

    def _on_step(self) -> bool:
        return not self.stop_requested

def train_model(
    model_name: str,
    model: PPO,
    config: cfg.ExperimentConfig,
    env,
    timesteps: int,
    run_mode: str = "TRAIN",
    use_start_bank: bool | None = None,
    weights_source: str | None = None,
) -> None:
    start_timesteps = int(model.num_timesteps)
    run_entry = config.start_run(
        mode=run_mode,
        start_timesteps=start_timesteps,
        steps_requested=timesteps,
        use_start_bank=use_start_bank,
        weights_source=weights_source,
    )
    config.save(cfg.MODELS_DIR / model_name, note=None, prompt_note=False) # Just save temp config so intermediate eval works.

    checkpoint_dir = cfg.MODELS_DIR / model_name / "checkpoints"
    checkpoint_callback = CheckpointCallback(
        save_freq=max(50_000 // env.num_envs, 1), # Total comes to 50000 then.
        save_path=str(checkpoint_dir),
        name_prefix="model",
    )

    eval_freq = max(10_000 // env.num_envs, 1)
    eval_env = utils.build_vectorized_env(config, num_envs=1, state_mode="cycle")
    eval_callback = EvalCallback(
        eval_env=eval_env,
        n_eval_episodes=len(config.get_states()),
        best_model_save_path=str(cfg.MODELS_DIR / model_name),
        log_path=str(cfg.MODELS_DIR / model_name / "logs"),
        eval_freq=eval_freq,
        deterministic=True,
        render=False,
    )

    callbacks = [checkpoint_callback, eval_callback, TrackLoggingCallback()]

    heldout_env = None
    eval_states = config.get_eval_states()
    finish_lap = float(config.termination_wrapper[1].get("finish_lap", 5))
    if eval_states:
        heldout_env = utils.build_vectorized_env(
            config, num_envs=1, state_mode="cycle", use_eval_states=True
        )
        callbacks.append(
            HeldOutEvalCallback(
                eval_env=heldout_env,
                n_eval_episodes=len(eval_states),
                eval_freq=eval_freq,
                best_model_save_path=cfg.MODELS_DIR / model_name,
                max_progress_laps=finish_lap,
            )
        )

    # If more than one track do adaptive weights.
    if len(config.get_states()) > 1:
        callbacks.append(
            AdaptiveTrackWeightCallback(states=config.get_states(), target_laps=finish_lap)
        )

    stop_callback = GracefulStopCallback()
    callbacks.append(stop_callback)

    try:
        stop_callback.install()
        model.num_timesteps = max(model.num_timesteps, config.total_timesteps_trained) # Make sure the graphs line up.
        model.learn(
            total_timesteps=timesteps, 
            reset_num_timesteps=False, 
            callback=callbacks,
            progress_bar=True
        )
    except KeyboardInterrupt:
        print("\n[SYSTEM] Run interrupted by user. Cleaning up...")
    finally:
        # Restore normal Ctrl+C before saving/prompting for notes.
        stop_callback.restore()

        steps_done = max(0, int(model.num_timesteps) - start_timesteps)
        run_entry["steps_done"] = steps_done
        if steps_done > 0:
            config.add_steps(steps_done)
        save_dir = utils.save_model(model_name, model, config)
        print(f"[TRAIN] Saved to {save_dir}")

        env.close()
        eval_env.close()
        if heldout_env is not None:
            heldout_env.close()
        print("[SYSTEM] Environment closed.")
