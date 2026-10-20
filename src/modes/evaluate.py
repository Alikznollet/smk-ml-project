import time
import numpy as np
from stable_baselines3 import PPO
from src.rendering.dashboard import TelemetryDashboard, get_dashboard

def to_display_frame(obs: np.ndarray) -> np.ndarray:
    """Robustly converts ANY SB3 observation (stacked, transposed, etc.) to a clean (H, W, 3) RGB image."""
    frame = obs[0] if obs.ndim == 4 else obs
    
    if frame.ndim == 3:
        if frame.shape[0] < frame.shape[1] and frame.shape[0] < frame.shape[2]:
            frame = np.transpose(frame, (1, 2, 0))

        if frame.shape[-1] > 3:
            frame = frame[..., -3:]
        elif frame.shape[-1] == 1:
            frame = np.repeat(frame, 3, axis=-1)
            
    elif frame.ndim == 2:
        frame = np.stack([frame]*3, axis=-1)
    return np.ascontiguousarray(frame)


def evaluate_model(model_name: str, model: PPO, env) -> None:
    dashboard = None
    try:
        print(f"[EVAL] Loading {model_name} for evaluation...")
        obs = env.reset()

        # Extract real pixel dimensions using our bulletproof formatter
        display_frame = to_display_frame(obs)
        h, w, _ = display_frame.shape

        # Initialize dashboard with correct 224x256 dimensions
        dashboard = get_dashboard(h, w)

        target_fps = 60
        frame_time = 1.0 / target_fps

        while dashboard.is_running():
            start_time = time.perf_counter()

            # Model prediction uses the original PyTorch-ordered obs (with all 12 channels)
            ai_action, _states = model.predict(obs, deterministic=True)
            obs, rewards, dones, infos = env.step(ai_action)

            # Extract and format values for the DPG widgets
            current_frame = to_display_frame(obs)
            current_action = ai_action[0] if ai_action.ndim > 1 else ai_action
            
            # Safely handle VecEnv nested infos/rewards
            current_info = infos[0] if isinstance(infos, (list, tuple, np.ndarray)) else infos
            current_reward = float(rewards[0]) if isinstance(rewards, (list, tuple, np.ndarray)) else float(rewards)

            # Safe texture and telemetry update
            dashboard.update(
                obs=current_frame,
                action=current_action,
                info=current_info,
                reward=current_reward
            )

            is_done = dones[0] if isinstance(dones, (list, tuple, np.ndarray)) else dones
            if is_done:
                print("Episode finished. Resetting...")

            # Maintain synchronous 60 FPS
            elapsed = time.perf_counter() - start_time
            time_to_sleep = frame_time - elapsed
            if time_to_sleep > 0:
                time.sleep(time_to_sleep)

    except KeyboardInterrupt:
        print("\n[SYSTEM] Run interrupted by user. Cleaning up...")
    finally:
        env.close()
        if dashboard is not None:
            dashboard.close()
        print("[SYSTEM] Environment closed.")
