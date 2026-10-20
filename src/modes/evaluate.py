import time
import numpy as np
from stable_baselines3 import PPO
from src.rendering.dashboard import TelemetryDashboard, get_dashboard
import torch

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

def get_action_lookup(env):
    """Retrieves the 12-dim action array list from SuperMarioKartActionWrapperV1."""
    if hasattr(env, "get_attr"):
        return env.get_attr("_actions")[0]
    curr = env
    while hasattr(curr, "env"):
        if hasattr(curr, "_actions"):
            return curr._actions
        curr = curr.env
    return getattr(curr, "_actions", None)

def evaluate_model(model_name: str, model: PPO, env) -> None:
    dashboard = None
    try:
        print(f"[EVAL] Loading {model_name} for evaluation...")
        obs = env.reset()

        action_map = get_action_lookup(env)

        # Extract real pixel dimensions using our bulletproof formatter
        display_frame = to_display_frame(obs)
        h, w, _ = display_frame.shape

        # Initialize dashboard with correct 224x256 dimensions
        dashboard = get_dashboard(h, w)

        target_fps = 60
        frame_time = 1.0 / target_fps

        while dashboard.is_running():
            start_time = time.perf_counter()

            # Extract AI state.
            with torch.no_grad():
                # Convert the SB3 observation into a PyTorch tensor
                obs_tensor, _ = model.policy.obs_to_tensor(obs)
                
                # 1. Ask the Critic network for the V-Value (Anxiety/Confidence)
                critic_value = model.policy.predict_values(obs_tensor).item()
                
                # 2. Ask the Actor network for the probability distribution of actions
                distribution = model.policy.get_distribution(obs_tensor)
                # Extract the raw float probabilities (assumes Discrete action space)
                action_probs = distribution.distribution.probs.cpu().numpy()[0]

            # Model prediction uses the original PyTorch-ordered obs (with all 12 channels)
            ai_action, _states = model.predict(obs, deterministic=True)
            obs, rewards, dones, infos = env.step(ai_action)

            discrete_id = int(ai_action[0] if isinstance(ai_action, np.ndarray) and ai_action.ndim > 0 else ai_action)
            snes_action = action_map[discrete_id] if action_map is not None else np.zeros(12, dtype=np.int8)

            # Extract and format values for the DPG widgets
            current_frame = to_display_frame(obs)
            current_info = infos[0] if isinstance(infos, (list, tuple, np.ndarray)) else infos
            current_reward = float(rewards[0]) if isinstance(rewards, (list, tuple, np.ndarray)) else float(rewards)

            # Inject AI state.
            current_info = current_info.copy()
            current_info["critic_value"] = critic_value
            current_info["action_probs"] = action_probs

            # Safe texture and telemetry update
            dashboard.update(
                obs=current_frame,
                action=snes_action,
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
