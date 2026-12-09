import time
import numpy as np
from stable_baselines3 import PPO
import torch
import sounddevice as sd

from src.rendering.dashboard import get_dashboard
from src.utils import utils

def load_model(model_name: str, state, weights_path: str | None = None):
    config = utils.load_config(model_name)
    env = utils.build_vectorized_env(
        config, render_mode="rgb_array", custom_state=state, free_drive=True
    )
    model = utils.load_model(model_name, env, config, weights_path=weights_path)
    return config, model, env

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

def evaluate_model(model_name: str, state_name: str, weights_path: str | None = None) -> None:
    dashboard = None    
    try:
        config, model, env = load_model(model_name, state_name, weights_path=weights_path)

        print(f"[EVAL] Loading {model_name} for evaluation...")
        obs = env.reset()

        action_map = get_action_lookup(env)

        # Extract real pixel dimensions using our bulletproof formatter
        try:
            # If using a standard single environment
            display_frame = env.unwrapped.get_screen()
        except AttributeError:
            # If using a Vectorized environment (make_vec_env)
            display_frame = env.envs[0].unwrapped.get_screen()
        h, w, _ = display_frame.shape

        # Initialize dashboard with correct 224x256 dimensions
        dashboard = get_dashboard(h, w)

        target_fps = 60
        frame_time = 1.0 / target_fps

        try:
            audio_stream = sd.OutputStream(samplerate=32000, channels=2, dtype='int16')
            audio_stream.start()
        except Exception as e:
            print(f"[Warning] Could not connect to audio device. Running silently. ({e})")
            audio_stream = None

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
            try:
                # If using a standard single environment
                current_frame = env.unwrapped.get_screen()
            except AttributeError:
                # If using a Vectorized environment (make_vec_env)
                current_frame = env.envs[0].unwrapped.get_screen()
            
            current_info = infos[0] if isinstance(infos, (list, tuple, np.ndarray)) else infos
            current_reward = float(rewards[0]) if isinstance(rewards, (list, tuple, np.ndarray)) else float(rewards)

            # Inject AI state.
            current_info = current_info.copy()
            current_info["critic_value"] = critic_value
            current_info["action_probs"] = action_probs
            base_env = env.envs[0].unwrapped if hasattr(env, "envs") else env.unwrapped
            current_info["ram"] = base_env.get_ram()
            # If the loaded model uses RamBEVObservationWrapper, show its exact CNN input
            curr = env.envs[0] if hasattr(env, "envs") else env
            while curr is not None:
                bev_obj = curr.__dict__.get("bev")
                if bev_obj is not None and bev_obj.last_grid is not None:
                    current_info["bev_grid"] = bev_obj.last_grid
                    current_info["bev_vel"] = bev_obj.last_vel
                    current_info["bev"] = bev_obj
                    break
                curr = curr.__dict__.get("env")

            frames_to_render = current_info.get("skipped_frames", [current_frame])
            audio_to_play = current_info.get("skipped_audio", [])
            if not audio_to_play:
                try:
                    audio_to_play = [env.unwrapped.em.get_audio()]
                except AttributeError:
                    pass

            # If there have been frames skipped this will correctly render them.
            for i, frame in enumerate(frames_to_render):
                # For all skipped frames we need to restart the counter.
                if i > 0:
                    start_time = time.perf_counter()

                # Safe texture and telemetry update
                current_info["audio_chunk"] = audio_to_play[i]
                current_info["skip_frame_idx"] = i
                dashboard.update(
                    obs=frame,
                    action=snes_action,
                    info=current_info,
                    reward=current_reward
                )

                if audio_stream is not None and i < len(audio_to_play):
                # The audio buffer naturally locks the loop to 60 FPS
                    audio_stream.write(audio_to_play[i])
                else:
                    # If audio failed or is missing, use manual sleep to prevent fast-forwarding
                    elapsed = time.perf_counter() - start_time
                    time_to_sleep = frame_time - elapsed
                    if time_to_sleep > 0:
                        time.sleep(time_to_sleep)

            is_done = dones[0] if isinstance(dones, (list, tuple, np.ndarray)) else dones
            if is_done:
                print("Episode finished. Resetting...")

    except KeyboardInterrupt:
        print("\n[SYSTEM] Run interrupted by user. Cleaning up...")
    finally:
        env.close()
        if dashboard is not None:
            dashboard.close()
        print("[SYSTEM] Environment closed.")
