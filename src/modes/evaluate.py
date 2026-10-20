import time
from stable_baselines3 import PPO
from src.rendering.dashboard import TelemetryDashboard, get_dashboard
from src.rendering.widgets import Dock, GameScreenWidget

def evaluate_model(model_name: str, model: PPO, env) -> None:
    try:
        print(f"[EVAL] Loading {model_name} for evaluation...")
        obs, info = env.reset()
        h, w, _ = obs.shape

        # Create dashboard
        dashboard = get_dashboard(h, w)

        target_fps = 60
        frame_time = 1.0 / target_fps
        
        while dashboard.is_running():
            start_time = time.perf_counter() 
            
            # The AI looks at the observation and predicts the best button to press
            ai_action, _states = model.predict(obs, deterministic=True)
            obs, rewards, dones, infos = env.step(ai_action)

            current_obs = obs[0] if obs.ndim == 4 else obs
            current_action = ai_action[0] if ai_action.ndim > 1 else ai_action

            dashboard.update(
                obs=current_obs,
                action=current_action,
                info=infos[0],
                reward=float(rewards[0])
            )
            
            if dones[0]:
                print("Episode finished. Resetting...")
                # Without break here the game will go until closed.

            elapsed = time.perf_counter() - start_time
            time_to_sleep = frame_time - elapsed
            if time_to_sleep > 0:
                time.sleep(time_to_sleep)

    except KeyboardInterrupt:
        print("\n[SYSTEM] Run interrupted by user. Cleaning up...")
    finally:
        env.close()
        dashboard.close()
        print("[SYSTEM] Environment closed.")
