import pygame
import time
import numpy as np
from stable_baselines3 import PPO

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
