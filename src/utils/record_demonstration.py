import sys
import pygame
import numpy as np
from pathlib import Path
import datetime
import questionary
import stable_retro
import gymnasium as gym

from src.utils import utils

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
demo_dir = (PROJECT_ROOT / "demonstrations").resolve()
data_dir = (PROJECT_ROOT / "data").resolve()
demo_dir.mkdir(exist_ok=True)

# 1. Map Pygame keys to their physical SNES string names
PYGAME_TO_SNES = {
    pygame.K_x: "B",           # Accelerate
    pygame.K_z: "Y",           # Brake / Reverse
    pygame.K_RETURN: "START",
    pygame.K_UP: "UP",
    pygame.K_DOWN: "DOWN",
    pygame.K_LEFT: "LEFT",
    pygame.K_RIGHT: "RIGHT",
    pygame.K_a: "A",           # Item
    pygame.K_s: "L",           # Hop/Drift Left
    pygame.K_d: "R",           # Hop/Drift Right
}

# The standard SNES array layout defined in your Action Wrappers
SNES_BUTTONS = ["B", "Y", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A", "X", "L", "R"]

def record_demo():
    print("="*50)
    print("       DEMONSTRATION RECORDER (TEACHER -> STUDENT)")
    print("="*50)
    
    print("\n[STEP 1] Select the 'Student/Learnee' model.")
    student_name = utils.choose_model()
    student_config = utils.load_config(student_name)

    stable_retro.data.Integrations.add_custom_path(str(data_dir))
    
    default_state = student_config.history[-1]["state"]
    print(f"\n[STEP 1.5] Select Starting State")
    print(f"The Student model is currently training on: {default_state}")
    
    change_state = questionary.confirm("Do you want to choose a different track/state for this demonstration?").ask()
    
    if change_state:
        available_states = stable_retro.data.list_states(
            "SuperMarioKart-Snes",
            inttype=stable_retro.data.Integrations.CUSTOM,
        )
        new_state = questionary.select(
            "Choose the starting state for this recording:",
            choices=available_states
        ).ask()
        
        student_config.history[-1]["state"] = new_state
        print(f"[SYSTEM] State temporarily overridden to {new_state}.")

    driver_choice = questionary.select( 
        "\n[STEP 2] Who will be driving the kart?",
        choices=[
            "Human (Keyboard)", 
            "A different Expert AI (Teacher drives for the Student)"
        ]
    ).ask()

    # --- THE ULTIMATE ANTI-RESET OVERRIDE ---
    # Monkey-patch the config object to forcefully wrap whatever environment it outputs.
    # This guarantees the Vectorizer NEVER sees a death signal, no matter what config.py does.
    original_get_env = student_config.get_environment
    
    class ForceNoResetWrapper(gym.Wrapper):
        """Intercepts all death conditions so the environment never auto-resets while recording."""
        def step(self, action):
            obs, reward, term, trunc, info = self.env.step(action)
            return obs, reward, False, False, info

    def unbreakable_get_env(*args, **kwargs):
        env = original_get_env(*args, **kwargs)
        return ForceNoResetWrapper(env)
        
    student_config.get_environment = unbreakable_get_env
    # ---------------------------------------------

    # Build the environment
    print(f"\n[SYSTEM] Building environment based on {student_name}'s config.json...")
    env = utils.build_vectorized_env(student_config, num_envs=1, render_mode="rgb_array")
    
    # We ask the environment to give us the list of 12-dim arrays it currently allows.
    try:
        valid_actions = env.get_attr('_actions')[0]
    except AttributeError:
        print("[!] ERROR: Could not extract '_actions' from your wrapper. Make sure your Action Wrapper defines self._actions.")
        sys.exit(1)
    
    driver_model = None
    driver_tag = "human"
        
    if "Expert AI" in driver_choice:
        print("\n[STEP 3] Select the 'Teacher/Expert' model to do the driving.")
        teacher_name = utils.choose_model()
        teacher_config = utils.load_config(teacher_name)
        
        print(f"[SYSTEM] Injecting {teacher_name}'s brain into {student_name}'s environment...")
        try:
            driver_model = utils.load_model(teacher_name, env, teacher_config)
            driver_tag = f"expert_{teacher_name}_for_{student_name}"
        except ValueError as e:
            print(f"\n[!] CRITICAL ERROR: Architecture Mismatch!")
            print(f"The Expert model cannot drive in the Student's environment.")
            sys.exit(1)

    obs = env.reset()

    pygame.init()
    frame = env.render() 
    
    # Query your OS for the monitor's native resolution
    display_info = pygame.display.Info()
    screen_w, screen_h = display_info.current_w, display_info.current_h
    
    # Launch in true Fullscreen
    screen = pygame.display.set_mode((screen_w, screen_h), pygame.FULLSCREEN)
    pygame.display.set_caption(f"Recording Demo ({driver_tag}) | ESC to Save & Quit")
    clock = pygame.time.Clock()

    # Calculate target dimensions while perfectly keeping the aspect ratio
    frame_h, frame_w, _ = frame.shape
    aspect_ratio = frame_w / frame_h
    
    target_h = screen_h
    target_w = int(target_h * aspect_ratio)
    
    # If dealing with an ultrawide monitor, cap by width instead
    if target_w > screen_w:
        target_w = screen_w
        target_h = int(target_w / aspect_ratio)
        
    # Calculate offset to center the game on the screen (black bars)
    offset_x = (screen_w - target_w) // 2
    offset_y = (screen_h - target_h) // 2

    obs_images, obs_rams, actions = [], [], []
    next_images, next_rams, dones = [], [], []

    running = True
    print(f"\n[SYSTEM] Recording started! Driver: {driver_tag}")
    print("Press ESC at any time to save the demonstration and quit.")

    while running:
        pygame.event.pump()
        keys = pygame.key.get_pressed()

        if keys[pygame.K_ESCAPE]:
            break

        # Determine Action
        if driver_model is not None:
            action, _ = driver_model.predict(obs, deterministic=True)
        else:
            # THE AUTOMATED HUMAN SNAPPER
            human_intent = np.zeros(12, dtype=np.int8)
            for key, btn_name in PYGAME_TO_SNES.items():
                if keys[key]:
                    human_intent[SNES_BUTTONS.index(btn_name)] = 1
                    
            best_match_idx = 0
            min_diff = float('inf')
            
            for idx, valid_action in enumerate(valid_actions):
                diff = np.sum(np.abs(valid_action - human_intent))
                if diff < min_diff:
                    min_diff = diff
                    best_match_idx = idx
                    
            action = np.array([best_match_idx])

        next_obs, reward, done, infos = env.step(action)

        actual_next_image = next_obs["image"][0]
        actual_next_ram = next_obs["ram"][0]
        
        if done[0] and "terminal_observation" in infos[0]:
            actual_next_image = infos[0]["terminal_observation"]["image"]
            actual_next_ram = infos[0]["terminal_observation"]["ram"]

        obs_images.append(obs["image"][0])
        obs_rams.append(obs["ram"][0])
        actions.append(action[0])
        next_images.append(actual_next_image)
        next_rams.append(actual_next_ram)
        dones.append(done[0])

        obs = next_obs

        # Render full-color video for the user
        frame = env.render() 
        surf = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
        
        # Scale up to our calculated aspect-ratio-safe dimensions
        surf = pygame.transform.scale(surf, (target_w, target_h))
        
        # Fill background with black (for the borders) and draw the game in the center
        screen.fill((0, 0, 0))
        screen.blit(surf, (offset_x, offset_y))
        pygame.display.flip()

        clock.tick(60)

    env.close()
    pygame.quit()

    # Save to disk
    if len(actions) > 0:
        driver_tag = "human" if "Human" in driver_choice else f"expert_{teacher_name}"
        filename = demo_dir / f"demo_{driver_tag}_{datetime.datetime.now().strftime('%H%M%S')}.npz"

        print(f"\n[SYSTEM] Compressing and saving {len(actions)} frames...")
        print("         This can take a few minutes for long recordings. Please wait...")
        
        np.savez_compressed(
            filename, 
            obs_images=np.array(obs_images, dtype=np.uint8), 
            obs_rams=np.array(obs_rams, dtype=np.uint8),
            acts=np.array(actions, dtype=np.int8),
            next_images=np.array(next_images, dtype=np.uint8), 
            next_rams=np.array(next_rams, dtype=np.uint8),
            dones=np.array(dones, dtype=bool)
        )
        print(f"[SUCCESS] Saved data to {filename.name}")
        
    # Force the Python process to safely terminate and return your terminal prompt
    sys.exit(0)

if __name__ == "__main__":
    record_demo()