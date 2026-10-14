import pygame
import stable_retro
import numpy as np
from pathlib import Path
import datetime
import argparse
import gzip

# Setup paths
# Navigate up from src/utils/record_custom_state.py -> utils -> src -> project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
data_dir = (PROJECT_ROOT / "data").resolve()

stable_retro.data.Integrations.add_custom_path(str(data_dir))
game_folder = data_dir / "SuperMarioKart-Snes"

# SNES Button mapping (B, Y, SELECT, START, UP, DOWN, LEFT, RIGHT, A, X, L, R)
KEY_MAP = {
    pygame.K_x: 0,      # B (Accelerate)
    pygame.K_z: 1,      # Y (Brake/Reverse)
    pygame.K_RETURN: 3, # START
    pygame.K_UP: 4,     # D-Pad
    pygame.K_DOWN: 5,
    pygame.K_LEFT: 6,
    pygame.K_RIGHT: 7,
    pygame.K_a: 8,      # A (Item)
    pygame.K_s: 10,     # L (Hop/Drift)
    pygame.K_d: 11,     # R (Hop/Drift)
}

def record_state(base_state: str):
    print(f"[SYSTEM] Booting emulator with state: {base_state}")
    
    env = stable_retro.make(
        game="SuperMarioKart-Snes",
        inttype=stable_retro.data.Integrations.CUSTOM,
        state=base_state,
        render_mode="rgb_array",
    )
    obs = env.reset()[0]

    pygame.init()
    # Retro observation is usually (224, 256, 3), we transpose for Pygame (256, 224)
    screen = pygame.display.set_mode((obs.shape[1], obs.shape[0]))
    pygame.display.set_caption(f"Playing: {base_state} | Press 'C' to Capture")

    clock = pygame.time.Clock()
    running = True

    print("\n" + "="*30)
    print("           CONTROLS")
    print("="*30)
    print("Arrows : Steer")
    print("X      : Accelerate")
    print("Z      : Brake / Reverse")
    print("A      : Use Item")
    print("S / D  : Hop / Drift (L/R)")
    print("-" * 30)
    print("C      : CAPTURE STATE TO DISK")
    print("ESC    : Quit")
    print("="*30 + "\n")

    while running:
        action = np.zeros(12, dtype=np.int8)
        
        pygame.event.pump()
        keys = pygame.key.get_pressed()

        if keys[pygame.K_ESCAPE]:
            running = False

        # If user presses 'C', save state.
        if keys[pygame.K_c]:
            timestamp = datetime.datetime.now().strftime("%H%M%S")
            state_name = f"{base_state.split('.')[0]}_Driven_{timestamp}.state"
            save_path = game_folder / state_name
            
            with gzip.open(save_path, "wb") as f:
                f.write(env.em.get_state())
                
            print(f"[SUCCESS] State captured and saved to: {state_name}")
            # Wait a moment so we don't save 60 states in one second
            pygame.time.wait(500) 

        # Map pressed keys to SNES action array
        for key, snes_idx in KEY_MAP.items():
            if keys[key]:
                action[snes_idx] = 1

        obs, reward, terminated, truncated, info = env.step(action)

        # Render to Pygame
        surf = pygame.surfarray.make_surface(np.transpose(obs, (1, 0, 2)))
        screen.blit(surf, (0, 0))
        pygame.display.flip()

        if terminated or truncated:
            env.reset()

        # Run at ~60 FPS
        clock.tick(60)

    env.close()
    pygame.quit()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Play a Super Mario Kart state and capture new states mid-drive.")
    parser.add_argument(
        "--state", 
        type=str, 
        default="MarioCircuit_B.state", 
        help="The base state file to load (must exist in data/SuperMarioKart-Snes/)"
    )
    
    args = parser.parse_args()
    
    # Ensure the file actually exists before booting the emulator
    if not (game_folder / args.state).exists():
        print(f"\n[!] ERROR: Could not find '{args.state}' in {game_folder}")
        print("Available states:")
        for state_file in game_folder.glob("*.state"):
            print(f"  - {state_file.name}")
        exit(1)
        
    record_state(base_state=args.state)