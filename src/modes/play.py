import stable_retro
import pygame
import numpy as np
import questionary
import gzip
from pathlib import Path

from src.config import config as cfg

NUM_BUTTONS = 12
BUTTON_INDEX = {
    "B": 0, "Y": 1, "SELECT": 2, "START": 3,
    "UP": 4, "DOWN": 5, "LEFT": 6, "RIGHT": 7,
    "A": 8, "X": 9, "L": 10, "R": 11,
}

# One keymap per player. SNES button name -> pygame key.
KEYMAPS = [
    {   # Player 1: arrows + right-hand keys
        "UP": pygame.K_w, "DOWN": pygame.K_s,
        "LEFT": pygame.K_a, "RIGHT": pygame.K_d,
        "B": pygame.K_c,        # Gas
        "Y": pygame.K_x,        # Brake
        "A": pygame.K_e,        # Use item
        "R": pygame.K_v,        # Hop / drift
        "START": pygame.K_RETURN,
    },
    {   # Player 2: WASD + left-hand keys
        "UP": pygame.K_i, "DOWN": pygame.K_k,
        "LEFT": pygame.K_j, "RIGHT": pygame.K_l,
        "B": pygame.K_PERIOD,        # Gas
        "Y": pygame.K_COMMA,        # Brake
        "A": pygame.K_o,        # Use item
        "R": pygame.K_t,        # Hop / drift
        "START": pygame.K_q,
    },
]

SAVE_STATE_KEY = pygame.K_F5  # moved off 'S' since WASD now belongs to player 2


def build_action(keys, num_players: int) -> np.ndarray:
    action = np.zeros(NUM_BUTTONS * num_players, dtype=np.int8)
    for player in range(num_players):
        offset = player * NUM_BUTTONS
        for button, key in KEYMAPS[player].items():
            if keys[key]:
                action[offset + BUTTON_INDEX[button]] = 1
    return action


def play_manual(num_players: int = 2):
    data_dir = (cfg.BASE_DIR.parent / "data").resolve()
    stable_retro.data.Integrations.add_custom_path(str(data_dir))

    env = stable_retro.make(
        game="SuperMarioKart-Snes",
        inttype=stable_retro.data.Integrations.CUSTOM,
        state=stable_retro.State.NONE,
        render_mode="rgb_array",
        players=num_players,
    )

    obs, info = env.reset()

    pygame.init()
    screen = pygame.display.set_mode((obs.shape[1] * 2, obs.shape[0] * 2), pygame.RESIZABLE)
    pygame.display.set_caption("Manual Debug Mode")
    clock = pygame.time.Clock()

    running = True
    while running:
        action = build_action(pygame.key.get_pressed(), num_players)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == SAVE_STATE_KEY:
                state_data = env.em.get_state()

                file_name = (questionary.text(
                    "Enter a name for the new state (e.g. BowsersCastle1):",
                ).ask()).strip()
                if not file_name.endswith(".state"):
                    file_name += ".state"

                file_path: Path = cfg.BASE_DIR.parent / "data" / "SuperMarioKart-Snes" / file_name
                override = True
                if file_path.exists():
                    override = questionary.select(
                        "Do you want to override the existing state?",
                        choices=[
                            questionary.Choice(title="Yes", value=True),
                            questionary.Choice(title="No", value=False),
                        ],
                    ).ask()

                if override:
                    with gzip.open(file_path, "wb") as f:
                        f.write(state_data)
                    print(f"[SUCCESS] Saved state to {file_path}!")

        obs, reward, terminated, truncated, info = env.step(action)

        surface = pygame.surfarray.make_surface(np.transpose(obs, (1, 0, 2)))

        win_w, win_h = screen.get_size()
        scale = min(win_w / obs.shape[1], win_h / obs.shape[0])
        new_w, new_h = int(obs.shape[1] * scale), int(obs.shape[0] * scale)

        surface = pygame.transform.scale(surface, (new_w, new_h))
        screen.fill((0, 0, 0))
        screen.blit(surface, ((win_w - new_w) // 2, (win_h - new_h) // 2))
        pygame.display.flip()

        speed = info.get("kart1_speed", 0)
        surface_val = info.get("surface", 0)
        lap = info.get("lap", 0)
        current_checkpoint = info.get("current_checkpoint", 0)
        total_checkpoints = info.get("totalCheckpoints", 0)
        print(f"Speed: {speed} | Surface: {surface_val} | Lap: {lap} | Checkpoint: {current_checkpoint} | Total Checkpoints: {total_checkpoints}", end="\r")

        clock.tick(60)

    env.close()
    pygame.quit()
