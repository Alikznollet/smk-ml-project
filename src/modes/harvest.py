"""Harvest mid-race savestates from a trained model every K checkpoints."""

from __future__ import annotations

import gzip

import questionary

from src.config import config as cfg
from src.utils import utils


def run_harvest() -> None:
    model_name = utils.choose_model()
    weights_path = utils.choose_model_weights(model_name)
    config = utils.load_config(model_name)
    states = cfg.choose_states(prompt="Select tracks to harvest mid-race starts from:")
    every_k = int(
        questionary.text(
            "Save a state every how many checkpoints?",
            default="4",
            validate=lambda t: t.isdigit() and int(t) >= 1,
        ).ask()
    )

    for state in states:
        print(f"[HARVEST] Starting {state}...", flush=True)
        env = utils.build_vectorized_env(config, render_mode="rgb_array", custom_state=state)
        try:
            model = utils.load_model(model_name, env, config, weights_path=weights_path)
            obs = env.reset()
            done = False
            seen_cps: set[int] = set()
            saved = 0
            steps = 0

            while not done and steps < 6000: # Hard cap on how many steps.
                action, _ = model.predict(obs, deterministic=True)
                obs, _rewards, dones, infos = env.step(action)
                steps += 1
                done = bool(dones[0])
                info = infos[0] if isinstance(infos[0], dict) else {}

                cp = int(info.get("current_checkpoint", 0))
                lap = int(info.get("lap", 128)) - 128
                # Only harvest during lap 0+ (past the start grid) and avoid duplicates.
                if lap >= 0 and cp > 0 and cp % every_k == 0 and cp not in seen_cps and not done:
                    seen_cps.add(cp)
                    raw_state = env.envs[0].unwrapped.em.get_state()
                    out_path = cfg.GAME_DATA_DIR / f"{state}@cp{cp:02d}.state"
                    with gzip.open(out_path, "wb") as f:
                        f.write(raw_state)
                    saved += 1

            print(f"[HARVEST] {state}: saved {saved} mid-race states.")
        finally:
            env.close()
