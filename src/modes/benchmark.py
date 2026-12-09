"""Headless deterministic benchmarking across tracks and checkpoints."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import questionary
from rich.console import Console
from rich.table import Table
from stable_baselines3 import PPO

from src.config import config as cfg
from src.utils import utils


def _checkpoint_steps(path: Path) -> int:
    match = re.search(r"(\d+)_steps\.zip$", path.name)
    return int(match.group(1)) if match else 0


def _run_model_on_states(model: PPO, config: cfg.ExperimentConfig, states: list[str]) -> list[dict]:
    """Run one deterministic episode per state in parallel using SubprocVecEnv."""
    env = utils.build_vectorized_env(config, custom_state=states)
    try:
        obs = env.reset()
        n = len(states)
        done_flags = [False] * n
        step_counts = [0] * n
        results: list[dict | None] = [None] * n

        finish_lap = float(config.termination_wrapper[1].get("finish_lap", 5))
        while not all(done_flags):
            actions, _ = model.predict(obs, deterministic=True)
            obs, _rewards, dones, infos = env.step(actions)
            for i in range(n):
                if done_flags[i]:
                    continue
                step_counts[i] += 1
                if dones[i]:
                    done_flags[i] = True
                    info = infos[i] if isinstance(infos[i], dict) else {}
                    reason = info.get("termination_reason") or "unknown"
                    results[i] = {
                        "state": states[i],
                        "progress_laps": min(float(info.get("progress_laps", 0.0)), finish_lap),
                        "finished": reason == "race_finished",
                        "frames": step_counts[i] * config.n_frameskip,
                        "reason": reason,
                    }
        return [r for r in results if r is not None]
    finally:
        env.close()


def _print_single_table(console: Console, title: str, rows: list[dict], train_set: set[str]) -> None:
    table = Table(title=title, show_header=True, header_style="bold magenta")
    table.add_column("Track", style="cyan")
    table.add_column("Split", style="dim")
    table.add_column("Progress (laps)", justify="right", style="green")
    table.add_column("Finished", justify="center")
    table.add_column("Frames", justify="right")
    table.add_column("Reason", style="yellow")

    for r in rows:
        split = "train" if r["state"] in train_set else "held-out"
        table.add_row(
            r["state"],
            split,
            f"{r['progress_laps']:.2f}",
            "YES" if r["finished"] else "no",
            f"{r['frames']:,}",
            r["reason"],
        )

    mean_prog = float(np.mean([r["progress_laps"] for r in rows])) if rows else 0.0
    table.add_section()
    table.add_row("MEAN", "", f"{mean_prog:.2f}", "", "", "")
    console.print(table)


def run_benchmark() -> None:
    console = Console()
    model_name = utils.choose_model()
    config = utils.load_config(model_name)
    model_dir = cfg.MODELS_DIR / model_name

    train_states = config.get_states()
    eval_states = config.get_eval_states()
    default_states = list(dict.fromkeys(train_states + eval_states))

    scope = questionary.select(
        "Which tracks do you want to benchmark?",
        choices=[
            questionary.Choice(f"Configured train + eval tracks ({len(default_states)})", value="configured"),
            questionary.Choice("Custom track selection", value="custom"),
        ],
    ).ask()
    if scope is None:
        return
    states = default_states if scope == "configured" else cfg.choose_states(prompt="Select tracks to benchmark:")

    ckpt_dir = model_dir / "checkpoints"
    ckpts = sorted(ckpt_dir.glob("model_*_steps.zip"), key=_checkpoint_steps) if ckpt_dir.exists() else []

    mode = "latest"
    if ckpts:
        mode = questionary.select(
            "Benchmark scope:",
            choices=[
                questionary.Choice("Latest / best model only", value="latest"),
                questionary.Choice(f"All checkpoints ({len(ckpts)}) — generalization curve", value="checkpoints"),
            ],
        ).ask()
        if mode is None:
            return

    train_set = set(train_states)

    if mode == "latest":
        weights_path = utils.choose_model_weights(model_name)
        dummy_env = utils.build_vectorized_env(config, custom_state=states[0])
        try:
            model = utils.load_model(model_name, dummy_env, config, weights_path=weights_path)
        finally:
            dummy_env.close()
        rows = _run_model_on_states(model, config, states)
        _print_single_table(console, f"Benchmark: {model_name} ({weights_path.name})", rows, train_set)
        return

    # Generalization curve across checkpoints
    curve_table = Table(title=f"Generalization Curve: {model_name}", show_header=True, header_style="bold magenta")
    curve_table.add_column("Steps", justify="right", style="cyan")
    for s in states:
        label = f"{s}*" if s not in train_set else s
        curve_table.add_column(label, justify="right")
    curve_table.add_column("Train Mean", justify="right", style="green")
    curve_table.add_column("Held-out Mean", justify="right", style="yellow")

    for ckpt in ckpts:
        steps = _checkpoint_steps(ckpt)
        model = PPO.load(ckpt)
        rows = _run_model_on_states(model, config, states)
        by_state = {r["state"]: r["progress_laps"] for r in rows}

        train_vals = [by_state[s] for s in states if s in train_set]
        held_vals = [by_state[s] for s in states if s not in train_set]

        curve_table.add_row(
            f"{steps:,}",
            *[f"{by_state[s]:.2f}" for s in states],
            f"{np.mean(train_vals):.2f}" if train_vals else "-",
            f"{np.mean(held_vals):.2f}" if held_vals else "-",
        )

    console.print(curve_table)
