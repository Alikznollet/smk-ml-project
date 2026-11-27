import dataclasses
import gc
from pathlib import Path

import imitation.util.util as imit_util
import numpy as np
import questionary
import torch
from imitation.algorithms import bc
from imitation.data import rollout
from stable_baselines3 import PPO
from tqdm import tqdm

from src.config import config as cfg
from src.utils import utils


# Patch imitation's safe_to_tensor to avoid CPU/GPU mismatch crashes.
def _patched_safe_to_tensor(array, **kwargs):
    if isinstance(array, torch.Tensor):
        return array.to(**kwargs)
    return torch.as_tensor(array, **kwargs)


imit_util.safe_to_tensor = _patched_safe_to_tensor


def _choose_teacher_weights(teacher_name: str) -> Path:
    """Let the user pick model.zip, best_heldout_model.zip, best_model.zip, or a checkpoint."""
    model_dir = cfg.MODELS_DIR / teacher_name
    candidates: list[tuple[str, Path]] = []

    for label, fname in [
        ("best_heldout_model.zip (best generalization)", "best_heldout_model.zip"),
        ("best_model.zip (best train eval)", "best_model.zip"),
        ("model.zip (final weights)", "model.zip"),
    ]:
        p = model_dir / fname
        if p.exists():
            candidates.append((label, p))

    ckpt_dir = model_dir / "checkpoints"
    if ckpt_dir.exists():
        for p in sorted(ckpt_dir.glob("model_*_steps.zip")):
            candidates.append((f"checkpoint: {p.name}", p))

    if len(candidates) == 1:
        return candidates[0][1]

    return questionary.select(
        "Which teacher weights file should generate demonstrations?",
        choices=[questionary.Choice(title=lbl, value=path) for lbl, path in candidates],
    ).ask()


def map_teacher_actions(teacher_acts: np.ndarray, teacher_actions_list: list, student_actions_list: list) -> np.ndarray:
    """Dynamically routes actions by matching the underlying 12-dim button arrays."""
    print(f"[SYSTEM] Building dynamic action map ({len(teacher_actions_list)} Teacher -> {len(student_actions_list)} Student)...")
    lookup = np.zeros(len(teacher_actions_list), dtype=teacher_acts.dtype)

    for t_idx, t_act in enumerate(teacher_actions_list):
        match_idx = next(
            (s_idx for s_idx, s_act in enumerate(student_actions_list) if np.array_equal(t_act, s_act)),
            None,
        )
        if match_idx is None:
            raise ValueError(
                f"Teacher action {t_act} is missing from the Student's action space! "
                "The student action space must be a superset of the teacher space."
            )
        lookup[t_idx] = match_idx

    return lookup[teacher_acts]


def _filter_trajectories(trajectories: list, min_progress: float) -> list:
    """Keep only high-progress teacher episodes so BC doesn't clone crashes."""
    if min_progress <= 0.0 or not trajectories:
        return trajectories

    good = []
    scored = []
    for traj in trajectories:
        last_info = traj.infos[-1] if (traj.infos is not None and len(traj.infos) > 0) else {}
        prog = float(last_info.get("progress_laps", 0.0)) if isinstance(last_info, dict) else 0.0
        scored.append((prog, traj))
        if prog >= min_progress:
            good.append(traj)

    if good:
        print(f"[SYSTEM] Filtered demonstrations: kept {len(good)}/{len(trajectories)} episodes with progress >= {min_progress:.2f} laps.")
        return good

    # Fallback: keep top 50% if none hit the threshold
    scored.sort(key=lambda pair: pair[0], reverse=True)
    keep_n = max(1, len(scored) // 2)
    print(f"[WARNING] No episodes reached {min_progress:.2f} laps; keeping top {keep_n}/{len(scored)} instead.")
    return [t for _, t in scored[:keep_n]]


def run_imitation_learning(num_envs: int):
    # ------------------------------------------------------------------
    # 1. TEACHER PHASE (build teacher_env -> collect -> CLOSE teacher_env)
    # ------------------------------------------------------------------
    print("\n[SYSTEM] --- Select the TEACHER ---")
    teacher_name = utils.choose_model()
    teacher_config = utils.load_config(teacher_name)
    teacher_weights = _choose_teacher_weights(teacher_name)

    teacher_use_bank = questionary.confirm(
        "Sample teacher demonstrations from the harvested start bank (@cp) too?",
        default=True,
    ).ask()

    total_episodes = int(
        questionary.text(
            "How many teacher episodes to gather?",
            default="80",
            validate=lambda t: t.isdigit() and int(t) >= 1,
        ).ask()
    )
    min_progress = float(
        questionary.text(
            "Minimum progress (in laps) to keep an episode (0.0 = keep all):",
            default="0.5",
        ).ask()
    )
    bc_epochs = int(
        questionary.text(
            "How many Behavioral Cloning (BC) epochs?",
            default="10",
            validate=lambda t: t.isdigit() and int(t) >= 1,
        ).ask()
    )

    teacher_env = utils.build_vectorized_env(
        config=teacher_config, num_envs=num_envs, use_start_bank=teacher_use_bank
    )
    teacher_obs_space = teacher_env.observation_space
    teacher_actions_list = teacher_env.get_attr("_actions")[0]

    hp_teacher = cfg.resolve_hyperparams(teacher_config.hyperparams, num_envs)
    hp_teacher.pop("policy_kwargs", None)
    teacher_model = PPO.load(teacher_weights, env=teacher_env, **hp_teacher)

    def deterministic_expert(obs, state=None, episode_start=None, **kwargs):
        return teacher_model.predict(obs, state=state, episode_start=episode_start, deterministic=True)

    # Fewer, larger chunks avoid constant VecEnv resets while keeping RAM low.
    episodes_per_chunk = max(num_envs, 10)
    n_chunks = max(1, (total_episodes + episodes_per_chunk - 1) // episodes_per_chunk)
    all_trajectories = []

    print(f"\n[SYSTEM] Gathering ~{n_chunks * episodes_per_chunk} expert episodes from {teacher_weights.name}...")
    for _ in tqdm(range(n_chunks), desc="Gathering Expert Data", unit="chunk"):
        trajs = rollout.rollout(
            deterministic_expert,
            teacher_env,
            rollout.make_sample_until(min_timesteps=None, min_episodes=episodes_per_chunk),
            rng=np.random.default_rng(),
            unwrap=False,
            exclude_infos=False,
        )
        all_trajectories.extend(trajs)

    # Free ALL teacher processes & weights BEFORE spawning the student VecEnv!
    teacher_env.close()
    del teacher_env, teacher_model
    gc.collect()

    kept_trajectories = _filter_trajectories(all_trajectories, min_progress)
    flat_transitions = rollout.flatten_trajectories(kept_trajectories)
    del all_trajectories, kept_trajectories
    gc.collect()
    print(f"[SYSTEM] Total filtered transitions ready for BC: {len(flat_transitions):,}")

    # ------------------------------------------------------------------
    # 2. STUDENT PHASE (clone teacher config -> build student env -> BC)
    # ------------------------------------------------------------------
    print("\n[SYSTEM] --- Configure the STUDENT ---")
    print("[TIP] Clone the teacher and change only Action wrapper (simple_drift), Hyperparams (RAM Fine-Tune), and Tracks.")
    config = cfg.ExperimentConfig.clone_from(teacher_config)

    student_use_bank = questionary.confirm(
        "Include harvested mid-race start bank states (@cp) for student PPO training?",
        default=True,
    ).ask()
    model_name = (questionary.text("What do you want to call the NEW student model?").ask()).strip()

    env = utils.build_vectorized_env(config=config, num_envs=num_envs, use_start_bank=student_use_bank)

    if env.observation_space != teacher_obs_space:
        env.close()
        raise ValueError(
            f"Observation space mismatch: teacher={teacher_obs_space}, student={env.observation_space}. "
            "Keep the same observation wrapper & framestack for BC."
        )

    policy_type = utils.policy_for(env.observation_space)
    optimal_device = "cpu" if policy_type == "MlpPolicy" else "auto"
    hp_student = cfg.resolve_hyperparams(config.hyperparams, num_envs)
    model = PPO(policy=policy_type, env=env, device=optimal_device, verbose=1, **hp_student)

    student_actions_list = env.get_attr("_actions")[0]
    mapped_acts = map_teacher_actions(
        teacher_acts=flat_transitions.acts,
        teacher_actions_list=teacher_actions_list,
        student_actions_list=student_actions_list,
    )
    mapped_transitions = dataclasses.replace(flat_transitions, acts=mapped_acts)
    del flat_transitions
    gc.collect()

    print(f"[SYSTEM] Training student policy via BC for {bc_epochs} epochs...")
    bc_trainer = bc.BC(
        observation_space=env.observation_space,
        action_space=env.action_space,
        demonstrations=mapped_transitions,
        policy=model.policy,
        rng=np.random.default_rng(),
        device=model.device,
    )
    bc_trainer.train(n_epochs=bc_epochs)

    # Soften BC logits so newly added actions aren't dead under PPO
    if len(student_actions_list) > len(teacher_actions_list):
        temperature = 3.0
        with torch.no_grad():
            model.policy.action_net.weight.div_(temperature)
            model.policy.action_net.bias.div_(temperature)
        print(f"[SYSTEM] Applied temperature softening (/{temperature}) to action_net for action-space expansion.")

    # Save a backup of the pure BC policy before PPO fine-tuning starts.
    bc_backup_dir = cfg.MODELS_DIR / model_name
    bc_backup_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(bc_backup_dir / "bc_pretrained"))
    print(f"[SYSTEM] Saved BC baseline backup to {bc_backup_dir / 'bc_pretrained.zip'}")

    del bc_trainer, mapped_transitions
    gc.collect()

    return model_name, model, config, env
