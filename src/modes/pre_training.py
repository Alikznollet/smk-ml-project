import gc
import dataclasses
import torch
import numpy as np
import questionary
from stable_baselines3 import PPO
from imitation.algorithms import bc
from imitation.data import rollout
from tqdm import tqdm
from src.config import config as cfg
from src.utils import utils
import imitation.util.util as imit_util

# sometimes 'safe_to_tensor' is buggy and causes a crash due to:
# 1 model being loaded on CPU and the other on GPU. --> function overrides that.
def _patched_safe_to_tensor(array, **kwargs):
    if isinstance(array, torch.Tensor):
        return array.to(**kwargs)
    return torch.as_tensor(array, **kwargs)

# Overwrite the buggy library function globally
imit_util.safe_to_tensor = _patched_safe_to_tensor

# need to translate the teachers wrapper to the student wrapper, since the student may have a different action space than the teacher.
# note: important that the student has AT LEAST the same action space as the teacher, otherwise the mapping will fail. The student can have more actions than the teacher, but not less.
def map_teacher_actions(teacher_acts: np.ndarray, teacher_actions_list: list, student_actions_list: list) -> np.ndarray:
    """
    Dynamically routes actions by matching the underlying 12-dim button arrays.
    Works for ANY combination of action spaces.
    """
    print(f"[SYSTEM] Building dynamic action map ({len(teacher_actions_list)} Teacher Acts -> {len(student_actions_list)} Student Acts)...")
    
    lookup = np.zeros(len(teacher_actions_list), dtype=teacher_acts.dtype)
    
    for t_idx, t_act in enumerate(teacher_actions_list):
        # Find the matching 12-dim array in the student's action list
        match_idx = next(
            (s_idx for s_idx, s_act in enumerate(student_actions_list) if np.array_equal(t_act, s_act)), 
            None
        )
        
        if match_idx is None:
            raise ValueError(
                f"CRITICAL ERROR: Teacher action {t_act} is missing from the Student's action space! "
                "The student space must be a superset of the teacher space."
            )
            
        lookup[t_idx] = match_idx
        
    print(f"[SYSTEM] Mapping successful. Translating {len(teacher_acts)} rollout transitions...")
    
    # Instantly route all millions of frames using NumPy advanced indexing
    return lookup[teacher_acts]

def run_imitation_learning(num_envs: int):
    print("\n[SYSTEM] --- Select the TEACHER ---")
    teacher_name = utils.choose_model()
    teacher_config = utils.load_config(teacher_name)
    # Build the environment directly using the loaded config
    teacher_env = utils.build_vectorized_env(config=teacher_config, num_envs=num_envs)
    teacher_model = utils.load_model(teacher_name, teacher_env, teacher_config)

    print("\n[SYSTEM] --- Configure the STUDENT ---")
    model_name = (questionary.text("What do you want to call the NEW student model?").ask()).strip()
    config = cfg.ExperimentConfig.build()
    config.set_reward_and_state()
    env = utils.build_vectorized_env(config=config, num_envs=num_envs)
    
    policy_type = utils.policy_for(env.observation_space)
    optimal_device = "cpu" if policy_type == "MlpPolicy" else "auto"
    hp = cfg.resolve_hyperparams(config.hyperparams, num_envs)
    model = PPO(policy=policy_type, env=env, device=optimal_device, verbose=1, **hp)

    chunks = 40 # note: linearly scales with time.
    episodes_per_chunk = 1 # if increased uses kwadratic memory.
    epochs = 10 # We will train for 10 epochs over the FULL dataset

    print(f"\n[SYSTEM] Simulating expert to gather data ({chunks} episodes total)...")

    # force the teacher to act deterministically for consistent expert behavior
    def deterministic_expert(obs, state=None, episode_start=None, **kwargs):
        # Pass the extra arguments through and ensure we return both action and state
        action, state_out = teacher_model.predict(
            obs, 
            state=state, 
            episode_start=episode_start, 
            deterministic=True
        )
        return action, state_out
    
    all_transitions = []

    for i in tqdm(range(chunks), desc="Gathering Expert Data", unit="chunk"):
        
        # Collect trajectories
        transitions = rollout.rollout(
            deterministic_expert,
            teacher_env,
            rollout.make_sample_until(min_timesteps=None, min_episodes=episodes_per_chunk),
            rng=np.random.default_rng(),
            unwrap=False 
        )
        
        # Accumulate the data instead of overwriting it
        all_transitions.extend(transitions)
        
        # Free up the temporary rollout variables
        del transitions
        gc.collect()

    # Flatten the list of trajectories into a single dataset of transitions
    flat_transitions = rollout.flatten_trajectories(all_transitions)
    print(f"\n[SYSTEM] Total transitions gathered: {len(flat_transitions)}")


    # Translate the teacher's actions into the student's action space
    teacher_actions_list = teacher_env.get_attr('_actions')[0]
    student_actions_list = env.get_attr('_actions')[0]
    mapped_acts = map_teacher_actions(
        teacher_acts=flat_transitions.acts, 
        teacher_actions_list=teacher_actions_list,
        student_actions_list=student_actions_list
    )
    
    # Create a new Transitions dataclass with the properly routed actions
    mapped_transitions = dataclasses.replace(flat_transitions, acts=mapped_acts)

    print("[SYSTEM] Training student on the complete dataset...")
    
    # Instantiate the trainer ONCE outside the loop
    bc_trainer = bc.BC(
        observation_space=env.observation_space,
        action_space=env.action_space,
        demonstrations=mapped_transitions,
        policy=model.policy, 
        rng=np.random.default_rng(),
        device=model.device,
    )
    
    # Train once on the full, shuffled dataset
    bc_trainer.train(n_epochs=epochs)

    print("\n[SYSTEM] Imitation Learning complete. Cleaning up RAM...")
    
    # Now aggressively clean up before handing over to PPO
    del all_transitions
    del flat_transitions
    del bc_trainer
    del mapped_transitions
    gc.collect()
    
    teacher_env.close()
    
    return model_name, model, config, env
