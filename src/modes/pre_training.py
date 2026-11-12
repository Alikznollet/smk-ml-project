import gc
import numpy as np
import questionary
from stable_baselines3 import PPO
from imitation.algorithms import bc
from imitation.data import rollout

from src.config import config as cfg
from src.utils import utils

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
    model = PPO(policy=policy_type, env=env, device=optimal_device, verbose=1, **config.hyperparams)

    chunks = 10
    episodes_per_chunk = 1 # up this as much as your ram allows.
    epochs_per_chunk = 10 # Train a couple of epochs per chunk

    print(f"\n[SYSTEM] Starting iterative simulation and IL pre-training ({chunks} chunks)...")

    for i in range(chunks):
        print(f"\n--- IL Chunk {i+1}/{chunks} ---")
        
        # Collect a small batch of trajectories
        print("Simulating expert...")
        transitions = rollout.rollout(
            teacher_model,
            teacher_env,
            rollout.make_sample_until(min_timesteps=None, min_episodes=episodes_per_chunk),
            rng=np.random.default_rng(),
            unwrap=False # otherwise unwraps itself and bypasses our wrappers.
        )

        # Wrap the SAME student policy in a new BC trainer
        print("Training student on batch...")
        bc_trainer = bc.BC(
            observation_space=env.observation_space,
            action_space=env.action_space,
            demonstrations=transitions,
            policy=model.policy, # Crucial: Refers to the underlying PPO policy
            rng=np.random.default_rng(),
            device=optimal_device
        )
        
        # Train on this chunk
        bc_trainer.train(n_epochs=epochs_per_chunk)

        # Aggressively free up RAM before the next simulation (laptop no ram has)
        del transitions
        del bc_trainer
        gc.collect()

    print("\n[SYSTEM] Imitation Learning complete. Handing over to PPO...")
    teacher_env.close()
    
    return model_name, model, config, env