import questionary
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from imitation.data.types import Transitions, DictObs
import numpy as np
from imitation.algorithms import bc
from src.config import config as cfg
from src.utils import utils

def train_model(model_name: str, model: PPO, config: cfg.ExperimentConfig, env, timesteps: int) -> None:
    # First of all write the current config.json
    config.save(cfg.MODELS_DIR / model_name, note=None, prompt_note=False) # Just save temp config so intermediate eval works.

    demo_dir = cfg.BASE_DIR.parent / "demonstrations"
    demos = list(demo_dir.glob("*.npz")) if demo_dir.exists() else []
    
    if len(demos) > 0:
        use_bc = questionary.confirm("Found human demonstrations! Do you want to pre-train the agent with them?").ask()
        
        if use_bc:
            demo_file = questionary.select(
                "Which demonstration dataset?", 
                choices=[d.name for d in demos]
            ).ask()
            
            print(f"[SYSTEM] Loading expert data from {demo_file}...")
            data = np.load(demo_dir / demo_file)
            
            # Reconstruct the Dict observation space for the Imitation library
            transitions = Transitions(
                obs=DictObs({"image": data["obs_images"], "ram": data["obs_rams"]}),
                acts=data["acts"],
                infos=np.array([{} for _ in range(len(data["acts"]))]), 
                next_obs=DictObs({"image": data["next_images"], "ram": data["next_rams"]}),
                dones=data["dones"]
            )
            
            print("[SYSTEM] Injecting PPO brain into Behavioral Cloning Engine...")
            bc_trainer = bc.BC(
                observation_space=env.observation_space,
                action_space=env.action_space,
                demonstrations=transitions,
                policy=model.policy,
                rng=np.random.default_rng(),
            )
            
            # 1 epoch = 1 full pass over your recorded data. 
            # 10 to 20 epochs is usually enough to lock in basic steering logic.
            print("[SYSTEM] Pre-training neural network (Supervised Learning)...")
            bc_trainer.train(n_epochs=50)
            print("[SYSTEM] Pre-training complete. Handing control to RL for fine-tuning.")
            print("[SYSTEM] Adjusting PPO hyperparameters to protect cloned data...")
            
            # 1. Lower the entropy coefficient so it doesn't twitch off the road
            model.ent_coef = 0.001
            config.hyperparams["ent_coef"] = 0.001  
            
            # 2. Overwrite SB3's internal Learning Rate Scheduler with a constant low value
            new_lr = 3e-5
            model.learning_rate = new_lr
            config.hyperparams["learning_rate"] = new_lr 
            
            # This lambda function prevents SB3 from resetting the LR back to default!
            model.lr_schedule = lambda progress_remaining: new_lr

    checkpoint_dir = cfg.MODELS_DIR / model_name / "checkpoints"
    checkpoint_callback = CheckpointCallback(
        save_freq=max(50_000 // env.num_envs, 1), # Total comes to 50000 then.
        save_path=str(checkpoint_dir),
        name_prefix="model",
    )

    eval_env = utils.build_vectorized_env(config, num_envs=1)
    eval_callback = EvalCallback(
        eval_env=eval_env,
        best_model_save_path=str(cfg.MODELS_DIR / model_name),
        log_path=str(cfg.MODELS_DIR / model_name / "logs"),
        eval_freq=max(10_000 // env.num_envs, 1), # Total comes to 10000 then.
        deterministic=True,
        render=False
    )

    try:
        model.learn(
            total_timesteps=timesteps, 
            reset_num_timesteps=False, 
            callback=[checkpoint_callback, eval_callback],
            progress_bar=True
        )

        config.add_steps(model.num_timesteps - config.total_timesteps_trained)
        dir = utils.save_model(model_name, model, config)
        print(f"[TRAIN] Successfully saved to {dir}")

    except KeyboardInterrupt:
        print("\n[SYSTEM] Run interrupted by user. Cleaning up...")

        # Do the Bookkeeping.
        config.add_steps(model.num_timesteps - config.total_timesteps_trained)
        utils.save_model(model_name, model, config)
    finally:
        env.close()
        eval_env.close()
        print("[SYSTEM] Environment closed.")
