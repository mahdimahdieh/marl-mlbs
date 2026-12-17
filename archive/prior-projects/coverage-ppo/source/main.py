
import numpy as np
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.callbacks import CheckpointCallback
import torch

from modules.env_builder import create_sample_environment


def setup_environment():
    """Setup the multi-agent coverage environment"""
    env = create_sample_environment()
    return env


def train_agents(env, algorithm='PPO', total_timesteps=100000):
    """Train agents using specified algorithm"""

    print(f"Training with {algorithm} for {total_timesteps} timesteps...")

    # Policy configuration
    policy_kwargs = dict(
        activation_fn=torch.nn.ReLU,
        net_arch=[256, 256]  # Larger network for complex multi-agent task
    )

    if algorithm == 'PPO':
        model = PPO(
            "MultiInputPolicy",
            env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            policy_kwargs=policy_kwargs,
            verbose=1,
            tensorboard_log="./tensorboard_logs/"
        )
    elif algorithm == 'DQN':
        model = DQN(
            "MultiInputPolicy",
            env,
            learning_rate=1e-4,
            buffer_size=100000,
            learning_starts=1000,
            batch_size=32,
            tau=1.0,
            gamma=0.99,
            train_freq=4,
            gradient_steps=1,
            target_update_interval=1000,
            exploration_fraction=0.1,
            exploration_final_eps=0.05,
            policy_kwargs=policy_kwargs,
            verbose=1,
            tensorboard_log="./tensorboard_logs/"
        )
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")

    # Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=10000,
        save_path="./models/",
        name_prefix=f"{algorithm}_multi_agent"
    )

    # Train the model
    model.learn(
        total_timesteps=total_timesteps,
        callback=checkpoint_callback,
        log_interval=4
    )

    # Save the final model
    model.save(f"./models/{algorithm}_multi_agent_coverage_final")

    return model


def evaluate_agent(model, env, num_episodes=10):
    """Evaluate trained agent"""
    print(f"Evaluating over {num_episodes} episodes...")

    episode_rewards = []
    coverage_rates = []

    for episode in range(num_episodes):
        obs, info = env.reset()
        episode_reward = 0
        terminated = False
        truncated = False

        while not terminated and not truncated:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward

        coverage_rate = info['coverage_rate']
        coverage_rates.append(coverage_rate)
        episode_rewards.append(episode_reward)

        print(f"Episode {episode + 1}: Reward = {episode_reward:.3f}, Coverage = {coverage_rate:.2%}")

    # Print summary statistics
    print("\n=== Evaluation Summary ===")
    print(f"Average Reward: {np.mean(episode_rewards):.3f} ± {np.std(episode_rewards):.3f}")
    print(f"Average Coverage Rate: {np.mean(coverage_rates):.2%} ± {np.std(coverage_rates):.2%}")
    print(f"Best Coverage: {np.max(coverage_rates):.2%}")
    print(f"Worst Coverage: {np.min(coverage_rates):.2%}")


def test_specific_scenario(model_path=None, algorithm='PPO'):
    """Test specific scenario with optional pre-trained model"""
    env = setup_environment()

    if model_path:
        if algorithm == 'PPO':
            model = PPO.load(model_path, env=env)
        elif algorithm == 'DQN':
            model = DQN.load(model_path, env=env)
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")
        print(f"Loaded model from {model_path}")
    else:
        print("Testing with random policy...")
        model = None

    # Run single episode with rendering
    obs, info = env.reset()
    episode_reward = 0
    terminated = False
    truncated = False
    step_count = 0

    while not terminated and not truncated:
        env.render()

        if model:
            action, _states = model.predict(obs, deterministic=True)
        else:
            # Random actions
            action = {}
            for agent_id in env.action_space.spaces.keys():
                if agent_id.startswith('vbs_'):
                    action[agent_id] = env.action_space[agent_id].sample()
                else:  # fbs agent
                    action[agent_id] = (
                        env.action_space[agent_id].spaces[0].sample(),
                        env.action_space[agent_id].spaces[1].sample()
                    )

        obs, reward, terminated, truncated, info = env.step(action)
        episode_reward += reward
        step_count += 1

        print(f"Step {step_count}: Reward = {reward:.3f}, Total Reward = {episode_reward:.3f}")

    print(f"\n=== Episode Completed ===")
    print(f"Total Steps: {step_count}")
    print(f"Final Reward: {episode_reward:.3f}")
    print(f"Final Coverage: {info['coverage_rate']:.2%}")
    print(f"Agent Statistics: {info['agent_stats']}")


def hyperparameter_tuning():
    """Basic hyperparameter tuning setup"""
    env = setup_environment()

    # Different hyperparameter configurations to try
    configs = [
        {'learning_rate': 1e-4, 'batch_size': 32, 'gamma': 0.99},
        {'learning_rate': 3e-4, 'batch_size': 64, 'gamma': 0.95},
        {'learning_rate': 1e-3, 'batch_size': 128, 'gamma': 0.99},
    ]

    best_model = None
    best_config = None
    best_reward = -float('inf')

    for i, config in enumerate(configs):
        print(f"Testing configuration {i + 1}: {config}")

        model = PPO(
            "MultiInputPolicy",
            env,
            learning_rate=config['learning_rate'],
            batch_size=config['batch_size'],
            gamma=config['gamma'],
            policy_kwargs=dict(net_arch=[256, 256]),
            verbose=0
        )

        # Short training for quick evaluation
        model.learn(total_timesteps=10000)

        # Quick evaluation
        eval_rewards = []
        for _ in range(5):
            obs, _ = env.reset()
            episode_reward = 0
            terminated = False
            truncated = False

            while not terminated and not truncated:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(action)
                episode_reward += reward

            eval_rewards.append(episode_reward)

        avg_reward = np.mean(eval_rewards)
        print(f"Configuration {i + 1} average reward: {avg_reward:.3f}")

        if avg_reward > best_reward:
            best_reward = avg_reward
            best_model = model
            best_config = config

    print(f"\nBest configuration: {best_config} with reward: {best_reward:.3f}")
    return best_model


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Multi-Agent Coverage Environment')
    parser.add_argument('--mode', type=str, choices=['train', 'eval', 'test', 'tune'],
                        default='train', help='Operation mode')
    parser.add_argument('--algorithm', type=str, choices=['PPO', 'DQN'],
                        default='PPO', help='RL algorithm to use')
    parser.add_argument('--model_path', type=str, help='Path to trained model')
    parser.add_argument('--timesteps', type=int, default=100000, help='Training timesteps')
    parser.add_argument('--episodes', type=int, default=10, help='Evaluation episodes')

    args = parser.parse_args()

    if args.mode == 'train':
        env = setup_environment()
        model = train_agents(env, args.algorithm, args.timesteps)

    elif args.mode == 'eval':
        if not args.model_path:
            print("Please provide model path for evaluation")
            exit(1)
        env = setup_environment()
        if args.algorithm == 'PPO':
            model = PPO.load(args.model_path, env=env)
        else:
            model = DQN.load(args.model_path, env=env)
        evaluate_agent(model, env, args.episodes)

    elif args.mode == 'test':
        test_specific_scenario(args.model_path, args.algorithm)

    elif args.mode == 'tune':
        best_model = hyperparameter_tuning()
        if best_model:
            best_model.save("./models/best_tuned_model")