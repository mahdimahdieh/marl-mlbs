# main_training.py
import torch
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure
import os
import json
from datetime import datetime
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

from environment_discrete import MultiAgentCoverageEnv

NUMBER_OF_TIMESTEPS_PER_EPISODE = 2
ROUTE_SAMPLING_INTERVALS = 2.0
NUMBER_OF_DOTS = 100
SEED = 42

class CoverageRatioCallback(BaseCallback):
    """Custom callback for tracking coverage ratio during training"""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.coverage_ratios = []
        self.episode_rewards = []
        self.episode_lengths = []

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        # Get coverage ratio from the environment
        if hasattr(self.model.env, 'envs'):
            env = self.model.env.envs[0].env
            if hasattr(env, 'coverage_history') and env.coverage_history:
                coverage_ratio = env.coverage_history[-1]
                self.coverage_ratios.append(coverage_ratio)

                # Log to tensorboard
                self.logger.record('train/coverage_ratio', coverage_ratio)

        # Also log episode rewards if available
        if len(self.model.ep_info_buffer) > 0:
            episode_reward = self.model.ep_info_buffer[-1]['r']
            episode_length = self.model.ep_info_buffer[-1]['l']
            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(episode_length)

            self.logger.record('train/episode_reward', episode_reward)
            self.logger.record('train/episode_length', episode_length)


def train_model(total_timesteps=100000, save_dir='./models'):
    """Train the PPO model"""

    # Create directories
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs('./results', exist_ok=True)
    os.makedirs('./logs', exist_ok=True)

    # Create environment
    env = MultiAgentCoverageEnv(
        num_dots=NUMBER_OF_DOTS,
        num_steps=NUMBER_OF_TIMESTEPS_PER_EPISODE,
        point_interval=ROUTE_SAMPLING_INTERVALS,
        render_mode=None,  # No rendering during training
        seed=SEED
    )

    # Wrap with Monitor for episode statistics
    env = Monitor(env, './logs')

    # Wrap with DummyVecEnv (required by SB3)
    env = DummyVecEnv([lambda: env])

    # Configure logger
    logger = configure('./logs', ['stdout', 'csv', 'tensorboard'])

    # Create model with specified configuration
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    model = PPO(
        "MlpPolicy",
        env,
        policy_kwargs=dict(
            net_arch=dict(
                pi=[512, 256, 128],  # Policy network
                vf=[512, 256, 128]  # Value network
            ),
            activation_fn=torch.nn.ReLU,
            ortho_init=True,
            log_std_init=-0.5
        ),
        learning_rate=2.5e-5,
        n_steps=NUMBER_OF_TIMESTEPS_PER_EPISODE,
        batch_size=64,
        n_epochs=10,
        gamma=0.95,
        gae_lambda=0.95,
        clip_range=0.2,
        clip_range_vf=None,
        normalize_advantage=True,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        use_sde=False,
        sde_sample_freq=-1,
        target_kl=None,
        tensorboard_log="./ppo_coverage_tensorboard/",
        verbose=1,
        device=device,
        seed=SEED
    )

    # Set logger
    model.set_logger(logger)

    # Create callback
    callback = CoverageRatioCallback()

    # Add checkpoint callback
    checkpoint_callback = CheckpointCallback(
        save_freq=10000,
        save_path='./models/',
        name_prefix='ppo_coverage'
    )

    # Train the model
    print("Starting training...")
    model.learn(
        total_timesteps=total_timesteps,
        callback=[callback, checkpoint_callback],
        progress_bar=True
    )

    # Save the model
    model_path = os.path.join(save_dir, f'ppo_coverage_model_{datetime.now().strftime("%Y%m%d_%H%M%S")}')
    model.save(model_path)
    print(f"Model saved to {model_path}")

    # Save training statistics
    training_stats = {
        'total_timesteps': total_timesteps,
        'coverage_ratios': callback.coverage_ratios,
        'episode_rewards': callback.episode_rewards,
        'episode_lengths': callback.episode_lengths,
        'training_date': datetime.now().isoformat(),
        'parameters': {
            'num_dots': NUMBER_OF_DOTS,
            'num_steps': NUMBER_OF_TIMESTEPS_PER_EPISODE,
            'point_interval': 2.0,
            'seed': SEED
        }
    }

    stats_path = os.path.join('./results', 'training_stats.json')
    with open(stats_path, 'w') as f:
        json.dump(training_stats, f, indent=4)

    # Plot training results
    plot_training_results(callback.coverage_ratios, callback.episode_rewards)

    return model, callback


def plot_training_results(coverage_ratios, episode_rewards):
    """Plot training results"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Plot coverage ratio
    axes[0, 0].plot(coverage_ratios)
    axes[0, 0].set_title('Coverage Ratio During Training')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Coverage Ratio')
    axes[0, 0].grid(True, alpha=0.3)

    # Plot smoothed coverage ratio (moving average)
    window_size = max(1, len(coverage_ratios) // 20)
    if window_size > 1 and len(coverage_ratios) >= window_size:
        smoothed_coverage = np.convolve(coverage_ratios, np.ones(window_size) / window_size, mode='valid')
        axes[0, 1].plot(range(window_size - 1, len(coverage_ratios)), smoothed_coverage)
        axes[0, 1].set_title(f'Smoothed Coverage Ratio (Window={window_size})')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Smoothed Coverage Ratio')
        axes[0, 1].grid(True, alpha=0.3)

    # Plot episode rewards
    axes[1, 0].plot(episode_rewards)
    axes[1, 0].set_title('Episode Rewards During Training')
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Reward')
    axes[1, 0].grid(True, alpha=0.3)

    # Plot histogram of coverage ratios
    axes[1, 1].hist(coverage_ratios, bins=20, edgecolor='black')
    axes[1, 1].set_title('Distribution of Coverage Ratios')
    axes[1, 1].set_xlabel('Coverage Ratio')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('./results/training_results.png', dpi=150, bbox_inches='tight')
    plt.show()


# main_training.py - Updated test_model function
def test_model(model_path='./models/ppo_coverage_final', num_episodes=10):
    """Test the trained model"""

    import os
    from glob import glob

    # If no extension provided, look for .zip files
    if not model_path.endswith('.zip'):
        # Try to find the actual model file
        possible_paths = [
            f"{model_path}.zip",
            *glob(f"{model_path}_*.zip"),
            *glob("./models/ppo_coverage_*.zip"),
            *glob("./models/ppo_coverage_model_*.zip")
        ]

        # Find the most recent model
        existing_paths = [p for p in possible_paths if os.path.exists(p)]
        if not existing_paths:
            # List available models
            available = glob("./models/*.zip")
            raise FileNotFoundError(
                f"Model not found at {model_path}. Available models:\n" +
                "\n".join(available) if available else "No models found in ./models/"
            )

        # Use the most recent model
        model_path = max(existing_paths, key=os.path.getmtime)
        print(f"Using model: {model_path}")

    # Create environment for testing
    env = MultiAgentCoverageEnv(
        num_dots=NUMBER_OF_DOTS,
        num_steps=NUMBER_OF_TIMESTEPS_PER_EPISODE,
        point_interval=ROUTE_SAMPLING_INTERVALS,
        render_mode='human',  # Render for testing
        seed=SEED  # Same seed for reproducibility
    )

    # Load the model - pass env for model checking
    model = PPO.load(model_path, env=env)

    # Test statistics
    test_coverage_ratios = []
    test_rewards = []

    for episode in range(num_episodes):
        print(f"\n=== Episode {episode + 1}/{num_episodes} ===")

        obs, info = env.reset()
        episode_reward = 0
        episode_coverage_ratios = []

        for step in range(env.num_steps):
            # Get action from the model
            action, _states = model.predict(obs, deterministic=True)

            # Execute action
            obs, reward, terminated, truncated, info = env.step(action)

            # Update statistics
            episode_reward += reward
            episode_coverage_ratios.append(info['coverage_ratio'])

            # Render
            env.render()

            if terminated or truncated:
                break

        # Record episode statistics
        final_coverage = episode_coverage_ratios[-1] if episode_coverage_ratios else 0
        test_coverage_ratios.append(final_coverage)
        test_rewards.append(episode_reward)

        print(f"Episode {episode + 1}:")
        print(f"  Final Coverage Ratio: {final_coverage:.3f}")
        print(f"  Total Reward: {episode_reward:.3f}")
        print(f"  Steps: {step + 1}")

    # Calculate and display test statistics
    avg_coverage = np.mean(test_coverage_ratios)
    std_coverage = np.std(test_coverage_ratios)
    avg_reward = np.mean(test_rewards)

    print(f"\n=== Test Results ({num_episodes} episodes) ===")
    print(f"Average Coverage Ratio: {avg_coverage:.3f} ± {std_coverage:.3f}")
    print(f"Average Episode Reward: {avg_reward:.3f}")
    print(f"Maximum Coverage Ratio: {max(test_coverage_ratios):.3f}")
    print(f"Minimum Coverage Ratio: {min(test_coverage_ratios):.3f}")

    # Plot test results
    plot_test_results(test_coverage_ratios, test_rewards)

    env.close()

    return test_coverage_ratios, test_rewards


def plot_test_results(coverage_ratios, rewards):
    """Plot test results"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Plot coverage ratios per episode
    axes[0].bar(range(1, len(coverage_ratios) + 1), coverage_ratios)
    axes[0].axhline(y=np.mean(coverage_ratios), color='r', linestyle='--',
                    label=f'Average: {np.mean(coverage_ratios):.3f}')
    axes[0].set_title('Coverage Ratio per Episode (Test)')
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Coverage Ratio')
    axes[0].set_xticks(range(1, len(coverage_ratios) + 1))
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot rewards per episode
    axes[1].bar(range(1, len(rewards) + 1), rewards)
    axes[1].axhline(y=np.mean(rewards), color='r', linestyle='--', label=f'Average: {np.mean(rewards):.3f}')
    axes[1].set_title('Total Reward per Episode (Test)')
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Total Reward')
    axes[1].set_xticks(range(1, len(rewards) + 1))
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('./results/test_results.png', dpi=150, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    # Training phase
    print("=== TRAINING PHASE ===")
    model, callback = train_model(total_timesteps=50000)  # Reduced for faster testing

    # Testing phase
    print("\n=== TESTING PHASE ===")
    test_coverage_ratios, test_rewards = test_model(
        model_path='./models/ppo_coverage_model',
        num_episodes=5
    )

    # Save test results
    test_results = {
        'test_coverage_ratios': test_coverage_ratios,
        'test_rewards': test_rewards,
        'average_coverage': float(np.mean(test_coverage_ratios)),
        'std_coverage': float(np.std(test_coverage_ratios)),
        'max_coverage': float(max(test_coverage_ratios)),
        'min_coverage': float(min(test_coverage_ratios)),
        'test_date': datetime.now().isoformat()
    }

    with open('./results/test_results.json', 'w') as f:
        json.dump(test_results, f, indent=4)

    print("\n=== COMPLETE ===")
    print(f"Results saved to ./results/")
    print(f"Models saved to ./models/")
    print(f"Logs saved to ./logs/")