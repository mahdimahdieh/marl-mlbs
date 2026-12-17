# main_discrete.py (updated)
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
import matplotlib.pyplot as plt
from typing import List, Dict, Any
import os
import warnings

# Apply patch first

from modules.roadnetwork import RoadNetwork, Vertex, Edge
from modules.agents import VehicleBaseStation, FlyingBaseStation, AgentManager
from modules.discrete_env import MultiAgentCoverageEnvDiscrete
from modules.discrete_wrapper import TupleToMultiDiscreteWrapper, FlattenTupleObservationWrapper

class CoverageCallback(BaseCallback):
    """Custom callback for tracking coverage metrics during training"""
    
    def __init__(self, check_freq: int = 1000, verbose: int = 1):
        super(CoverageCallback, self).__init__(verbose)
        self.check_freq = check_freq
        self.episode_rewards = []
        self.episode_lengths = []
        self.coverage_ratios = []
        
    def _on_step(self) -> bool:
        # Log every check_freq steps
        if self.n_calls % self.check_freq == 0 and len(self.model.ep_info_buffer) > 0:
            ep_info = self.model.ep_info_buffer[-1]
            if 'r' in ep_info:
                self.episode_rewards.append(ep_info['r'])
            if 'l' in ep_info:
                self.episode_lengths.append(ep_info['l'])
                    
        return True
        
    def _on_training_end(self) -> None:
        # Plot training results
        self.plot_training_results()
        
    def plot_training_results(self):
        """Plot training metrics"""
        if not self.episode_rewards:
            print("No training data to plot")
            return
            
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Plot rewards
        axes[0, 0].plot(self.episode_rewards)
        axes[0, 0].set_title('Training Rewards')
        axes[0, 0].set_xlabel('Evaluation Point')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].grid(True, alpha=0.3)
            
        # Plot episode lengths
        axes[0, 1].plot(self.episode_lengths)
        axes[0, 1].set_title('Episode Lengths')
        axes[0, 1].set_xlabel('Evaluation Point')
        axes[0, 1].set_ylabel('Steps')
        axes[0, 1].grid(True, alpha=0.3)
            
        plt.tight_layout()
        plt.savefig('training_results.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Training results saved to training_results.png")


def create_sample_road_network() -> RoadNetwork:
    """Create a sample road network for testing"""
    roadnetwork = RoadNetwork()
    roadnetwork.map_dim = ((0, 0), (100, 100))
    roadnetwork.vertices = [
        Vertex(0, 0, 70),
        Vertex(1, 30, 50),
        Vertex(2, 100, 50),
        Vertex(3, 15, 25),
    ]

    roadnetwork.edges = [
        Edge(0, 1, "line", {}),
        Edge(1, 0, "line", {}),
        Edge(2, 1, "line", {}),
        Edge(1, 2, "line", {}),
        Edge(3, 1, "line", {}),
        Edge(1, 3, "line", {}),
    ]
    roadnetwork.build_adjacency_list()
    
    return roadnetwork


def create_agents(road_network: RoadNetwork) -> List[VehicleBaseStation]:
    """Create VBS and FBS agents"""
    agents = []
    
    # Create VBS agents
    vbs1 = VehicleBaseStation(
        bs_id=0,
        capacity=1000,
        maximum_coverage=15,
        roadnetwork=road_network,
        movement_speed=1.0,
        minimum_length_change=0.0,
        maximum_length_change=2.0
    )
    
    vbs2 = VehicleBaseStation(
        bs_id=1,
          capacity=1000,
        maximum_coverage=15,
        roadnetwork=road_network,
        movement_speed=1.0,
        minimum_length_change=0.0,
        maximum_length_change=2.0
    )
    
    # Create FBS agents and connect to VBS
    fbs1 = FlyingBaseStation(
        bs_id=2,
        capacity=1000,
        maximum_radius=15,
        maximum_coverage=30,
        vbs_reference_position=vbs2.position,
        max_radius_change=1,
        max_angle_change=np.pi/4
    )
    
    fbs2 = FlyingBaseStation(
        bs_id=3,
        capacity=1000,
        maximum_radius=15,
        maximum_coverage=30,
        vbs_reference_position=vbs2.position,
        max_radius_change=1,
        max_angle_change=np.pi/4
    )
    
    # Connect FBS to VBS
    vbs1.connect_fbs(fbs1)
    vbs2.connect_fbs(fbs2)
    
    agents.extend([vbs1, vbs2])
    return agents


def setup_environment():
    """Setup the environment with wrappers"""
    print("Creating road network...")
    road_network = create_sample_road_network()
    
    print("Creating agents...")
    agents = create_agents(road_network)
    
    print("Creating environment...")
    env = MultiAgentCoverageEnvDiscrete(
        agents_list=agents,
        num_dots=100,
        map_file='./assets/maps/sample.json',
        max_steps=10,
        point_interval=2.0
    )
    
    print(f"Original action space: {env.action_space}")
    print(f"Original observation space: {env.observation_space}")
    
    # Apply wrappers for SB3 compatibility
    max_fbs_radius = 0
    for agent in agents:
        if isinstance(agent, FlyingBaseStation):
            max_fbs_radius = max(max_fbs_radius, agent.maximum_radius)
    env = TupleToMultiDiscreteWrapper(env)
    env = FlattenTupleObservationWrapper(env, max_fbs_radius)
    env = Monitor(env)
    
    print(f"Wrapped action space: {env.action_space}")
    print(f"Wrapped observation space: {env.observation_space}")
    
    return env


def train_agent(env, total_timesteps=1000):
    """Train the meta-agent using PPO"""
    # Check if environment follows Gymnasium interface
    try:
        check_env(env)
        print("Environment check passed!")
    except Exception as e:
        print(f"Environment check warning: {e}")
        # Continue anyway
    
    # Create callbacks
    coverage_callback = CoverageCallback(check_freq=1000)
    
    # Create checkpoint directory
    os.makedirs("./checkpoints/", exist_ok=True)
    
    # Initialize the PPO model
    print("Initializing PPO model...")
    # vf net
    # policy net


    model = PPO(
        "MlpPolicy",
        env,
        policy_kwargs=dict(net_arch=[512, 512]),  # Even larger networks
        learning_rate=0.01,  # Lower learning rate for stability
        n_steps=2, #ore steps per update
        batch_size=512,  # Larger batches
        n_epochs=20,  # Fewer epochs but with more data
        gamma=0.8,  # Slightly higher discount
        gae_lambda=0.90,  # Lower lambda for less variance
        clip_range=0.1,  # Tighter policy updates
        max_grad_norm=0.5,  # Tighter gradient clipping
        vf_coef=0.5,  # Balance policy vs value loss
        ent_coef=0.01,  # Encourage exploration
        verbose=1,
        device='cpu',
        tensorboard_log="./ppo_coverage_tensorboard/"
    )
    
    # Train the model with error handling
    print(f"Starting training for {total_timesteps} timesteps...")
    
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=coverage_callback,
            tb_log_name="discrete_coverage"
        )
    except Exception as e:
        print(f"Error during training: {e}")
        print("Attempting to save model despite error...")
    
    # Save the trained model
    try:
        model.save("ppo_coverage_model_discrete")
        print("Model saved successfully!")
    except Exception as e:
        print(f"Error saving model: {e}")
    
    return model



def test_agent_single_episode(model, render=False):
    """Test the trained agent for a single episode with detailed logging"""
    print("\n" + "="*50)
    print("TESTING AGENT - SINGLE EPISODE")
    print("="*50)
    
    # Create a fresh environment for testing
    test_road_network = create_sample_road_network()
    test_agents = create_agents(test_road_network)
    test_env = MultiAgentCoverageEnvDiscrete(
        agents_list=test_agents,
        num_dots=100,
        map_file=None,
        max_steps=10,
        point_interval=2.0
    )
    
    # Apply wrappers
    max_fbs_radius = 0
    for agent in test_agents:
        if isinstance(agent, FlyingBaseStation):
            max_fbs_radius = max(max_fbs_radius, agent.maximum_radius)
    test_env = TupleToMultiDiscreteWrapper(test_env)
    test_env = FlattenTupleObservationWrapper(test_env, max_fbs_radius)
    
    obs, _ = test_env.reset()
    done = False
    truncated = False
    total_reward = 0
    steps = 0
    
    # Track coverage progress - get initial coverage from the underlying environment
    coverage_history = []
    
    # Access the underlying environment through the wrapper chain
    # FlattenTupleObservationWrapper -> TupleToMultiDiscreteWrapper -> MultiAgentCoverageEnvDiscrete
    underlying_env = test_env.env.env  # Access the original environment
    initial_coverage = underlying_env._get_coverage_ratio()
    coverage_history.append(initial_coverage)
    
    print(f"Initial coverage: {initial_coverage:.2%}")
    
    while not (done or truncated):
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = test_env.step(action)
        total_reward += reward
        steps += 1
        
        current_coverage = info.get('coverage_ratio', 0)
        coverage_history.append(current_coverage)
        
        if steps % 20 == 0 and render:
            print(f"Step {steps}: Coverage {current_coverage:.2%}, Reward: {reward:.2f}")
    
    final_coverage = info.get('coverage_ratio', 0)
    
    print(f"\nEpisode completed!")
    print(f"Total steps: {steps}")
    print(f"Final coverage: {final_coverage:.2%}")
    print(f"Total reward: {total_reward:.2f}")
    print(f"Coverage improvement: {final_coverage - initial_coverage:.2%}")
    # Plot coverage progression
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(coverage_history)), coverage_history, 'b-', linewidth=2, marker='o', markersize=4)
    plt.xlabel('Time Step')
    plt.ylabel('Coverage Ratio')
    plt.title('Coverage Progression During Testing')
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1.0)
    plt.savefig('test_coverage_progression.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    test_env.close()
    
    return total_reward, final_coverage, steps, coverage_history






def run_comprehensive_test(model, num_episodes=5):
    """Run comprehensive testing over multiple episodes"""
    print(f"\n{''.join(['=']*60)}")
    print(f"COMPREHENSIVE TESTING - {num_episodes} EPISODES")
    print(''.join(['=']*60))
    
    episode_rewards = []
    episode_coverages = []
    episode_lengths = []
    
    for episode in range(num_episodes):
        print(f"\nEpisode {episode + 1}/{num_episodes}:")
        try:
            reward, coverage, steps, _ = test_agent_single_episode(model, render=False)
            
            episode_rewards.append(reward)
            episode_coverages.append(coverage)
            episode_lengths.append(steps)
            
            print(f"  Reward: {reward:.2f}, Coverage: {coverage:.2%}, Steps: {steps}")
        except Exception as e:
            print(f"  Error in episode {episode + 1}: {e}")
            continue
    
    if not episode_rewards:
        print("No episodes completed successfully!")
        return [], [], []
    
    # Calculate statistics
    avg_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    avg_coverage = np.mean(episode_coverages)
    std_coverage = np.std(episode_coverages)
    avg_steps = np.mean(episode_lengths)
    std_steps = np.std(episode_lengths)
    
    print(f"\n{'='*50}")
    print("TEST RESULTS SUMMARY")
    print(f"{'='*50}")
    print(f"Average Reward: {avg_reward:.2f} ± {std_reward:.2f}")
    print(f"Average Coverage: {avg_coverage:.2%} ± {std_coverage:.2%}")
    print(f"Average Episode Length: {avg_steps:.1f} ± {std_steps:.1f}")
    print(f"Best Coverage: {max(episode_coverages):.2%}")
    print(f"Worst Coverage: {min(episode_coverages):.2%}")
    
    # Plot test results
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Rewards
    axes[0].bar(range(1, len(episode_rewards) + 1), episode_rewards, alpha=0.7, color='blue')
    axes[0].axhline(y=avg_reward, color='red', linestyle='--', label=f'Average: {avg_reward:.2f}')
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Reward')
    axes[0].set_title('Episode Rewards')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Coverages
    axes[1].bar(range(1, len(episode_coverages) + 1), episode_coverages, alpha=0.7, color='green')
    axes[1].axhline(y=avg_coverage, color='red', linestyle='--', label=f'Average: {avg_coverage:.2%}')
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Coverage Ratio')
    axes[1].set_title('Episode Coverages')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Steps
    axes[2].bar(range(1, len(episode_lengths) + 1), episode_lengths, alpha=0.7, color='orange')
    axes[2].axhline(y=avg_steps, color='red', linestyle='--', label=f'Average: {avg_steps:.1f}')
    axes[2].set_xlabel('Episode')
    axes[2].set_ylabel('Steps')
    axes[2].set_title('Episode Lengths')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('comprehensive_test_results.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    return episode_rewards, episode_coverages, episode_lengths


if __name__ == "__main__":
    print("Multi-Agent Coverage Environment - Discrete Version")
    print("=" * 60)
    
    # Suppress warnings
    warnings.filterwarnings("ignore", category=UserWarning)
    
    try:
        # Setup environment
        environment = setup_environment()
        
        # Train the agent (with smaller number of timesteps for testing)
        trained_model = train_agent(environment, total_timesteps=1000)
        
        # Test the trained agent
        print("\nStarting comprehensive testing...")
        test_rewards, test_coverages, test_lengths = run_comprehensive_test(
            trained_model, 
            num_episodes=5
        )
        
        # Final single episode test with rendering
        print("\nFinal demonstration episode:")
        final_reward, final_coverage, final_steps, coverage_history = test_agent_single_episode(
            trained_model, 
            render=True
        )
        
        print("\n" + "="*50)
        print("TRAINING AND TESTING COMPLETED SUCCESSFULLY!")
        print("="*50)
        print("Generated files:")
        print("  - training_results.png (Training progress)")
        print("  - test_coverage_progression.png (Single test episode)")
        print("  - comprehensive_test_results.png (Multiple test episodes)")
        print("  - ppo_coverage_model_discrete.zip (Trained model)")
        
    except Exception as e:
        print(f"Error during training/testing: {e}")
        import traceback
        traceback.print_exc()







