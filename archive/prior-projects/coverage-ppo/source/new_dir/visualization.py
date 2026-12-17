# visualization.py
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict, Tuple
import seaborn as sns
from matplotlib.animation import FuncAnimation
import matplotlib.patches as patches


def plot_coverage_progression(coverage_history: List[float],
                              episode_rewards: List[float],
                              save_path: str = './results/coverage_progression.png'):
    """Plot the progression of coverage ratio and rewards over episodes"""

    fig, axes = plt.subplots(3, 1, figsize=(12, 10))

    # Plot coverage ratio
    axes[0].plot(coverage_history, linewidth=2)
    axes[0].set_title('Coverage Ratio Progression', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Episode', fontsize=12)
    axes[0].set_ylabel('Coverage Ratio', fontsize=12)
    axes[0].grid(True, alpha=0.3)

    # Add moving average
    window = max(1, len(coverage_history) // 20)
    ma_coverage = np.convolve(coverage_history, np.ones(window) / window, mode='valid')
    axes[0].plot(range(window - 1, len(coverage_history)), ma_coverage,
                 'r--', linewidth=2, label=f'MA (window={window})')
    axes[0].legend()

    # Plot episode rewards
    axes[1].plot(episode_rewards, linewidth=2, color='green')
    axes[1].set_title('Episode Rewards Progression', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Episode', fontsize=12)
    axes[1].set_ylabel('Total Reward', fontsize=12)
    axes[1].grid(True, alpha=0.3)

    # Plot histogram of final coverage ratios
    axes[2].hist(coverage_history, bins=30, edgecolor='black', alpha=0.7, color='skyblue')
    axes[2].axvline(x=np.mean(coverage_history), color='red', linestyle='--',
                    linewidth=2, label=f'Mean: {np.mean(coverage_history):.3f}')
    axes[2].set_title('Distribution of Coverage Ratios', fontsize=14, fontweight='bold')
    axes[2].set_xlabel('Coverage Ratio', fontsize=12)
    axes[2].set_ylabel('Frequency', fontsize=12)
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def visualize_episode_trajectory(agent_states: List[Dict],
                                 dots: List[Tuple[float, float]],
                                 coverage_history: List[float],
                                 save_path: str = './results/episode_trajectory.png'):
    """Visualize agent trajectories and coverage during an episode"""

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Extract positions
    vbs_positions = []
    fbs_positions = []

    for state in agent_states:
        if state['id'] < 2:  # VBS
            vbs_positions.append(state['position'])
        else:  # FBS
            fbs_positions.append(state['position'])

    # Plot 1: Agent positions and coverage areas
    axes[0].scatter([d[0] for d in dots], [d[1] for d in dots],
                    c='red', alpha=0.2, s=20, label='Dots')

    for i, pos in enumerate(vbs_positions):
        circle = plt.Circle(pos, 15, color='blue', alpha=0.1, fill=True)
        axes[0].add_patch(circle)
        axes[0].scatter(pos[0], pos[1], c='blue', marker='s', s=100, label=f'VBS {i}' if i == 0 else "")

    for i, pos in enumerate(fbs_positions):
        circle = plt.Circle(pos, 30, color='orange', alpha=0.1, fill=True)
        axes[0].add_patch(circle)
        axes[0].scatter(pos[0], pos[1], c='orange', marker='^', s=100, label=f'FBS {i}' if i == 0 else "")

    axes[0].set_xlim(0, 100)
    axes[0].set_ylim(0, 100)
    axes[0].set_aspect('equal')
    axes[0].set_title('Agent Positions and Coverage Areas')
    axes[0].legend(loc='upper right')
    axes[0].grid(True, alpha=0.3)

    # Plot 2: Coverage ratio progression
    axes[1].plot(range(len(coverage_history)), coverage_history, linewidth=2)
    axes[1].fill_between(range(len(coverage_history)), 0, coverage_history, alpha=0.3)
    axes[1].set_title('Coverage Ratio During Episode')
    axes[1].set_xlabel('Step')
    axes[1].set_ylabel('Coverage Ratio')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim(0, 1)

    # Plot 3: Agent coverage statistics
    vbs_coverage = [state['coverage_count'] for state in agent_states if state['id'] < 2]
    fbs_coverage = [state['coverage_count'] for state in agent_states if state['id'] >= 2]

    agent_labels = ['VBS 1', 'VBS 2', 'FBS 1', 'FBS 2']
    coverage_counts = vbs_coverage + fbs_coverage

    bars = axes[2].bar(agent_labels, coverage_counts, color=['blue', 'blue', 'orange', 'orange'])
    axes[2].set_title('Individual Agent Coverage Counts')
    axes[2].set_ylabel('Number of Dots Covered')
    axes[2].grid(True, alpha=0.3)

    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width() / 2., height,
                     f'{int(height)}', ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def create_animation(episode_data: Dict, save_path: str = './results/episode_animation.gif'):
    """Create an animation of an episode"""

    fig, ax = plt.subplots(figsize=(10, 8))

    def update(frame):
        ax.clear()

        # Get frame data
        step_data = episode_data['steps'][frame]
        agents = step_data['agents']
        dots = episode_data['dots']
        covered_dots = step_data['covered_dots']

        # Plot dots
        all_x = [d[0] for d in dots]
        all_y = [d[1] for d in dots]
        covered_x = [dots[i][0] for i in covered_dots]
        covered_y = [dots[i][1] for i in covered_dots]

        ax.scatter(all_x, all_y, c='red', alpha=0.2, s=20, label='Dots')
        ax.scatter(covered_x, covered_y, c='green', alpha=0.7, s=30, label='Covered Dots')

        # Plot agents and coverage areas
        for agent in agents:
            pos = agent['position']

            if agent['id'] < 2:  # VBS
                color = 'blue'
                marker = 's'
                radius = 15
                label = f'VBS {agent["id"] + 1}'
            else:  # FBS
                color = 'orange'
                marker = '^'
                radius = 30
                label = f'FBS {agent["id"] - 1}'

            # Coverage circle
            circle = plt.Circle(pos, radius, color=color, alpha=0.1, fill=True)
            ax.add_patch(circle)

            # Agent position
            ax.scatter(pos[0], pos[1], c=color, marker=marker, s=100, label=label)

            # Add agent ID
            ax.text(pos[0], pos[1] + 2, str(agent['id']),
                    ha='center', va='bottom', fontweight='bold')

        # Set plot properties
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_aspect('equal')
        ax.set_title(f'Step {frame + 1}/{len(episode_data["steps"])}\n'
                     f'Coverage: {len(covered_dots)}/{len(dots)} ({len(covered_dots) / len(dots) * 100:.1f}%)')
        ax.grid(True, alpha=0.3)

        # Add legend (only once)
        if frame == 0:
            handles, labels = ax.get_legend_handles_labels()
            ax.legend(handles[:4], labels[:4], loc='upper right')

    # Create animation
    anim = FuncAnimation(fig, update, frames=len(episode_data['steps']),
                         interval=200, repeat=False)

    # Save animation
    anim.save(save_path, writer='pillow', fps=2)
    plt.close()

    print(f"Animation saved to {save_path}")


def plot_comparative_analysis(train_results: Dict, test_results: Dict):
    """Create comparative analysis plots between training and testing"""

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Plot 1: Training vs Testing coverage ratios
    axes[0, 0].plot(train_results['coverage_ratios'], label='Training', alpha=0.7)
    axes[0, 0].axhline(y=np.mean(test_results['coverage_ratios']),
                       color='red', linestyle='--', label=f'Test Avg: {np.mean(test_results["coverage_ratios"]):.3f}')
    axes[0, 0].set_title('Coverage Ratio: Training vs Testing')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Coverage Ratio')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Plot 2: Distribution comparison
    axes[0, 1].hist(train_results['coverage_ratios'], bins=20, alpha=0.5,
                    label='Training', edgecolor='black')
    axes[0, 1].hist(test_results['coverage_ratios'], bins=20, alpha=0.5,
                    label='Testing', edgecolor='black')
    axes[0, 1].set_title('Distribution of Coverage Ratios')
    axes[0, 1].set_xlabel('Coverage Ratio')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Plot 3: Learning curve (smoothed)
    window = max(1, len(train_results['coverage_ratios']) // 50)
    train_smooth = np.convolve(train_results['coverage_ratios'],
                               np.ones(window) / window, mode='valid')

    axes[1, 0].plot(range(window - 1, len(train_results['coverage_ratios'])),
                    train_smooth, linewidth=2)
    axes[1, 0].set_title('Smoothed Learning Curve')
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Coverage Ratio (Smoothed)')
    axes[1, 0].grid(True, alpha=0.3)

    # Plot 4: Test episode performance
    test_episodes = range(1, len(test_results['coverage_ratios']) + 1)
    axes[1, 1].bar(test_episodes, test_results['coverage_ratios'])
    axes[1, 1].set_title('Test Episode Performance')
    axes[1, 1].set_xlabel('Test Episode')
    axes[1, 1].set_ylabel('Coverage Ratio')
    axes[1, 1].set_xticks(test_episodes)
    axes[1, 1].grid(True, alpha=0.3)

    # Add mean line
    axes[1, 1].axhline(y=np.mean(test_results['coverage_ratios']),
                       color='red', linestyle='--',
                       label=f'Mean: {np.mean(test_results["coverage_ratios"]):.3f}')
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig('./results/comparative_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()