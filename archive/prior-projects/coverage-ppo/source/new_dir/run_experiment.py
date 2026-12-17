# run_experiment.py
"""
Main script to run the complete experiment
"""
import argparse
import json
from datetime import datetime
import sys
import os

# Add the current directory to the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main_training import train_model, test_model
from visualization import plot_comparative_analysis, plot_coverage_progression


def main():
    parser = argparse.ArgumentParser(description='Run multi-agent coverage optimization experiment')
    parser.add_argument('--train', action='store_true', help='Run training phase')
    parser.add_argument('--test', action='store_true', help='Run testing phase')
    parser.add_argument('--timesteps', type=int, default=100000, help='Total timesteps for training')
    parser.add_argument('--test_episodes', type=int, default=10, help='Number of test episodes')
    parser.add_argument('--model_path', type=str, default='./models/ppo_coverage_model', help='Path to trained model')

    args = parser.parse_args()

    # Create results directory
    os.makedirs('./results', exist_ok=True)
    os.makedirs('./models', exist_ok=True)
    os.makedirs('./logs', exist_ok=True)

    results = {}

    # Training phase
    if args.train:
        print("=" * 60)
        print("STARTING TRAINING PHASE")
        print("=" * 60)

        model, callback = train_model(total_timesteps=args.timesteps)

        results['training'] = {
            'coverage_ratios': callback.coverage_ratios,
            'episode_rewards': callback.episode_rewards,
            'episode_lengths': callback.episode_lengths,
            'total_timesteps': args.timesteps,
            'timestamp': datetime.now().isoformat()
        }

        # Plot training results
        plot_coverage_progression(callback.coverage_ratios, callback.episode_rewards)

    # Testing phase
    if args.test:
        print("\n" + "=" * 60)
        print("STARTING TESTING PHASE")
        print("=" * 60)

        test_coverage_ratios, test_rewards = test_model(
            model_path=args.model_path,
            num_episodes=args.test_episodes
        )

        results['testing'] = {
            'coverage_ratios': test_coverage_ratios,
            'rewards': test_rewards,
            'average_coverage': float(np.mean(test_coverage_ratios)),
            'std_coverage': float(np.std(test_coverage_ratios)),
            'num_episodes': args.test_episodes,
            'timestamp': datetime.now().isoformat()
        }

        # Save test results
        with open('./results/test_results.json', 'w') as f:
            json.dump(results['testing'], f, indent=4)

    # Comparative analysis if both phases were run
    if args.train and args.test and 'training' in results and 'testing' in results:
        print("\n" + "=" * 60)
        print("RUNNING COMPARATIVE ANALYSIS")
        print("=" * 60)

        plot_comparative_analysis(results['training'], results['testing'])

    # Save complete results
    if results:
        with open('./results/experiment_results.json', 'w') as f:
            json.dump(results, f, indent=4)

        print("\n" + "=" * 60)
        print("EXPERIMENT COMPLETE")
        print("=" * 60)
        print(f"Results saved to ./results/")
        print(f"Models saved to ./models/")
        print(f"Logs saved to ./logs/")


if __name__ == "__main__":
    import numpy as np

    main()