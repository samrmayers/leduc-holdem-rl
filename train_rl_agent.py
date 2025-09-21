#!/usr/bin/env python3
"""
Training script for Leduc Hold'em RL agents.

This script provides a command-line interface to train DQN agents
for Leduc Hold'em poker using different training modes.
"""

import argparse
import os
import sys
from typing import Dict, Any

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from training.trainer import LeducTrainer


def parse_args():
    parser = argparse.ArgumentParser(description='Train RL agents for Leduc Hold\'em')
    
    parser.add_argument('--mode', type=str, choices=['single', 'self-play'], 
                        default='single', help='Training mode')
    parser.add_argument('--episodes', type=int, default=10000, 
                        help='Number of training episodes')
    parser.add_argument('--eval-interval', type=int, default=1000,
                        help='Episodes between evaluations')
    parser.add_argument('--save-interval', type=int, default=2000,
                        help='Episodes between model saves')
    parser.add_argument('--experiment-name', type=str, default=None,
                        help='Name for this experiment')
    
    # Agent hyperparameters
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--gamma', type=float, default=0.99, help='Discount factor')
    parser.add_argument('--epsilon', type=float, default=1.0, help='Initial epsilon')
    parser.add_argument('--epsilon-min', type=float, default=0.01, help='Minimum epsilon')
    parser.add_argument('--epsilon-decay', type=float, default=0.995, help='Epsilon decay rate')
    parser.add_argument('--buffer-size', type=int, default=100000, help='Replay buffer size')
    parser.add_argument('--batch-size', type=int, default=64, help='Training batch size')
    parser.add_argument('--target-update', type=int, default=1000, help='Target network update frequency')
    
    # Network architecture
    parser.add_argument('--use-dueling', action='store_true', help='Use Dueling DQN')
    parser.add_argument('--use-prioritized', action='store_true', help='Use Prioritized Experience Replay')
    
    # Directories
    parser.add_argument('--save-dir', type=str, default='models', help='Model save directory')
    parser.add_argument('--log-dir', type=str, default='logs', help='Log directory')
    
    # Checkpoint loading
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume training from')
    
    return parser.parse_args()


def create_agent_config(args) -> Dict[str, Any]:
    return {
        'lr': args.lr,
        'gamma': args.gamma,
        'epsilon': args.epsilon,
        'epsilon_min': args.epsilon_min,
        'epsilon_decay': args.epsilon_decay,
        'buffer_size': args.buffer_size,
        'batch_size': args.batch_size,
        'target_update': args.target_update,
        'use_dueling': args.use_dueling,
        'use_prioritized_replay': args.use_prioritized
    }


def main():
    args = parse_args()
    
    print("=" * 60)
    print("Leduc Hold'em RL Agent Training")
    print("=" * 60)
    print(f"Training Mode: {args.mode}")
    print(f"Episodes: {args.episodes}")
    print(f"Learning Rate: {args.lr}")
    print(f"Dueling DQN: {args.use_dueling}")
    print(f"Prioritized Replay: {args.use_prioritized}")
    print("=" * 60)
    
    # Create trainer
    trainer = LeducTrainer(
        save_dir=args.save_dir,
        log_dir=args.log_dir,
        experiment_name=args.experiment_name
    )
    
    # Create agent configuration
    agent_config = create_agent_config(args)
    
    try:
        if args.mode == 'single':
            if args.resume:
                print(f"Resuming single-agent training from checkpoint: {args.resume}")
            else:
                print("Starting single-agent training against aggressive opponent...")
            agent = trainer.train_single_agent(
                episodes=args.episodes,
                eval_interval=args.eval_interval,
                save_interval=args.save_interval,
                agent_config=agent_config,
                opponent_type="aggressive",
                resume_checkpoint=args.resume
            )
            print(f"Training completed! Final model saved.")
            
        elif args.mode == 'self-play':
            print("Starting self-play training...")
            agent1, agent2 = trainer.train_self_play(
                episodes=args.episodes,
                eval_interval=args.eval_interval,
                save_interval=args.save_interval,
                agent_configs=agent_config
            )
            print(f"Self-play training completed! Both agents saved.")
            
    except KeyboardInterrupt:
        print("\nTraining interrupted by user. Saving current progress...")
        # Could add logic to save current state here
        
    except Exception as e:
        print(f"Training failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())