#!/usr/bin/env python3
"""
Curriculum Learning Training Script for Leduc Hold'em
==================================================

Implements a 3-stage curriculum learning approach:
1. Foundation: vs Random opponents (learn basics)
2. Adaptation: vs Mixed opponents (learn styles) 
3. Mastery: Self-play (learn advanced strategies)
"""

import argparse
import os
import sys
from typing import Dict, Any

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from training.trainer import LeducTrainer
from agents.rl_environment import LeducRLEnvironment


def parse_args():
    parser = argparse.ArgumentParser(description='Curriculum Learning Training for Leduc Hold\'em')
    
    # Training stages
    parser.add_argument('--stage1-episodes', type=int, default=5000, 
                        help='Episodes for Stage 1 (vs Random)')
    parser.add_argument('--stage2-episodes', type=int, default=10000,
                        help='Episodes for Stage 2 (vs Mixed)')
    parser.add_argument('--stage3-episodes', type=int, default=15000,
                        help='Episodes for Stage 3 (Self-play)')
    
    # Hyperparameters (optimized for strong play)
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--gamma', type=float, default=0.99, help='Discount factor')
    parser.add_argument('--epsilon-start', type=float, default=1.0, help='Initial epsilon')
    parser.add_argument('--epsilon-min', type=float, default=0.01, help='Minimum epsilon')
    parser.add_argument('--epsilon-decay', type=float, default=0.9995, help='Epsilon decay rate')
    parser.add_argument('--buffer-size', type=int, default=100000, help='Replay buffer size')
    parser.add_argument('--batch-size', type=int, default=128, help='Training batch size')
    parser.add_argument('--target-update', type=int, default=1000, help='Target network update frequency')
    
    # Architecture (use Dueling DQN for best performance)
    parser.add_argument('--use-dueling', action='store_true', default=True, help='Use Dueling DQN')
    parser.add_argument('--use-prioritized', action='store_true', default=True, help='Use Prioritized Experience Replay')
    
    # Evaluation and saving
    parser.add_argument('--eval-interval', type=int, default=1000, help='Episodes between evaluations')
    parser.add_argument('--save-interval', type=int, default=2000, help='Episodes between saves')
    
    # Directories and naming
    parser.add_argument('--save-dir', type=str, default='models', help='Model save directory')
    parser.add_argument('--log-dir', type=str, default='logs', help='Log directory')
    parser.add_argument('--experiment-name', type=str, default=None, help='Experiment name')
    
    # Resume from checkpoint
    parser.add_argument('--resume-stage1', type=str, default=None, help='Resume Stage 1 from checkpoint')
    parser.add_argument('--resume-stage2', type=str, default=None, help='Resume Stage 2 from checkpoint')
    parser.add_argument('--resume-stage3', type=str, default=None, help='Resume Stage 3 from checkpoint')
    
    return parser.parse_args()


def create_agent_config(args) -> Dict[str, Any]:
    return {
        'lr': args.lr,
        'gamma': args.gamma,
        'epsilon': args.epsilon_start,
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
    
    # Create experiment name if not provided
    if args.experiment_name is None:
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.experiment_name = f"curriculum_{timestamp}"
    
    print("🚀" + "="*60)
    print("🧠 LEDUC HOLD'EM CURRICULUM LEARNING TRAINING")
    print("="*62)
    print(f"📊 Experiment: {args.experiment_name}")
    print(f"🎯 Stage 1: {args.stage1_episodes:,} episodes (vs Random)")
    print(f"🎯 Stage 2: {args.stage2_episodes:,} episodes (vs Mixed)")
    print(f"🎯 Stage 3: {args.stage3_episodes:,} episodes (Self-play)")
    print(f"🧠 Architecture: {'Dueling ' if args.use_dueling else ''}DQN")
    print(f"🔄 Prioritized Replay: {args.use_prioritized}")
    print("="*62)
    
    # Create agent configuration
    agent_config = create_agent_config(args)
    
    try:
        # ===== STAGE 1: FOUNDATION (vs Random) =====
        print("\n🎲 STAGE 1: FOUNDATION TRAINING (vs Random Opponents)")
        print("-" * 50)
        
        stage1_trainer = LeducTrainer(
            save_dir=args.save_dir,
            log_dir=args.log_dir,
            experiment_name=f"{args.experiment_name}_stage1"
        )
        
        stage1_agent = stage1_trainer.train_single_agent(
            episodes=args.stage1_episodes,
            eval_interval=args.eval_interval,
            save_interval=args.save_interval,
            agent_config=agent_config,
            opponent_type="random",
            resume_checkpoint=args.resume_stage1
        )
        
        # Save Stage 1 completion checkpoint
        stage1_final = os.path.join(args.save_dir, f"{args.experiment_name}_stage1_complete.pth")
        stage1_agent.save_model(stage1_final)
        print(f"✅ Stage 1 Complete! Saved: {stage1_final}")
        
        # ===== STAGE 2: ADAPTATION (vs Mixed Opponents) =====
        print("\n⚔️ STAGE 2: ADAPTATION TRAINING (vs Mixed Opponents)")
        print("-" * 50)
        print("📈 Mixed training: 50% Aggressive, 30% Conservative, 20% Random")
        
        stage2_trainer = LeducTrainer(
            save_dir=args.save_dir,
            log_dir=args.log_dir,
            experiment_name=f"{args.experiment_name}_stage2"
        )
        
        # Resume from Stage 1 if no specific stage 2 checkpoint
        stage2_resume = args.resume_stage2 or stage1_final
        
        # Define optimal opponent mix for adaptation phase
        opponent_mix = {
            "aggressive": 0.5,    # Learn to handle aggressive betting
            "conservative": 0.3,  # Learn to exploit tight play
            "random": 0.2         # Maintain baseline skills
        }
        
        stage2_agent = stage2_trainer.train_mixed_opponents(
            episodes=args.stage2_episodes,
            eval_interval=args.eval_interval,
            save_interval=args.save_interval,
            agent_config=agent_config,
            opponent_mix=opponent_mix,
            resume_checkpoint=stage2_resume
        )
        
        # Save Stage 2 completion checkpoint
        stage2_final = os.path.join(args.save_dir, f"{args.experiment_name}_stage2_complete.pth")
        stage2_agent.save_model(stage2_final)
        print(f"✅ Stage 2 Complete! Saved: {stage2_final}")
        
        # ===== STAGE 3: MASTERY (Self-play) =====
        print("\n🏆 STAGE 3: MASTERY TRAINING (Self-play)")
        print("-" * 50)
        print("🤖 Agent vs Agent: Learning advanced strategies")
        
        stage3_trainer = LeducTrainer(
            save_dir=args.save_dir,
            log_dir=args.log_dir,
            experiment_name=f"{args.experiment_name}_stage3"
        )
        
        # Resume from Stage 2 if no specific stage 3 checkpoint
        stage3_resume = args.resume_stage3 or stage2_final
        
        # Self-play training
        stage3_agent1, stage3_agent2 = stage3_trainer.train_self_play(
            episodes=args.stage3_episodes,
            eval_interval=args.eval_interval * 2,  # Less frequent for self-play
            save_interval=args.save_interval,
            agent_configs=agent_config,
            opponent_update_freq=2000,  # Update opponent every 2000 episodes
            resume_checkpoint=stage3_resume
        )
        
        # Save final models
        final_model_path = os.path.join(args.save_dir, f"{args.experiment_name}_FINAL_MASTER.pth")
        stage3_agent1.save_model(final_model_path)
        print(f"🏆 CURRICULUM COMPLETE! Final Master Model: {final_model_path}")
        
        # ===== FINAL EVALUATION =====
        print("\n📊 FINAL EVALUATION")
        print("-" * 50)
        
        # Evaluate final model against all opponent types
        print("🎯 Evaluating master model against all opponent types...")
        
        eval_trainer = LeducTrainer(experiment_name="final_evaluation")
        
        # Test against Random
        random_results = eval_trainer._evaluate_agent(stage3_agent1, episodes=1000)
        print(f"🎲 vs Random:      {random_results['win_rate_vs_random']:.1%} win rate")
        
        # Test against Aggressive (manual setup)
        from agents.random_agent import HeuristicAgent
        original_epsilon = stage3_agent1.epsilon
        stage3_agent1.epsilon = 0.0  # No exploration for evaluation
        
        # Test vs Aggressive
        aggressive_wins = 0
        aggressive_games = 500
        for _ in range(aggressive_games):
            env = LeducRLEnvironment()
            aggressive_ai = HeuristicAgent("Aggressive_Test", aggression=0.8)
            
            state = env.reset()
            done = False
            
            while not done:
                current_player = env.get_current_player()
                
                if current_player == 0:  # Agent
                    game_info = env.get_game_info()
                    valid_actions = env.game.get_valid_actions(0)
                    if valid_actions:
                        action = stage3_agent1.get_action(game_info, valid_actions)
                        action_idx = env._action_to_index(action)
                        next_state, reward, done, _ = env.step(action_idx)
                else:  # Aggressive AI
                    game_info = env.get_game_info()
                    valid_actions = env.game.get_valid_actions(1)
                    if valid_actions:
                        action = aggressive_ai.get_action(game_info, valid_actions)
                        action_idx = env._action_to_index(action)
                        next_state, _, done, _ = env.step(action_idx)
            
            # After game ends, check who actually won
            if done:
                final_rewards = env._calculate_final_rewards()
                if final_rewards[0] > 0:  # Agent won
                    aggressive_wins += 1
        
        # Test vs Conservative
        conservative_wins = 0
        conservative_games = 500
        for _ in range(conservative_games):
            env = LeducRLEnvironment()
            conservative_ai = HeuristicAgent("Conservative_Test", aggression=0.3)
            
            state = env.reset()
            done = False
            
            while not done:
                current_player = env.get_current_player()
                
                if current_player == 0:  # Agent
                    game_info = env.get_game_info()
                    valid_actions = env.game.get_valid_actions(0)
                    if valid_actions:
                        action = stage3_agent1.get_action(game_info, valid_actions)
                        action_idx = env._action_to_index(action)
                        next_state, reward, done, _ = env.step(action_idx)
                else:  # Conservative AI
                    game_info = env.get_game_info()
                    valid_actions = env.game.get_valid_actions(1)
                    if valid_actions:
                        action = conservative_ai.get_action(game_info, valid_actions)
                        action_idx = env._action_to_index(action)
                        next_state, _, done, _ = env.step(action_idx)
            
            # After game ends, check who actually won
            if done:
                final_rewards = env._calculate_final_rewards()
                if final_rewards[0] > 0:  # Agent won
                    conservative_wins += 1
        
        # Restore agent's original epsilon
        stage3_agent1.epsilon = original_epsilon
        
        aggressive_win_rate = aggressive_wins / aggressive_games
        conservative_win_rate = conservative_wins / conservative_games
        
        print(f"⚔️ vs Aggressive:   {aggressive_win_rate:.1%} win rate")
        print(f"🛡️ vs Conservative: {conservative_win_rate:.1%} win rate")
        
        # Overall assessment
        avg_win_rate = (random_results['win_rate_vs_random'] + aggressive_win_rate + conservative_win_rate) / 3
        print(f"\n🏆 OVERALL PERFORMANCE: {avg_win_rate:.1%} average win rate")
        
        if avg_win_rate > 0.70:
            print("🌟 EXCELLENT! Your agent is a poker master!")
        elif avg_win_rate > 0.60:
            print("✨ GREAT! Your agent is very strong!")
        elif avg_win_rate > 0.50:
            print("👍 GOOD! Your agent is competent!")
        else:
            print("📈 Room for improvement, but progress made!")
        
        print("✅ Training pipeline completed successfully!")
        print(f"🏆 Your master agent is ready: {final_model_path}")
        
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user. Progress has been saved.")
        
    except Exception as e:
        print(f"\n❌ Training failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())