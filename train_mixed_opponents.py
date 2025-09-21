#!/usr/bin/env python3
"""
Train a model against mixed opponents using standard DQN architecture.
Uses curriculum learning to train against different opponent types.
"""

import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from agents.dqn_agent import DQNAgent
from agents.rl_environment import LeducRLEnvironment
from agents.random_agent import RandomAgent, HeuristicAgent
from game.core import Action
import numpy as np
import random
import logging
from datetime import datetime

def setup_logging():
    """Setup logging for the balanced training"""
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    
    log_file = os.path.join(log_dir, f"simple_balanced_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)

class MixedOpponentTrainer:
    def __init__(self):
        self.logger = setup_logging()
        
        # Load existing models as opponents
        self.calling_station = DQNAgent(name="CallingStation_Opponent", use_dueling=True, use_prioritized_replay=True)
        self.fold_aware = DQNAgent(name="FoldAware_Opponent", use_dueling=True, use_prioritized_replay=True)
        
        # Set them to evaluation mode (no learning)
        self.calling_station.set_evaluation_mode()
        self.fold_aware.set_evaluation_mode()
        
        # Load the models
        if not self.calling_station.load_model("models/poker_master_dueling_FINAL_MASTER.pth"):
            raise Exception("Failed to load calling station model")
        if not self.fold_aware.load_model("models/fold_master_v1_FINAL.pth"):
            raise Exception("Failed to load fold-aware model")
            
        self.logger.info("✅ Loaded both opponent models successfully")
        
        # Create other opponents
        self.heuristic_aggressive = HeuristicAgent("Aggressive_Opponent", aggression=0.8)
        self.heuristic_conservative = HeuristicAgent("Conservative_Opponent", aggression=0.3)
        self.random_opponent = RandomAgent("Random_Opponent")
        
        # Opponent selection probabilities (curriculum learning)
        self.opponent_schedules = {
            # Early training: learn basics against simple opponents
            'phase1': {
                'random': 0.4,
                'conservative': 0.3,
                'aggressive': 0.2,
                'calling_station': 0.1,
                'fold_aware': 0.0
            },
            # Mid training: introduce both trained models
            'phase2': {
                'random': 0.2,
                'conservative': 0.2,
                'aggressive': 0.2,
                'calling_station': 0.2,
                'fold_aware': 0.2
            },
            # Late training: focus on beating the trained models
            'phase3': {
                'random': 0.1,
                'conservative': 0.1,
                'aggressive': 0.1,
                'calling_station': 0.35,
                'fold_aware': 0.35
            }
        }
    
    def get_opponent(self, episode):
        """Select opponent based on training phase"""
        total_episodes = 10000
        
        if episode < total_episodes * 0.3:  # First 30%
            phase = 'phase1'
        elif episode < total_episodes * 0.7:  # Next 40%
            phase = 'phase2'
        else:  # Final 30%
            phase = 'phase3'
        
        probs = self.opponent_schedules[phase]
        opponent_type = np.random.choice(list(probs.keys()), p=list(probs.values()))
        
        opponents = {
            'random': self.random_opponent,
            'conservative': self.heuristic_conservative,
            'aggressive': self.heuristic_aggressive,
            'calling_station': self.calling_station,
            'fold_aware': self.fold_aware
        }
        
        return opponents[opponent_type], opponent_type
    
    def evaluate_balanced_model(self, agent, episodes=50):
        """Evaluate the balanced model against all opponent types"""
        results = {}
        
        opponents = {
            'random': self.random_opponent,
            'conservative': self.heuristic_conservative,
            'aggressive': self.heuristic_aggressive,
            'calling_station': self.calling_station,
            'fold_aware': self.fold_aware
        }
        
        original_epsilon = agent.epsilon
        agent.epsilon = 0.0  # No exploration during evaluation
        
        for opp_name, opponent in opponents.items():
            wins = 0
            total_reward = 0
            
            for _ in range(episodes):
                env = LeducRLEnvironment()
                state = env.reset()
                episode_reward = 0
                done = False
                
                while not done:
                    current_player = env.get_current_player()
                    
                    if current_player == 0:  # Agent
                        game_info = env.get_game_info()
                        valid_actions = env.game.get_valid_actions(0)
                        
                        if valid_actions:
                            action = agent.get_action(game_info, valid_actions)
                            action_idx = env._action_to_index(action)
                            next_state, reward, done, _ = env.step(action_idx)
                            if done:
                                episode_reward = reward
                    else:  # Opponent
                        game_info = env.get_game_info()
                        valid_actions = env.game.get_valid_actions(1)
                        
                        if valid_actions:
                            action = opponent.get_action(game_info, valid_actions)
                            action_idx = env._action_to_index(action)
                            next_state, _, done, _ = env.step(action_idx)
                            if done:
                                final_rewards = env._calculate_final_rewards()
                                episode_reward = final_rewards[0]
                
                if episode_reward > 0:
                    wins += 1
                total_reward += episode_reward
            
            win_rate = wins / episodes
            avg_reward = total_reward / episodes
            
            results[opp_name] = {
                'win_rate': win_rate,
                'avg_reward': avg_reward
            }
            
            self.logger.info(f"  vs {opp_name}: {win_rate:.1%} win rate, {avg_reward:.2f} avg reward")
        
        agent.epsilon = original_epsilon
        return results
    
    def train_mixed_opponents_model(self, episodes=10000, eval_interval=2000, save_interval=2500):
        """Train the balanced model using standard DQN architecture"""
        
        self.logger.info("🎯 STARTING SIMPLE BALANCED MODEL TRAINING")
        self.logger.info("=" * 60)
        
        # Create the mixed opponent trained agent with standard architecture
        agent = DQNAgent(
            name="MixedOpponentMaster", 
            use_dueling=True, 
            use_prioritized_replay=True,
            epsilon=0.4,  # Higher exploration initially
            epsilon_min=0.05,
            epsilon_decay=0.9995
        )
        
        # Training metrics
        training_metrics = {
            'episodes': [],
            'win_rates': [],
            'avg_rewards': [],
            'opponent_distribution': {opp: [] for opp in ['random', 'conservative', 'aggressive', 'calling_station', 'fold_aware']},
            'evaluation_results': []
        }
        
        # Training loop
        for episode in range(episodes):
            # Get opponent for this episode
            opponent, opponent_type = self.get_opponent(episode)
            
            # Track opponent distribution
            for opp in training_metrics['opponent_distribution']:
                training_metrics['opponent_distribution'][opp].append(1 if opp == opponent_type else 0)
            
            # Play the episode
            env = LeducRLEnvironment()
            state = env.reset()
            episode_reward = 0
            done = False
            
            while not done:
                current_player = env.get_current_player()
                
                if current_player == 0:  # Balanced agent
                    game_info = env.get_game_info()
                    valid_actions = env.game.get_valid_actions(0)
                    
                    if valid_actions:
                        action = agent.get_action(game_info, valid_actions)
                        action_idx = env._action_to_index(action)
                        next_state, reward, done, _ = env.step(action_idx)
                        
                        # Learn from experience
                        agent.observe_result(env.get_game_info(), reward, done)
                        
                        if done:
                            episode_reward = reward
                        
                else:  # Opponent
                    game_info = env.get_game_info()
                    valid_actions = env.game.get_valid_actions(1)
                    
                    if valid_actions:
                        action = opponent.get_action(game_info, valid_actions)
                        action_idx = env._action_to_index(action)
                        next_state, _, done, _ = env.step(action_idx)
                        
                        if done:
                            final_rewards = env._calculate_final_rewards()
                            episode_reward = final_rewards[0]
            
            # Agent trains internally through observe_result calls
            
            # Update training metrics
            training_metrics['episodes'].append(episode)
            training_metrics['avg_rewards'].append(episode_reward)
            
            # Calculate recent win rate
            recent_rewards = training_metrics['avg_rewards'][-100:]
            win_rate = sum(1 for r in recent_rewards if r > 0) / len(recent_rewards)
            training_metrics['win_rates'].append(win_rate)
            
            # Logging
            if episode % 500 == 0:
                recent_opponent_dist = {
                    opp: np.mean(training_metrics['opponent_distribution'][opp][-500:]) 
                    for opp in training_metrics['opponent_distribution']
                }
                
                self.logger.info(f"Episode {episode}: Reward={episode_reward:.2f}, "
                               f"Win Rate={win_rate:.3f}, Epsilon={agent.epsilon:.3f}")
                self.logger.info(f"  Opponent mix: {', '.join([f'{k}:{v:.1%}' for k,v in recent_opponent_dist.items()])}")
            
            # Evaluation
            if episode > 0 and episode % eval_interval == 0:
                self.logger.info(f"\n🧪 Evaluation at episode {episode}:")
                eval_results = self.evaluate_balanced_model(agent)
                training_metrics['evaluation_results'].append({
                    'episode': episode,
                    'results': eval_results
                })
                
                # Calculate key metrics
                vs_calling_station = eval_results['calling_station']['win_rate']
                vs_fold_aware = eval_results['fold_aware']['win_rate']
                vs_random = eval_results['random']['win_rate']
                
                self.logger.info(f"  🎯 KEY TARGETS: vs CallingStation: {vs_calling_station:.1%}, "
                               f"vs FoldAware: {vs_fold_aware:.1%}, vs Random: {vs_random:.1%}")
                
                if vs_calling_station > 0.55 and vs_fold_aware > 0.55:
                    self.logger.info("  ✅ BEATING BOTH TARGET MODELS!")
            
            # Save model
            if episode > 0 and episode % save_interval == 0:
                model_path = f"models/simple_balanced_master_episode_{episode}.pth"
                agent.save_model(model_path)
                self.logger.info(f"  💾 Model saved: {model_path}")
        
        # Final save
        final_model_path = "models/mixed_opponents_master_FINAL.pth"
        agent.save_model(final_model_path)
        
        # Final evaluation
        self.logger.info("\n🏁 FINAL EVALUATION:")
        final_results = self.evaluate_balanced_model(agent, episodes=100)
        
        self.logger.info("\n📊 FINAL RESULTS SUMMARY:")
        for opp_name, results in final_results.items():
            self.logger.info(f"  vs {opp_name}: {results['win_rate']:.1%} win rate, {results['avg_reward']:.2f} avg reward")
        
        # Check if we beat both target models
        calling_station_wr = final_results['calling_station']['win_rate']
        fold_aware_wr = final_results['fold_aware']['win_rate']
        
        if calling_station_wr > 0.5 and fold_aware_wr > 0.5:
            self.logger.info("\n🎉 SUCCESS: Simple balanced model beats both calling station AND fold-aware models!")
        else:
            self.logger.info(f"\n⚠️  Need improvement: vs CallingStation {calling_station_wr:.1%}, vs FoldAware {fold_aware_wr:.1%}")
        
        self.logger.info("✅ Simple balanced model training completed!")
        return agent, training_metrics

if __name__ == "__main__":
    trainer = MixedOpponentTrainer()
    model, metrics = trainer.train_mixed_opponents_model()