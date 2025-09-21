#!/usr/bin/env python3
"""
Human-Style Aggressive Training
==============================

Trains the AI against opponents that specifically punish
calling stations by betting/raising with strong hands.
"""

import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from training.trainer import LeducTrainer
from agents.base import Agent
from agents.dqn_agent import DQNAgent
from agents.rl_environment import LeducRLEnvironment
from game.core import Action
import random

class HumanStyleAggressiveAgent(Agent):
    """
    Aggressive agent that mimics human behavior:
    - Bets/raises aggressively with strong hands (pairs, high cards)
    - Rarely bluffs 
    - Punishes calling stations
    """
    
    def __init__(self, name: str = "Human_Style_Aggressive"):
        super().__init__(name)
    
    def observe_result(self, game_info, reward, done):
        """Human-style agent doesn't learn, so this is a no-op"""
        pass
    
    def get_action(self, game_info, valid_actions):
        """Human-like aggressive strategy"""
        
        # Get hand strength
        my_card = game_info['players'][game_info['current_player']]['hand']
        community_card = game_info.get('community_card')
        current_bet = game_info.get('current_bet', 0)
        pot_size = game_info.get('pot', 2)
        
        # Determine hand strength
        has_pair = False
        is_high_card = False
        
        # Parse card string to get rank (e.g., "K♠" -> "K")
        my_rank = my_card[0] if isinstance(my_card, str) else my_card.get('rank', 'J')
        
        if community_card:
            comm_rank = community_card[0] if isinstance(community_card, str) else community_card.get('rank', 'J')
            has_pair = my_rank == comm_rank
        
        # High card check (King = strong, Queen = medium, Jack = weak)
        card_strength = {'J': 1, 'Q': 2, 'K': 3}
        my_strength = card_strength.get(my_rank, 1)
        
        is_high_card = my_strength >= 2  # Queen or King
        
        # Decision logic
        if has_pair:
            # Strong hand - bet/raise aggressively  
            if Action.RAISE in valid_actions and random.random() < 0.8:
                return Action.RAISE
            else:
                return Action.CALL_CHECK
                
        elif is_high_card:
            # Medium hand - selective aggression
            if current_bet == 0:
                # No bet to us - bet with good probability
                if Action.RAISE in valid_actions and random.random() < 0.6:
                    return Action.RAISE
                else:
                    return Action.CALL_CHECK
            else:
                # Someone bet - call but don't raise much
                if pot_size > 4 and random.random() < 0.3:
                    return Action.FOLD  # Sometimes fold to big pots
                else:
                    return Action.CALL_CHECK
        else:
            # Weak hand (Jack) - mostly fold to pressure
            if current_bet > 0 and pot_size > 3:
                if random.random() < 0.7:  # Fold most of the time to bets
                    return Action.FOLD
                else:
                    return Action.CALL_CHECK
            else:
                # Small pot or no bet - check/call
                return Action.CALL_CHECK


def train_against_human_style():
    """Train against human-style aggressive play"""
    
    print("🧠 Training Against Human-Style Aggressive Play")
    print("This will teach the AI when to fold to big bets!")
    print("=" * 55)
    
    # Create custom trainer with human-style opponent
    class HumanStyleTrainer(LeducTrainer):
        def train_against_human_style(self, episodes=5000, **kwargs):
            """Modified training loop with human-style opponent"""
            
            # Start from the good model
            agent_config = kwargs.get('agent_config', {})
            agent = DQNAgent(name="Anti_Calling_Station", **agent_config)
            
            # Load existing model
            checkpoint = kwargs.get('resume_checkpoint')
            if checkpoint:
                agent.load_model(checkpoint)
                print(f"✅ Loaded base model: {checkpoint}")
            
            # Environment and human-style opponent
            env = LeducRLEnvironment()
            human_style_opponent = HumanStyleAggressiveAgent()
            
            print("🎯 Training against human-style aggression...")
            
            for episode in range(episodes):
                state = env.reset()
                episode_reward = 0
                done = False
                
                while not done:
                    current_player = env.get_current_player()
                    
                    if current_player == 0:  # Agent's turn
                        game_info = env.get_game_info()
                        valid_actions = env.get_valid_actions()
                        
                        if valid_actions:
                            action_enums = [env._index_to_action(idx) for idx in valid_actions]
                            action = agent.get_action(game_info, action_enums)
                            action_idx = env._action_to_index(action)
                            
                            next_state, reward, done, _ = env.step(action_idx)
                            agent.observe_result(env.get_game_info(), reward, done)
                            
                            if done:
                                episode_reward = reward
                    else:  # Human-style opponent's turn
                        game_info = env.get_game_info()
                        valid_actions_enum = env.game.get_valid_actions(current_player)
                        
                        if valid_actions_enum:
                            action = human_style_opponent.get_action(game_info, valid_actions_enum)
                            action_idx = env._action_to_index(action)
                            
                            next_state, _, done, _ = env.step(action_idx)
                            if done:
                                final_rewards = env._calculate_final_rewards()
                                episode_reward = final_rewards[0]
                
                # Progress logging
                if episode % 500 == 0:
                    recent_rewards = [episode_reward] if episode == 0 else self.training_metrics.get('rewards', [])[-100:]
                    win_rate = sum(1 for r in recent_rewards if r > 0) / max(len(recent_rewards), 1)
                    print(f"Episode {episode}: Reward={episode_reward:.1f}, Win Rate={win_rate:.1%}")
            
            return agent
    
    # Enhanced config for better fold decisions
    agent_config = {
        'lr': 1.5e-4,  # Slower learning for nuanced decisions
        'gamma': 0.99,
        'epsilon': 0.3,  # Start with some exploration
        'epsilon_min': 0.05,  # Keep some exploration
        'epsilon_decay': 0.999,  # Very slow decay
        'use_dueling': True,
        'use_prioritized_replay': True
    }
    
    trainer = HumanStyleTrainer(experiment_name="anti_calling_station")
    
    agent = trainer.train_against_human_style(
        episodes=5000,
        agent_config=agent_config,
        resume_checkpoint="models/poker_master_dueling_FINAL_MASTER.pth"
    )
    
    # Save the improved model
    improved_model = "models/anti_calling_station_FINAL.pth"
    agent.save_model(improved_model)
    print(f"🎯 Anti-calling-station model saved: {improved_model}")
    
    return agent

if __name__ == "__main__":
    train_against_human_style()