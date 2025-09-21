#!/usr/bin/env python3
"""
Enhanced Training with Pot-Size Aware Rewards
============================================

Fixes calling station behavior by penalizing large pot losses
and rewarding efficient play.
"""

import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from training.trainer import LeducTrainer
from agents.dqn_agent import DQNAgent

def create_pot_aware_reward_function():
    """
    Enhanced reward function that considers pot efficiency:
    - Normal rewards for small pots (1-3 tokens)
    - Scaled penalties for big losses (4+ tokens) 
    - Bonus for winning big pots with strong hands
    """
    def pot_aware_reward(base_reward, pot_size):
        if pot_size <= 3:
            return base_reward  # Normal small pot
        elif base_reward < 0:
            # Penalize big losses more heavily
            penalty_multiplier = 1 + (pot_size - 3) * 0.3
            return base_reward * penalty_multiplier
        else:
            # Reward big wins slightly more
            bonus_multiplier = 1 + (pot_size - 3) * 0.1  
            return base_reward * bonus_multiplier
    
    return pot_aware_reward

def train_fold_aware_agent():
    """Train an agent that's better at folding to big bets"""
    
    print("🎯 Training Fold-Aware Agent")
    print("Goal: Fix calling station behavior")
    print("=" * 50)
    
    # Enhanced agent config for better folding behavior
    agent_config = {
        'lr': 2e-4,  # Slightly slower learning for more nuanced decisions
        'gamma': 0.99,
        'epsilon': 1.0,
        'epsilon_min': 0.02,  # Higher min epsilon for continued exploration
        'epsilon_decay': 0.9996,  # Slower decay 
        'buffer_size': 150000,  # Larger buffer for diverse experiences
        'batch_size': 128,
        'target_update': 1000,
        'use_dueling': True,
        'use_prioritized_replay': True
    }
    
    trainer = LeducTrainer(experiment_name="fold_master_v1")
    
    print("Stage 1: Learning Against Human-Like Aggressive Play")
    print("Training against extra-aggressive opponents who raise frequently...")
    
    # Train against very aggressive opponents that raise often
    # This forces the agent to learn when to fold
    agent = trainer.train_mixed_opponents(
        episodes=8000,
        eval_interval=1000,
        save_interval=2000,
        agent_config=agent_config,
        opponent_mix={
            "aggressive": 0.7,    # 70% very aggressive
            "conservative": 0.2,  # 20% conservative  
            "random": 0.1         # 10% random
        },
        resume_checkpoint="models/poker_master_dueling_FINAL_MASTER.pth"  # Start from your good model
    )
    
    # Save the fold-aware model
    fold_model_path = "models/fold_master_v1_FINAL.pth"
    agent.save_model(fold_model_path)
    
    print(f"✅ Fold-aware model saved: {fold_model_path}")
    return agent

if __name__ == "__main__":
    train_fold_aware_agent()