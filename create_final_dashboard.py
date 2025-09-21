#!/usr/bin/env python3
"""
Create final comprehensive dashboard comparing all three trained models:
1. Original calling station model
2. Fold-aware model  
3. Mixed opponents model
"""

import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from agents.dqn_agent import DQNAgent
from agents.rl_environment import LeducRLEnvironment
from agents.random_agent import RandomAgent, HeuristicAgent
from game.core import Action
import numpy as np
import matplotlib.pyplot as plt

def test_model_performance(model_path, model_name, num_games=100):
    """Test model performance using the correct evaluation logic"""
    
    print(f"🧪 Testing {model_name}")
    
    # Load the agent
    agent = DQNAgent(name=model_name, use_dueling=True, use_prioritized_replay=True)
    if not agent.load_model(model_path):
        print(f"❌ Failed to load model: {model_path}")
        return None
    
    agent.set_evaluation_mode()  # No exploration
    
    results = {}
    
    # Test against different opponents
    opponents = {
        'random': RandomAgent("Random_Test"),
        'aggressive': HeuristicAgent("Aggressive_Test", aggression=0.8),
        'conservative': HeuristicAgent("Conservative_Test", aggression=0.3)
    }
    
    for opp_name, opponent in opponents.items():
        print(f"  vs {opp_name}...")
        
        # Track statistics
        games_played = 0
        agent_folds = 0
        agent_calls_after_raise = 0
        total_raises_faced = 0
        agent_wins = 0
        large_losses = 0
        large_wins = 0
        total_reward = 0
        
        for game in range(num_games):
            env = LeducRLEnvironment()
            state = env.reset()
            done = False
            
            game_raises_faced = 0
            agent_folded_this_game = False
            agent_called_after_raise_this_game = False
            
            while not done:
                current_player = env.get_current_player()
                
                if current_player == 0:  # Agent's turn
                    game_info = env.get_game_info()
                    valid_actions = env.game.get_valid_actions(0)
                    
                    if valid_actions:
                        action = agent.get_action(game_info, valid_actions)
                        action_idx = env._action_to_index(action)
                        
                        # Check if agent is facing a raise situation
                        betting_history = game_info.get('betting_history', [])
                        if len(betting_history) > 0 and betting_history[-1] == 'RAISE':
                            game_raises_faced += 1
                            if action == Action.FOLD:
                                agent_folded_this_game = True
                            elif action == Action.CALL_CHECK:
                                agent_called_after_raise_this_game = True
                        
                        next_state, reward, done, _ = env.step(action_idx)
                        
                        if done:
                            # Use terminal reward when agent ends game
                            agent_reward = reward
                            total_reward += agent_reward
                            
                            if agent_reward > 0:
                                agent_wins += 1
                                if agent_reward >= 4:
                                    large_wins += 1
                            elif agent_reward <= -4:
                                large_losses += 1
                            
                else:  # Opponent's turn
                    game_info = env.get_game_info()
                    valid_actions = env.game.get_valid_actions(1)
                    
                    if valid_actions:
                        action = opponent.get_action(game_info, valid_actions)
                        action_idx = env._action_to_index(action)
                        next_state, _, done, _ = env.step(action_idx)
                        
                        if done:
                            # Get agent's final reward when opponent ends game
                            final_rewards = env._calculate_final_rewards()
                            agent_reward = final_rewards[0]  # Agent is player 0
                            total_reward += agent_reward
                            
                            if agent_reward > 0:
                                agent_wins += 1
                                if agent_reward >= 4:
                                    large_wins += 1
                            elif agent_reward <= -4:
                                large_losses += 1
            
            # Update statistics
            games_played += 1
            total_raises_faced += game_raises_faced
            if agent_folded_this_game:
                agent_folds += 1
            if agent_called_after_raise_this_game:
                agent_calls_after_raise += 1
        
        # Calculate metrics
        win_rate = agent_wins / games_played if games_played > 0 else 0
        fold_rate_when_raised = agent_folds / max(total_raises_faced, 1)
        call_rate_when_raised = agent_calls_after_raise / max(total_raises_faced, 1)
        large_loss_rate = large_losses / games_played if games_played > 0 else 0
        large_win_rate = large_wins / games_played if games_played > 0 else 0
        avg_reward = total_reward / games_played if games_played > 0 else 0
        
        results[opp_name] = {
            'win_rate': win_rate,
            'fold_rate_when_raised': fold_rate_when_raised,
            'call_rate_when_raised': call_rate_when_raised,
            'large_loss_rate': large_loss_rate,
            'large_win_rate': large_win_rate,
            'avg_reward': avg_reward,
            'total_raises_faced': total_raises_faced,
            'games_played': games_played
        }
        
        print(f"    Win Rate: {win_rate:.1%}, Avg Reward: {avg_reward:.2f}")
        if total_raises_faced > 0:
            print(f"    Fold Rate when Raised: {fold_rate_when_raised:.1%}")
    
    return results

def test_head_to_head_all_models():
    """Test all models against each other in head-to-head matches"""
    
    models = {
        'original': ("models/poker_master_dueling_FINAL_MASTER.pth", "Original_Model"),
        'fold_aware': ("models/fold_master_v1_FINAL.pth", "Fold_Aware_Model"),
        'mixed': ("models/mixed_opponents_master_FINAL.pth", "Mixed_Opponents_Model")
    }
    
    # Load all models
    agents = {}
    for key, (path, name) in models.items():
        agent = DQNAgent(name=name, use_dueling=True, use_prioritized_replay=True)
        if agent.load_model(path):
            agent.set_evaluation_mode()
            agents[key] = agent
        else:
            print(f"❌ Failed to load {name}")
            return None
    
    print("🥊 Head-to-Head Tournament")
    
    results = {}
    num_games = 100  # More games for better line graphs
    
    # Test all pairs
    for model1_key, agent1 in agents.items():
        for model2_key, agent2 in agents.items():
            if model1_key >= model2_key:  # Avoid duplicates and self-play
                continue
            
            print(f"  {agent1.name} vs {agent2.name}...")
            
            agent1_wins = 0
            agent2_wins = 0
            ties = 0
            agent1_total_reward = 0
            agent2_total_reward = 0
            
            # Track game-by-game rewards for line plots
            agent1_game_rewards = []
            agent2_game_rewards = []
            
            for game in range(num_games):
                env = LeducRLEnvironment()
                state = env.reset()
                done = False
                
                while not done:
                    current_player = env.get_current_player()
                    
                    if current_player == 0:  # Agent1
                        game_info = env.get_game_info()
                        valid_actions = env.game.get_valid_actions(0)
                        
                        if valid_actions:
                            action = agent1.get_action(game_info, valid_actions)
                            action_idx = env._action_to_index(action)
                            next_state, reward, done, _ = env.step(action_idx)
                            
                            if done:
                                agent1_reward = reward
                                agent1_total_reward += agent1_reward
                                agent2_total_reward -= agent1_reward
                                
                                agent1_game_rewards.append(agent1_reward)
                                agent2_game_rewards.append(-agent1_reward)
                                
                                if agent1_reward > 0:
                                    agent1_wins += 1
                                elif agent1_reward < 0:
                                    agent2_wins += 1
                                else:
                                    ties += 1
                    else:  # Agent2
                        game_info = env.get_game_info()
                        valid_actions = env.game.get_valid_actions(1)
                        
                        if valid_actions:
                            action = agent2.get_action(game_info, valid_actions)
                            action_idx = env._action_to_index(action)
                            next_state, _, done, _ = env.step(action_idx)
                            
                            if done:
                                final_rewards = env._calculate_final_rewards()
                                agent1_reward = final_rewards[0]
                                agent1_total_reward += agent1_reward
                                agent2_total_reward -= agent1_reward
                                
                                agent1_game_rewards.append(agent1_reward)
                                agent2_game_rewards.append(-agent1_reward)
                                
                                if agent1_reward > 0:
                                    agent1_wins += 1
                                elif agent1_reward < 0:
                                    agent2_wins += 1
                                else:
                                    ties += 1
            
            matchup_key = f"{model1_key}_vs_{model2_key}"
            results[matchup_key] = {
                'agent1_name': agent1.name,
                'agent2_name': agent2.name,
                'agent1_wins': agent1_wins,
                'agent2_wins': agent2_wins,
                'ties': ties,
                'agent1_win_rate': agent1_wins / num_games,
                'agent2_win_rate': agent2_wins / num_games,
                'tie_rate': ties / num_games,
                'agent1_avg_reward': agent1_total_reward / num_games,
                'agent2_avg_reward': agent2_total_reward / num_games,
                'agent1_game_rewards': agent1_game_rewards,
                'agent2_game_rewards': agent2_game_rewards
            }
    
    return results

def create_final_comprehensive_dashboard():
    """Create the final comprehensive dashboard"""
    
    print("🎯 CREATING FINAL COMPREHENSIVE DASHBOARD")
    print("=" * 60)
    
    # Test all three models
    original_results = test_model_performance(
        "models/poker_master_dueling_FINAL_MASTER.pth",
        "Original_Model"
    )
    
    fold_results = test_model_performance(
        "models/fold_master_v1_FINAL.pth", 
        "Fold_Aware_Model"
    )
    
    mixed_results = test_model_performance(
        "models/mixed_opponents_master_FINAL.pth",
        "Mixed_Opponents_Model"
    )
    
    # Head-to-head tournament
    head_to_head_results = test_head_to_head_all_models()
    
    if not all([original_results, fold_results, mixed_results, head_to_head_results]):
        print("❌ Failed to load all models")
        return
    
    # Create comprehensive dashboard with additional line graphs
    fig, axes = plt.subplots(3, 3, figsize=(24, 18))
    fig.suptitle('Leduc Hold\'em RL: Final Training Results - All Models Comparison', fontsize=20, fontweight='bold')
    
    # 1. Win Rate Comparison (All three models)
    models = ['Original\nModel', 'Fold-Aware\nModel', 'Mixed-Opponents\nModel']
    
    random_wins = [original_results['random']['win_rate'] * 100, 
                   fold_results['random']['win_rate'] * 100,
                   mixed_results['random']['win_rate'] * 100]
    aggressive_wins = [original_results['aggressive']['win_rate'] * 100, 
                      fold_results['aggressive']['win_rate'] * 100,
                      mixed_results['aggressive']['win_rate'] * 100]
    conservative_wins = [original_results['conservative']['win_rate'] * 100, 
                        fold_results['conservative']['win_rate'] * 100,
                        mixed_results['conservative']['win_rate'] * 100]
    
    x = np.arange(len(models))
    width = 0.25
    
    bars1 = axes[0,0].bar(x - width, random_wins, width, label='vs Random', color='skyblue', alpha=0.8)
    bars2 = axes[0,0].bar(x, aggressive_wins, width, label='vs Aggressive', color='coral', alpha=0.8)
    bars3 = axes[0,0].bar(x + width, conservative_wins, width, label='vs Conservative', color='lightgreen', alpha=0.8)
    
    axes[0,0].set_title('Win Rates vs Different Opponents', fontweight='bold', fontsize=14)
    axes[0,0].set_ylabel('Win Rate (%)')
    axes[0,0].set_xticks(x)
    axes[0,0].set_xticklabels(models, fontsize=10)
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                axes[0,0].annotate(f'{height:.0f}%', 
                                  xy=(bar.get_x() + bar.get_width()/2, height),
                                  xytext=(0, 3), textcoords="offset points", 
                                  ha='center', va='bottom', fontsize=9)
    
    # 2. Fold Behavior Comparison (Key behavioral insight)
    fold_rates = [
        original_results['aggressive']['fold_rate_when_raised'] * 100,
        fold_results['aggressive']['fold_rate_when_raised'] * 100,
        mixed_results['aggressive']['fold_rate_when_raised'] * 100
    ]
    
    bars = axes[0,1].bar(models, fold_rates, color=['#ff6b6b', '#4ecdc4', '#45b7d1'], alpha=0.8)
    axes[0,1].set_title('Fold Rate vs Aggressive Opponents', fontweight='bold', fontsize=14)
    axes[0,1].set_ylabel('Fold Rate (%)')
    axes[0,1].grid(True, alpha=0.3)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        axes[0,1].annotate(f'{height:.1f}%', 
                          xy=(bar.get_x() + bar.get_width()/2, height),
                          xytext=(0, 3), textcoords="offset points", 
                          ha='center', va='bottom', fontweight='bold')
    
    # 3. Head-to-Head Tournament Results
    axes[0,2].axis('off')
    axes[0,2].set_title('Head-to-Head Tournament Results', fontweight='bold', fontsize=14)
    
    total_head_to_head_games = 100  # from head_to_head function
    tournament_text = f"Win Rates ({total_head_to_head_games} games each):\n\n"
    y_pos = 0.9
    
    for matchup, result in head_to_head_results.items():
        agent1_wr = result['agent1_win_rate']
        agent2_wr = result['agent2_win_rate']
        tie_rate = result['tie_rate']
        
        # Shorten names for display
        name1 = result['agent1_name'].replace('_Model', '').replace('_', ' ')
        name2 = result['agent2_name'].replace('_Model', '').replace('_', ' ')
        
        text = f"{name1}: {agent1_wr:.1%}\n{name2}: {agent2_wr:.1%}\nTies: {tie_rate:.1%}"
        
        # Color based on who wins
        color = '#ff6b6b' if agent1_wr > agent2_wr else '#4ecdc4' if agent2_wr > agent1_wr else '#95a5a6'
        
        axes[0,2].text(0.05, y_pos, f"{name1} vs {name2}:", 
                      fontweight='bold', fontsize=11, transform=axes[0,2].transAxes)
        axes[0,2].text(0.05, y_pos - 0.15, text, 
                      fontsize=10, transform=axes[0,2].transAxes, color=color)
        y_pos -= 0.35
    
    # Add 3 line graphs showing cumulative pot amounts over 100 games
    # Each player starts with 100 tokens
    starting_tokens = 100
    
    # Graph 1: Fold-Aware vs Original (switched order to match actual keys)
    fold_vs_original = head_to_head_results['fold_aware_vs_original']
    cumulative_1 = starting_tokens + np.cumsum(fold_vs_original['agent1_game_rewards'])
    cumulative_2 = starting_tokens + np.cumsum(fold_vs_original['agent2_game_rewards'])
    
    axes[1,0].plot(range(1, 101), cumulative_1, label=f"Fold-Aware Model (WR: {fold_vs_original['agent1_win_rate']:.1%})", 
                   color='#4ecdc4', linewidth=2)
    axes[1,0].plot(range(1, 101), cumulative_2, label=f"Original Model (WR: {fold_vs_original['agent2_win_rate']:.1%})", 
                   color='#ff6b6b', linewidth=2)
    axes[1,0].set_title('Cumulative Tokens: Fold-Aware vs Original', fontweight='bold', fontsize=12)
    axes[1,0].set_xlabel('Game Number')
    axes[1,0].set_ylabel('Cumulative Tokens')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)
    axes[1,0].axhline(y=starting_tokens, color='black', linestyle='--', alpha=0.5, linewidth=0.8, label='Starting Amount')
    
    # Graph 2: Fold-Aware vs Mixed-Opponents
    fold_vs_mixed = head_to_head_results['fold_aware_vs_mixed']
    cumulative_3 = starting_tokens + np.cumsum(fold_vs_mixed['agent1_game_rewards'])
    cumulative_4 = starting_tokens + np.cumsum(fold_vs_mixed['agent2_game_rewards'])
    
    axes[1,1].plot(range(1, 101), cumulative_3, label=f"Fold-Aware Model (WR: {fold_vs_mixed['agent1_win_rate']:.1%})", 
                   color='#4ecdc4', linewidth=2)
    axes[1,1].plot(range(1, 101), cumulative_4, label=f"Mixed-Opponents Model (WR: {fold_vs_mixed['agent2_win_rate']:.1%})", 
                   color='#45b7d1', linewidth=2)
    axes[1,1].set_title('Cumulative Tokens: Fold-Aware vs Mixed-Opponents', fontweight='bold', fontsize=12)
    axes[1,1].set_xlabel('Game Number')
    axes[1,1].set_ylabel('Cumulative Tokens')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)
    axes[1,1].axhline(y=starting_tokens, color='black', linestyle='--', alpha=0.5, linewidth=0.8)
    
    # Graph 3: Mixed-Opponents vs Original
    mixed_vs_original = head_to_head_results['mixed_vs_original']
    cumulative_5 = starting_tokens + np.cumsum(mixed_vs_original['agent1_game_rewards'])
    cumulative_6 = starting_tokens + np.cumsum(mixed_vs_original['agent2_game_rewards'])
    
    axes[1,2].plot(range(1, 101), cumulative_5, label=f"Mixed-Opponents Model (WR: {mixed_vs_original['agent1_win_rate']:.1%})", 
                   color='#45b7d1', linewidth=2)
    axes[1,2].plot(range(1, 101), cumulative_6, label=f"Original Model (WR: {mixed_vs_original['agent2_win_rate']:.1%})", 
                   color='#ff6b6b', linewidth=2)
    axes[1,2].set_title('Cumulative Tokens: Mixed-Opponents vs Original', fontweight='bold', fontsize=12)
    axes[1,2].set_xlabel('Game Number')
    axes[1,2].set_ylabel('Cumulative Tokens')
    axes[1,2].legend()
    axes[1,2].grid(True, alpha=0.3)
    axes[1,2].axhline(y=starting_tokens, color='black', linestyle='--', alpha=0.5, linewidth=0.8)
    
    # 4. Average Reward Comparison
    opponents_list = ['Random', 'Aggressive', 'Conservative']
    original_rewards = [original_results[opp.lower()]['avg_reward'] for opp in opponents_list]
    fold_rewards = [fold_results[opp.lower()]['avg_reward'] for opp in opponents_list]
    mixed_rewards = [mixed_results[opp.lower()]['avg_reward'] for opp in opponents_list]
    
    x = np.arange(len(opponents_list))
    width = 0.25
    
    bars1 = axes[2,0].bar(x - width, original_rewards, width, label='Original', color='#ff6b6b', alpha=0.7)
    bars2 = axes[2,0].bar(x, fold_rewards, width, label='Fold-Aware', color='#4ecdc4', alpha=0.7)
    bars3 = axes[2,0].bar(x + width, mixed_rewards, width, label='Mixed-Opponents', color='#45b7d1', alpha=0.7)
    
    axes[2,0].set_title('Average Reward per Game', fontweight='bold', fontsize=14)
    axes[2,0].set_ylabel('Average Reward (tokens)')
    axes[2,0].set_xticks(x)
    axes[2,0].set_xticklabels(opponents_list)
    axes[2,0].legend()
    axes[2,0].grid(True, alpha=0.3)
    axes[2,0].axhline(y=0, color='black', linestyle='-', alpha=0.5, linewidth=0.8)
    
    # 5. Model Evolution Timeline
    axes[2,1].axis('off')
    axes[2,1].set_title('Model Evolution & Key Achievements', fontweight='bold', fontsize=14)
    
    # Calculate actual fold rates for evolution text
    original_fold_rate = original_results['aggressive']['fold_rate_when_raised'] * 100
    fold_aware_fold_rate = fold_results['aggressive']['fold_rate_when_raised'] * 100
    mixed_fold_rate = mixed_results['aggressive']['fold_rate_when_raised'] * 100
    
    evolution_text = f"""
Model Evolution Timeline:

1️⃣ Original Model (Calling Station)
• High win rates but poor poker behavior
• Rarely folds to raises ({original_fold_rate:.1f}% fold rate)
• Classic "calling station" problem

2️⃣ Fold-Aware Model
• Learned strategic folding ({fold_aware_fold_rate:.1f}% fold rate)
• Better poker behavior vs aggressive opponents
• Addressed calling station issue

3️⃣ Mixed-Opponents Model
• Trained against diverse opponent types ({mixed_fold_rate:.1f}% fold rate)
• Balanced strategy across different playstyles
• Curriculum learning approach

Key Insights:
• Behavioral improvement ≠ Higher win rate
• Strategic folding is crucial in poker
• Mixed training creates more robust agents
"""
    
    axes[2,1].text(0.05, 0.95, evolution_text, fontsize=10, 
                  transform=axes[2,1].transAxes, verticalalignment='top',
                  fontfamily='monospace')
    
    # 6. Technical Summary & Final Results
    axes[2,2].axis('off')
    axes[2,2].set_title('Final Results Summary', fontweight='bold', fontsize=14)
    
    # Calculate key improvements
    fold_improvement_1 = fold_results['aggressive']['fold_rate_when_raised'] - original_results['aggressive']['fold_rate_when_raised']
    fold_improvement_2 = mixed_results['aggressive']['fold_rate_when_raised'] - original_results['aggressive']['fold_rate_when_raised']
    
    # Calculate additional metrics for summary
    total_games_evaluated = 100  # num_games from function
    
    summary_text = f"""
Final Model Comparison:

Performance vs Aggressive Opponents:
• Original: {original_results['aggressive']['win_rate']:.1%} wins, {original_results['aggressive']['fold_rate_when_raised']:.1%} fold rate
• Fold-Aware: {fold_results['aggressive']['win_rate']:.1%} wins, {fold_results['aggressive']['fold_rate_when_raised']:.1%} fold rate
• Mixed-Opponents: {mixed_results['aggressive']['win_rate']:.1%} wins, {mixed_results['aggressive']['fold_rate_when_raised']:.1%} fold rate

Behavioral Improvements:
• Fold-Aware: +{fold_improvement_1:.1%} fold rate improvement
• Mixed-Opponents: +{fold_improvement_2:.1%} fold rate improvement

Technical Details:
• Architecture: Dueling DQN + Prioritized Replay
• Environment: Leduc Hold'em (simplified poker)
• Evaluation: {total_games_evaluated} games per opponent type
• Head-to-Head: {total_head_to_head_games} games per matchup
• Training: Curriculum learning with mixed opponents

Main Achievement:
Successfully trained AI agents with improved 
poker strategy and behavioral diversity.
"""
    
    axes[2,2].text(0.05, 0.95, summary_text, fontsize=9, 
                  transform=axes[2,2].transAxes, verticalalignment='top',
                  fontfamily='monospace')
    
    plt.tight_layout()
    plt.savefig('final_training_results_dashboard.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("\n✅ Final comprehensive dashboard created!")
    print("📊 Key Results:")
    print(f"   Original model fold rate vs aggressive: {original_results['aggressive']['fold_rate_when_raised']:.1%}")
    print(f"   Fold-aware model fold rate vs aggressive: {fold_results['aggressive']['fold_rate_when_raised']:.1%}")
    print(f"   Mixed-opponents model fold rate vs aggressive: {mixed_results['aggressive']['fold_rate_when_raised']:.1%}")
    print(f"   Total behavioral improvement: +{fold_improvement_2:.1%}")
    
    # Print head-to-head summary
    print("\n🥊 Head-to-Head Summary:")
    for matchup, result in head_to_head_results.items():
        name1 = result['agent1_name'].replace('_Model', '').replace('_', ' ')
        name2 = result['agent2_name'].replace('_Model', '').replace('_', ' ')
        print(f"   {name1} vs {name2}: {result['agent1_win_rate']:.1%} - {result['agent2_win_rate']:.1%}")

if __name__ == "__main__":
    create_final_comprehensive_dashboard()