import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Any, Optional
import logging
import json
from datetime import datetime
import sys

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from agents.dqn_agent import DQNAgent
from agents.random_agent import RandomAgent, HeuristicAgent
from agents.rl_environment import LeducRLEnvironment, MultiAgentLeducEnvironment


class LeducEvaluator:
    def __init__(self, results_dir: str = "evaluation_results"):
        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)
        
        # Setup logging
        log_file = os.path.join(results_dir, "evaluation.log")
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def evaluate_single_agent(self, 
                             agent: DQNAgent, 
                             opponents: Dict[str, Any],
                             episodes_per_opponent: int = 1000,
                             save_results: bool = True) -> Dict[str, Any]:
        
        self.logger.info(f"Evaluating agent {agent.name} against {len(opponents)} opponents")
        
        results = {
            'agent_name': agent.name,
            'evaluation_timestamp': datetime.now().isoformat(),
            'episodes_per_opponent': episodes_per_opponent,
            'opponents': {}
        }
        
        # Set agent to evaluation mode (no exploration)
        original_epsilon = agent.epsilon
        agent.set_evaluation_mode()
        
        for opponent_name, opponent in opponents.items():
            self.logger.info(f"Evaluating against {opponent_name}...")
            
            opponent_results = self._evaluate_head_to_head(
                agent, opponent, episodes_per_opponent
            )
            
            results['opponents'][opponent_name] = opponent_results
            
            self.logger.info(f"Results vs {opponent_name}: "
                           f"Win Rate: {opponent_results['win_rate']:.3f}, "
                           f"Avg Reward: {opponent_results['avg_reward']:.2f}")
        
        # Restore original epsilon
        agent.epsilon = original_epsilon
        
        # Calculate overall statistics
        results['overall_stats'] = self._calculate_overall_stats(results)
        
        if save_results:
            self._save_evaluation_results(results)
            self._plot_evaluation_results(results)
        
        return results
    
    def compare_agents(self,
                      agents: Dict[str, DQNAgent],
                      episodes_per_matchup: int = 500,
                      include_baselines: bool = True,
                      save_results: bool = True) -> Dict[str, Any]:
        
        self.logger.info(f"Comparing {len(agents)} agents in round-robin tournament")
        
        # Add baseline opponents if requested
        all_opponents = agents.copy()
        
        if include_baselines:
            all_opponents['Random'] = RandomAgent("Random")
            all_opponents['Conservative'] = HeuristicAgent("Conservative", aggression=0.3)
            all_opponents['Aggressive'] = HeuristicAgent("Aggressive", aggression=0.8)
        
        results = {
            'tournament_timestamp': datetime.now().isoformat(),
            'episodes_per_matchup': episodes_per_matchup,
            'participants': list(all_opponents.keys()),
            'matchups': {},
            'leaderboard': []
        }
        
        # Set all DQN agents to evaluation mode
        original_epsilons = {}
        for name, agent in agents.items():
            if isinstance(agent, DQNAgent):
                original_epsilons[name] = agent.epsilon
                agent.set_evaluation_mode()
        
        # Round-robin tournament
        for i, (agent1_name, agent1) in enumerate(all_opponents.items()):
            for j, (agent2_name, agent2) in enumerate(all_opponents.items()):
                if i >= j:  # Avoid duplicates and self-play
                    continue
                
                self.logger.info(f"Matchup: {agent1_name} vs {agent2_name}")
                
                # Play games with agent1 as player 0
                results1 = self._evaluate_head_to_head(agent1, agent2, episodes_per_matchup // 2)
                
                # Play games with agent2 as player 0  
                results2 = self._evaluate_head_to_head(agent2, agent1, episodes_per_matchup // 2)
                
                # Combine results
                matchup_key = f"{agent1_name}_vs_{agent2_name}"
                results['matchups'][matchup_key] = {
                    'agent1': agent1_name,
                    'agent2': agent2_name,
                    'agent1_win_rate': (results1['wins'] + (episodes_per_matchup // 2 - results2['wins'])) / episodes_per_matchup,
                    'agent2_win_rate': (results2['wins'] + (episodes_per_matchup // 2 - results1['wins'])) / episodes_per_matchup,
                    'tie_rate': (results1['ties'] + results2['ties']) / episodes_per_matchup,
                    'agent1_avg_reward': (results1['total_reward'] - results2['total_reward']) / episodes_per_matchup,
                    'total_games': episodes_per_matchup
                }
        
        # Restore original epsilons
        for name, epsilon in original_epsilons.items():
            agents[name].epsilon = epsilon
        
        # Calculate leaderboard
        results['leaderboard'] = self._calculate_leaderboard(results)
        
        if save_results:
            self._save_tournament_results(results)
            self._plot_tournament_results(results)
        
        return results
    
    def analyze_agent_behavior(self,
                              agent: DQNAgent,
                              episodes: int = 1000,
                              save_analysis: bool = True) -> Dict[str, Any]:
        
        self.logger.info(f"Analyzing behavior of agent {agent.name}")
        
        # Set to evaluation mode
        original_epsilon = agent.epsilon
        agent.set_evaluation_mode()
        
        env = LeducRLEnvironment()
        opponent = RandomAgent("Random_Analyst")
        
        # Collect behavioral data
        action_counts = {'FOLD': 0, 'CALL_CHECK': 0, 'RAISE': 0}
        position_actions = {'round_1': {'FOLD': 0, 'CALL_CHECK': 0, 'RAISE': 0},
                           'round_2': {'FOLD': 0, 'CALL_CHECK': 0, 'RAISE': 0}}
        q_values = []
        game_lengths = []
        rewards = []
        
        for episode in range(episodes):
            state = env.reset()
            episode_reward = 0
            episode_length = 0
            done = False
            
            while not done:
                current_player = env.get_current_player()
                
                if current_player == 0:  # Agent's turn
                    game_info = env.get_game_info()
                    valid_actions = env.game.get_valid_actions(0)
                    
                    if valid_actions:
                        # Get Q-values for analysis
                        state_vec = agent._extract_state(game_info)
                        q_vals = agent._get_q_values(state_vec)
                        q_values.append(q_vals.copy())
                        
                        action = agent.get_action(game_info, valid_actions)
                        action_idx = env._action_to_index(action)
                        
                        # Record action statistics
                        action_name = action.name
                        action_counts[action_name] += 1
                        
                        round_key = f"round_{game_info['round']}"
                        if round_key in position_actions:
                            position_actions[round_key][action_name] += 1
                        
                        next_state, reward, done, _ = env.step(action_idx)
                        episode_reward += reward
                        episode_length += 1
                else:  # Opponent's turn
                    game_info = env.get_game_info()
                    valid_actions = env.game.get_valid_actions(1)
                    
                    if valid_actions:
                        action = opponent.get_action(game_info, valid_actions)
                        action_idx = env._action_to_index(action)
                        next_state, _, done, _ = env.step(action_idx)
            
            rewards.append(episode_reward)
            game_lengths.append(episode_length)
        
        # Restore epsilon
        agent.epsilon = original_epsilon
        
        # Analyze collected data
        analysis_results = {
            'agent_name': agent.name,
            'analysis_timestamp': datetime.now().isoformat(),
            'episodes_analyzed': episodes,
            'action_distribution': {
                action: count / sum(action_counts.values()) 
                for action, count in action_counts.items()
            },
            'position_behavior': {
                round_name: {
                    action: count / sum(round_actions.values()) if sum(round_actions.values()) > 0 else 0
                    for action, count in round_actions.items()
                }
                for round_name, round_actions in position_actions.items()
            },
            'performance_metrics': {
                'avg_reward': np.mean(rewards),
                'win_rate': sum(1 for r in rewards if r > 0) / len(rewards),
                'avg_game_length': np.mean(game_lengths),
                'reward_std': np.std(rewards)
            },
            'q_value_stats': {
                'avg_q_values': np.mean(q_values, axis=0).tolist() if q_values else [0, 0, 0],
                'q_value_std': np.std(q_values, axis=0).tolist() if q_values else [0, 0, 0]
            }
        }
        
        if save_analysis:
            self._save_behavior_analysis(analysis_results)
            self._plot_behavior_analysis(analysis_results)
        
        return analysis_results
    
    def _evaluate_head_to_head(self, agent1, agent2, episodes: int) -> Dict[str, Any]:
        env = LeducRLEnvironment()
        
        wins = 0
        ties = 0  
        total_reward = 0
        game_lengths = []
        rewards = []
        
        for episode in range(episodes):
            state = env.reset()
            episode_reward = 0
            episode_length = 0
            done = False
            
            while not done:
                current_player = env.get_current_player()
                
                if current_player == 0:  # Agent1 (being evaluated)
                    game_info = env.get_game_info()
                    valid_actions = env.game.get_valid_actions(0)
                    
                    if valid_actions:
                        action = agent1.get_action(game_info, valid_actions)
                        action_idx = env._action_to_index(action)
                        next_state, reward, done, _ = env.step(action_idx)
                        episode_reward += reward
                        episode_length += 1
                else:  # Agent2 (opponent)
                    game_info = env.get_game_info()
                    valid_actions = env.game.get_valid_actions(1)
                    
                    if valid_actions:
                        action = agent2.get_action(game_info, valid_actions)
                        action_idx = env._action_to_index(action)
                        next_state, _, done, _ = env.step(action_idx)
            
            rewards.append(episode_reward)
            game_lengths.append(episode_length)
            total_reward += episode_reward
            
            if episode_reward > 0:
                wins += 1
            elif episode_reward == 0:
                ties += 1
        
        return {
            'wins': wins,
            'losses': episodes - wins - ties,
            'ties': ties,
            'win_rate': wins / episodes,
            'tie_rate': ties / episodes,
            'avg_reward': total_reward / episodes,
            'total_reward': total_reward,
            'avg_game_length': np.mean(game_lengths),
            'reward_std': np.std(rewards)
        }
    
    def _calculate_overall_stats(self, results: Dict[str, Any]) -> Dict[str, Any]:
        opponent_results = results['opponents']
        
        win_rates = [opp['win_rate'] for opp in opponent_results.values()]
        avg_rewards = [opp['avg_reward'] for opp in opponent_results.values()]
        
        return {
            'overall_win_rate': np.mean(win_rates),
            'overall_avg_reward': np.mean(avg_rewards),
            'win_rate_std': np.std(win_rates),
            'best_matchup': max(opponent_results.keys(), key=lambda k: opponent_results[k]['win_rate']),
            'worst_matchup': min(opponent_results.keys(), key=lambda k: opponent_results[k]['win_rate'])
        }
    
    def _calculate_leaderboard(self, results: Dict[str, Any]) -> List[Dict[str, Any]]:
        participants = results['participants']
        matchups = results['matchups']
        
        # Calculate scores for each participant
        scores = {participant: {'wins': 0, 'total_games': 0, 'total_reward': 0.0} 
                 for participant in participants}
        
        for matchup_key, matchup_data in matchups.items():
            agent1 = matchup_data['agent1']
            agent2 = matchup_data['agent2']
            total_games = matchup_data['total_games']
            
            # Calculate wins for each agent
            agent1_wins = int(matchup_data['agent1_win_rate'] * total_games)
            agent2_wins = int(matchup_data['agent2_win_rate'] * total_games)
            
            scores[agent1]['wins'] += agent1_wins
            scores[agent1]['total_games'] += total_games
            scores[agent1]['total_reward'] += matchup_data['agent1_avg_reward'] * total_games
            
            scores[agent2]['wins'] += agent2_wins
            scores[agent2]['total_games'] += total_games
            scores[agent2]['total_reward'] -= matchup_data['agent1_avg_reward'] * total_games
        
        # Create leaderboard
        leaderboard = []
        for participant, stats in scores.items():
            win_rate = stats['wins'] / stats['total_games'] if stats['total_games'] > 0 else 0
            avg_reward = stats['total_reward'] / stats['total_games'] if stats['total_games'] > 0 else 0
            
            leaderboard.append({
                'rank': 0,  # Will be set after sorting
                'agent': participant,
                'win_rate': win_rate,
                'wins': stats['wins'],
                'total_games': stats['total_games'],
                'avg_reward': avg_reward
            })
        
        # Sort by win rate (then by avg reward as tiebreaker)
        leaderboard.sort(key=lambda x: (x['win_rate'], x['avg_reward']), reverse=True)
        
        # Assign ranks
        for i, entry in enumerate(leaderboard):
            entry['rank'] = i + 1
        
        return leaderboard
    
    def _save_evaluation_results(self, results: Dict[str, Any]):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"evaluation_{results['agent_name']}_{timestamp}.json"
        filepath = os.path.join(self.results_dir, filename)
        
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        
        self.logger.info(f"Evaluation results saved: {filepath}")
    
    def _save_tournament_results(self, results: Dict[str, Any]):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"tournament_{timestamp}.json"
        filepath = os.path.join(self.results_dir, filename)
        
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        
        self.logger.info(f"Tournament results saved: {filepath}")
    
    def _save_behavior_analysis(self, results: Dict[str, Any]):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"behavior_analysis_{results['agent_name']}_{timestamp}.json"
        filepath = os.path.join(self.results_dir, filename)
        
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        
        self.logger.info(f"Behavior analysis saved: {filepath}")
    
    def _plot_evaluation_results(self, results: Dict[str, Any]):
        # Implementation for plotting evaluation results
        pass
    
    def _plot_tournament_results(self, results: Dict[str, Any]):
        # Implementation for plotting tournament results
        pass
    
    def _plot_behavior_analysis(self, results: Dict[str, Any]):
        # Implementation for plotting behavior analysis
        pass