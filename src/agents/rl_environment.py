import numpy as np
from typing import Dict, Any, Tuple, List, Optional
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from game.engine import LeducGame
from game.core import Action


class LeducRLEnvironment:
    """RL environment that properly handles rewards."""
    
    def __init__(self, player_name: str = "RL_Agent", opponent_name: str = "Opponent"):
        self.game = LeducGame(player_name, opponent_name)
        self.player_id = 0  # RL agent is always player 0
        self.opponent_id = 1
        self.initial_tokens = 100
        self.state_size = 14
        self.action_size = 3
        
        self.episode_rewards = []
        self.episode_lengths = []
        self.current_episode_length = 0
        
    def reset(self) -> np.ndarray:
        game_info = self.game.reset()
        self.current_episode_length = 0
        return self._get_enhanced_state(game_info, self.player_id)
    
    def step(self, action_idx: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """Correct step implementation."""
        # Convert action index to Action enum
        action_map = {0: Action.FOLD, 1: Action.CALL_CHECK, 2: Action.RAISE}
        action = action_map[action_idx]
        
        # Execute action
        game_info, _, done, info = self.game.step(action)
        self.current_episode_length += 1
        
        # Calculate reward correctly for RL agent (player 0)
        if done:
            # Game ended - calculate final reward for RL agent
            final_rewards = self._calculate_final_rewards()
            rl_agent_reward = final_rewards[self.player_id]
        else:
            rl_agent_reward = 0.0  # No intermediate rewards
        
        # Get next state
        next_state = self._get_enhanced_state(game_info, self.player_id)
        
        # Track episode completion
        if done:
            self.episode_rewards.append(rl_agent_reward)
            self.episode_lengths.append(self.current_episode_length)
        
        return next_state, rl_agent_reward, done, info
    
    def _calculate_final_rewards(self) -> List[float]:
        """Calculate final rewards directly by looking at game state."""
        rewards = [0.0, 0.0]
        
        # Check if someone folded
        if any(self.game.state.players_folded):
            winner_id = 0 if self.game.state.players_folded[1] else 1
            loser_id = 1 - winner_id
            
            # Winner gets net gain = pot - what they contributed
            pot_amount = self.game.state.pot
            winner_contribution = self.game.state.players_total_bet[winner_id]
            loser_contribution = self.game.state.players_total_bet[loser_id]
            
            winner_net = pot_amount - winner_contribution
            loser_net = -loser_contribution  # They lose what they put in
            
            rewards[winner_id] = float(winner_net)
            rewards[loser_id] = float(loser_net)
            
        else:
            # Showdown - use game's winner determination
            winner_id = self.game._determine_winner()
            if winner_id is not None:
                # Clear winner
                loser_id = 1 - winner_id
                pot_amount = self.game.state.pot
                
                winner_contribution = self.game.state.players_total_bet[winner_id]
                loser_contribution = self.game.state.players_total_bet[loser_id]
                
                winner_net = pot_amount - winner_contribution
                loser_net = -loser_contribution
                
                rewards[winner_id] = float(winner_net)
                rewards[loser_id] = float(loser_net)
            else:
                # Tie - split pot
                pot_amount = self.game.state.pot
                split_pot = pot_amount // 2
                
                for i in range(2):
                    contribution = self.game.state.players_total_bet[i]
                    net_result = split_pot - contribution
                    rewards[i] = float(net_result)
        
        return rewards
    
    def get_valid_actions(self) -> List[int]:
        game_info = self.game._get_game_info()
        if game_info.get('is_terminal', False):
            return []
        
        valid_actions = self.game.get_valid_actions(self.player_id)
        action_indices = []
        
        for action in valid_actions:
            if action == Action.FOLD:
                action_indices.append(0)
            elif action == Action.CALL_CHECK:
                action_indices.append(1)
            elif action == Action.RAISE:
                action_indices.append(2)
        
        return action_indices
    
    def is_terminal(self) -> bool:
        return self.game.state.is_terminal()
    
    def get_current_player(self) -> int:
        return self.game.state.current_player
    
    def _get_enhanced_state(self, game_info: Dict[str, Any], player_id: int) -> np.ndarray:
        # Get base 12D observation from GameState
        base_obs = self.game.state.get_observation(player_id)
        
        # Add token information (normalized to [0, 1])
        player_tokens = game_info['players'][player_id]['tokens'] / self.initial_tokens
        opponent_tokens = game_info['players'][1 - player_id]['tokens'] / self.initial_tokens
        
        # Combine into 14D state
        enhanced_state = np.array(base_obs + [player_tokens, opponent_tokens], dtype=np.float32)
        
        return enhanced_state
    
    def get_game_info(self) -> Dict[str, Any]:
        return self.game._get_game_info()
    
    def _action_to_index(self, action: Action) -> int:
        action_map = {Action.FOLD: 0, Action.CALL_CHECK: 1, Action.RAISE: 2}
        return action_map[action]
    
    def _index_to_action(self, action_idx: int) -> Action:
        index_map = {0: Action.FOLD, 1: Action.CALL_CHECK, 2: Action.RAISE}
        return index_map[action_idx]
    
    def get_episode_stats(self) -> Dict[str, float]:
        if not self.episode_rewards:
            return {"avg_reward": 0.0, "avg_length": 0.0, "win_rate": 0.0}
        
        avg_reward = np.mean(self.episode_rewards[-100:])
        avg_length = np.mean(self.episode_lengths[-100:])
        win_rate = np.mean([r > 0 for r in self.episode_rewards[-100:]])
        
        return {
            "avg_reward": avg_reward,
            "avg_length": avg_length, 
            "win_rate": win_rate,
            "total_episodes": len(self.episode_rewards)
        }
    
    def reset_stats(self):
        self.episode_rewards.clear()
        self.episode_lengths.clear()


class MultiAgentLeducEnvironment:
    """Multi-agent environment for self-play training."""
    
    def __init__(self):
        self.game = LeducGame("Agent_1", "Agent_2")
        self.state_size = 14
        self.action_size = 3
        self.initial_tokens = 100
        
        # Track statistics for both agents
        self.agent_stats = {
            0: {"rewards": [], "wins": 0, "losses": 0, "ties": 0},
            1: {"rewards": [], "wins": 0, "losses": 0, "ties": 0}
        }
        
        self.current_episode_rewards = [0.0, 0.0]
        self.total_episodes = 0
    
    def reset(self) -> Tuple[np.ndarray, np.ndarray]:
        game_info = self.game.reset()
        self.current_episode_rewards = [0.0, 0.0]
        
        state_0 = self._get_enhanced_state(game_info, 0)
        state_1 = self._get_enhanced_state(game_info, 1)
        
        return state_0, state_1
    
    def step(self, player_id: int, action_idx: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        action_map = {0: Action.FOLD, 1: Action.CALL_CHECK, 2: Action.RAISE}
        action = action_map[action_idx]
        
        game_info, _, done, info = self.game.step(action)
        
        if done:
            # Calculate rewards for both players
            final_rewards = self._calculate_final_rewards()
            reward = final_rewards[player_id]
            self.current_episode_rewards[player_id] += reward
            self._update_stats(final_rewards)
        else:
            reward = 0.0
        
        next_state = self._get_enhanced_state(game_info, player_id)
        
        return next_state, reward, done, info
    
    def _calculate_final_rewards(self) -> List[float]:
        """Calculate final rewards using same logic as LeducRLEnvironment."""
        rewards = [0.0, 0.0]
        
        if any(self.game.state.players_folded):
            winner_id = 0 if self.game.state.players_folded[1] else 1
            loser_id = 1 - winner_id
            
            pot_amount = self.game.state.pot
            winner_contribution = self.game.state.players_total_bet[winner_id]
            loser_contribution = self.game.state.players_total_bet[loser_id]
            
            winner_net = pot_amount - winner_contribution
            loser_net = -loser_contribution
            
            rewards[winner_id] = float(winner_net)
            rewards[loser_id] = float(loser_net)
            
        else:
            # Showdown
            winner_id = self.game._determine_winner()
            if winner_id is not None:
                loser_id = 1 - winner_id
                pot_amount = self.game.state.pot
                
                winner_contribution = self.game.state.players_total_bet[winner_id]
                loser_contribution = self.game.state.players_total_bet[loser_id]
                
                winner_net = pot_amount - winner_contribution
                loser_net = -loser_contribution
                
                rewards[winner_id] = float(winner_net)
                rewards[loser_id] = float(loser_net)
            else:
                # Tie
                pot_amount = self.game.state.pot
                split_pot = pot_amount // 2
                
                for i in range(2):
                    contribution = self.game.state.players_total_bet[i]
                    net_result = split_pot - contribution
                    rewards[i] = float(net_result)
        
        return rewards
    
    def get_current_player(self) -> int:
        return self.game.state.current_player
    
    def get_valid_actions(self, player_id: int) -> List[int]:
        if self.game.state.is_terminal():
            return []
        
        valid_actions = self.game.get_valid_actions(player_id)
        action_indices = []
        
        for action in valid_actions:
            if action == Action.FOLD:
                action_indices.append(0)
            elif action == Action.CALL_CHECK:
                action_indices.append(1)
            elif action == Action.RAISE:
                action_indices.append(2)
        
        return action_indices
    
    def is_terminal(self) -> bool:
        return self.game.state.is_terminal()
    
    def _get_enhanced_state(self, game_info: Dict[str, Any], player_id: int) -> np.ndarray:
        base_obs = self.game.state.get_observation(player_id)
        
        player_tokens = game_info['players'][player_id]['tokens'] / self.initial_tokens
        opponent_tokens = game_info['players'][1 - player_id]['tokens'] / self.initial_tokens
        
        enhanced_state = np.array(base_obs + [player_tokens, opponent_tokens], dtype=np.float32)
        return enhanced_state
    
    def _update_stats(self, episode_rewards: List[float]):
        self.total_episodes += 1
        
        for i, reward in enumerate(episode_rewards):
            self.agent_stats[i]["rewards"].append(reward)
            
            if reward > 0:
                self.agent_stats[i]["wins"] += 1
            elif reward < 0:
                self.agent_stats[i]["losses"] += 1
            else:
                self.agent_stats[i]["ties"] += 1
    
    def get_stats(self) -> Dict[str, Any]:
        stats = {}
        for agent_id in [0, 1]:
            agent_data = self.agent_stats[agent_id]
            total_games = len(agent_data["rewards"])
            
            if total_games > 0:
                stats[f"agent_{agent_id}"] = {
                    "avg_reward": np.mean(agent_data["rewards"][-100:]),
                    "win_rate": agent_data["wins"] / total_games,
                    "total_games": total_games,
                    "wins": agent_data["wins"],
                    "losses": agent_data["losses"],
                    "ties": agent_data["ties"]
                }
            else:
                stats[f"agent_{agent_id}"] = {
                    "avg_reward": 0.0,
                    "win_rate": 0.0,
                    "total_games": 0,
                    "wins": 0,
                    "losses": 0,
                    "ties": 0
                }
        
        return stats
    
    def _action_to_index(self, action: Action) -> int:
        action_map = {Action.FOLD: 0, Action.CALL_CHECK: 1, Action.RAISE: 2}
        return action_map[action]
    
    def _index_to_action(self, action_idx: int) -> Action:
        index_map = {0: Action.FOLD, 1: Action.CALL_CHECK, 2: Action.RAISE}
        return index_map[action_idx]