import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
import sys
import os

# Add the src directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from game.engine import LeducGame
from game.core import Action
from agents.base import Agent


class LeducHoldemEnv(gym.Env):
    metadata = {"render.modes": ["human"]}
    
    def __init__(self):
        super().__init__()
        
        # Action space: 0=FOLD, 1=CALL_CHECK, 2=RAISE
        self.action_space = spaces.Discrete(3)
        
        # Observation space: 12-dimensional as defined in project overview
        # [player_hand(3), community_card(3), betting_history(6)]
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(12,), dtype=np.float32
        )
        
        self.game = LeducGame()
        self.agents: List[Optional[Agent]] = [None, None]
        self.current_episode_data = []
        
    def set_agents(self, agent1: Optional[Agent] = None, agent2: Optional[Agent] = None):
        self.agents[0] = agent1
        self.agents[1] = agent2
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        if seed is not None:
            np.random.seed(seed)
        
        info = self.game.reset()
        self.current_episode_data = []
        
        # Reset agents
        for agent in self.agents:
            if agent:
                agent.reset()
        
        # Get observation for current player
        current_player = info["current_player"]
        observation = np.array(self.game.state.get_observation(current_player), dtype=np.float32)
        
        return observation, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        # Convert int action to Action enum
        action_enum = Action(action)
        
        # Execute action in game
        info, reward, done, extra_info = self.game.step(action_enum)
        
        # Store experience data
        self.current_episode_data.append({
            "observation": self.game.state.get_observation(self.game.state.current_player),
            "action": action,
            "reward": reward,
            "info": info.copy()
        })
        
        # Handle multi-agent scenario if agents are present
        if not done and len(self.agents) == 2:
            current_player = info["current_player"]
            agent = self.agents[current_player]
            
            if agent and hasattr(agent, 'get_action'):
                valid_actions = [Action[name] for name in info["valid_actions"]]
                agent_action = agent.get_action(info, valid_actions)
                
                # Execute agent action
                info, agent_reward, done, extra_info = self.game.step(agent_action)
                
                # Let agent observe result
                agent.observe_result(info, agent_reward, done)
        
        # Get next observation
        if not done:
            current_player = info["current_player"]
            observation = np.array(self.game.state.get_observation(current_player), dtype=np.float32)
        else:
            # Terminal state - return zero observation
            observation = np.zeros(12, dtype=np.float32)
        
        return observation, reward, done, False, info
    
    def render(self, mode: str = "human") -> Optional[str]:
        info = self.game._get_game_info()
        
        output = []
        output.append(f"\n=== Leduc Hold'em - Round {info['round']} ===")
        output.append(f"Pot: {info['pot']} tokens")
        
        if info['community_card']:
            output.append(f"Community Card: {info['community_card']}")
        
        output.append("\nPlayers:")
        for i, player_info in enumerate(info['players']):
            status = " (FOLDED)" if player_info['folded'] else ""
            current = " <-- CURRENT" if i == info['current_player'] and not info['is_terminal'] else ""
            output.append(f"  {player_info['name']}: {player_info['tokens']} tokens, "
                         f"Hand: {player_info['hand']}, Bet this round: {player_info['bet_this_round']}{status}{current}")
        
        if info['betting_history']:
            output.append(f"\nBetting History: {' -> '.join(info['betting_history'])}")
        
        if not info['is_terminal']:
            output.append(f"Valid Actions: {info['valid_actions']}")
        else:
            output.append("\nGAME OVER")
        
        render_str = "\n".join(output)
        
        if mode == "human":
            print(render_str)
        
        return render_str
    
    def get_episode_data(self) -> List[Dict]:
        return self.current_episode_data.copy()
    
    def close(self):
        pass


class MultiAgentLeducEnv:
    def __init__(self, num_players: int = 2):
        if num_players != 2:
            raise ValueError("Leduc Hold'em only supports 2 players")
        
        self.num_players = num_players
        self.envs = [LeducHoldemEnv() for _ in range(num_players)]
        
        # Share the same game instance across environments
        shared_game = LeducGame()
        for env in self.envs:
            env.game = shared_game
    
    def reset(self, seed: Optional[int] = None) -> List[np.ndarray]:
        observations = []
        info = self.envs[0].game.reset()
        
        for i, env in enumerate(self.envs):
            obs = np.array(env.game.state.get_observation(i), dtype=np.float32)
            observations.append(obs)
        
        return observations
    
    def step(self, actions: List[int]) -> Tuple[List[np.ndarray], List[float], List[bool], List[Dict]]:
        # In Leduc, only one player acts at a time
        current_player = self.envs[0].game.state.current_player
        action = actions[current_player]
        
        # Execute action
        obs, reward, done, truncated, info = self.envs[current_player].step(action)
        
        # Create observations and rewards for all players
        observations = []
        rewards = [0.0, 0.0]
        dones = [done, done]
        infos = [info, info]
        
        if done:
            # Game ended - distribute final rewards
            final_info = self.envs[0].game._get_game_info()
            # Rewards are calculated in the game engine
            rewards = [reward if i == current_player else -reward for i in range(2)]
        else:
            rewards[current_player] = reward
        
        # Get observations for both players
        for i in range(self.num_players):
            obs_i = np.array(self.envs[0].game.state.get_observation(i), dtype=np.float32)
            observations.append(obs_i)
        
        return observations, rewards, dones, infos