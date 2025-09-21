import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import os
from typing import Dict, Any, List, Optional, Tuple
import sys

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from agents.base import Agent
from agents.dqn_model import DQNNetwork, DuelingDQNNetwork
from agents.replay_buffer import ReplayBuffer, PrioritizedReplayBuffer
from game.core import Action


class DQNAgent(Agent):
    def __init__(self, 
                 name: str = "DQN_Agent",
                 state_size: int = 14,
                 action_size: int = 3,
                 lr: float = 1e-3,
                 gamma: float = 0.99,
                 epsilon: float = 1.0,
                 epsilon_min: float = 0.01,
                 epsilon_decay: float = 0.995,
                 buffer_size: int = 100000,
                 batch_size: int = 64,
                 target_update: int = 1000,
                 use_dueling: bool = False,
                 use_prioritized_replay: bool = False,
                 device: Optional[str] = None):
        
        super().__init__(name)
        
        self.state_size = state_size
        self.action_size = action_size
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update = target_update
        self.use_prioritized_replay = use_prioritized_replay
        
        # Set device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        # Initialize networks
        if use_dueling:
            self.q_network = DuelingDQNNetwork(state_size, action_size).to(self.device)
            self.target_network = DuelingDQNNetwork(state_size, action_size).to(self.device)
        else:
            self.q_network = DQNNetwork(state_size, action_size).to(self.device)
            self.target_network = DQNNetwork(state_size, action_size).to(self.device)
        
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        
        # Initialize replay buffer
        if use_prioritized_replay:
            self.memory = PrioritizedReplayBuffer(buffer_size, batch_size)
        else:
            self.memory = ReplayBuffer(buffer_size, batch_size)
        
        # Update target network
        self.update_target_network()
        
        # Training metrics
        self.training_step = 0
        self.loss_history = []
        self.q_value_history = []
        
        # Episode tracking
        self.last_state = None
        self.last_action = None
        self.episode_reward = 0.0
        self.episode_steps = 0
    
    def get_action(self, game_info: Dict[str, Any], valid_actions: List[Action]) -> Action:
        if not valid_actions:
            return Action.FOLD
        
        state = self._extract_state(game_info)
        valid_action_indices = self._map_actions_to_indices(valid_actions)
        
        # Epsilon-greedy action selection
        if random.random() < self.epsilon:
            action_idx = random.choice(valid_action_indices)
        else:
            q_values = self._get_q_values(state)
            # Mask invalid actions
            masked_q_values = np.full(self.action_size, float('-inf'))
            for idx in valid_action_indices:
                masked_q_values[idx] = q_values[idx]
            action_idx = np.argmax(masked_q_values)
        
        # Store state and action for learning
        self.last_state = state
        self.last_action = action_idx
        
        return self._index_to_action(action_idx)
    
    def observe_result(self, game_info: Dict[str, Any], reward: float, done: bool):
        if self.last_state is not None and self.last_action is not None:
            next_state = self._extract_state(game_info)
            
            # Store experience
            self.memory.add(
                self.last_state,
                self.last_action,
                reward,
                next_state,
                done
            )
            
            self.episode_reward += reward
            self.episode_steps += 1
            
            # Train if enough samples
            if self.memory.is_ready():
                self._train()
            
            # Update target network periodically
            if self.training_step % self.target_update == 0:
                self.update_target_network()
            
            if done:
                self._end_episode()
    
    def _extract_state(self, game_info: Dict[str, Any]) -> np.ndarray:
        # This method should extract the 14D state from game_info
        # Player hand (3 dim); community card (3 dim); betting history (6 dim); player and opponent tokens (2 dim)
        
        # Get current player index (assume we're player 0)
        player_id = 0
        
        # Create base observation (12D) - simplified for now
        state = np.zeros(14, dtype=np.float32)
        
        # Player hand encoding (positions 0-2)
        if game_info['players'][player_id]['hand']:
            hand_str = game_info['players'][player_id]['hand']
            if hand_str:
                if hand_str[0] == 'J':
                    state[0] = 1.0
                elif hand_str[0] == 'Q':
                    state[1] = 1.0
                elif hand_str[0] == 'K':
                    state[2] = 1.0
        
        # Community card encoding (positions 3-5)
        if game_info.get('community_card'):
            comm_str = game_info['community_card']
            if comm_str[0] == 'J':
                state[3] = 1.0
            elif comm_str[0] == 'Q':
                state[4] = 1.0
            elif comm_str[0] == 'K':
                state[5] = 1.0
        
        # Betting history (positions 6-11) - simplified
        betting_history = game_info.get('betting_history', [])
        for i, action_name in enumerate(betting_history[:6]):
            if i < 6:
                if action_name == 'FOLD':
                    state[6 + i] = 0.0
                elif action_name == 'CALL_CHECK':
                    state[6 + i] = 1.0
                elif action_name == 'RAISE':
                    state[6 + i] = 2.0
        
        # Fill remaining history with -1
        for i in range(len(betting_history), 6):
            if 6 + i < 12:
                state[6 + i] = -1.0
        
        # Token information (positions 12-13)
        state[12] = game_info['players'][player_id]['tokens'] / 100.0  # Normalized
        state[13] = game_info['players'][1 - player_id]['tokens'] / 100.0  # Normalized
        
        return state
    
    def _get_q_values(self, state: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            return q_values.cpu().numpy().flatten()
    
    def _map_actions_to_indices(self, valid_actions: List[Action]) -> List[int]:
        action_map = {Action.FOLD: 0, Action.CALL_CHECK: 1, Action.RAISE: 2}
        return [action_map[action] for action in valid_actions]
    
    def _index_to_action(self, action_idx: int) -> Action:
        index_map = {0: Action.FOLD, 1: Action.CALL_CHECK, 2: Action.RAISE}
        return index_map[action_idx]
    
    def _train(self):
        if self.use_prioritized_replay:
            self._train_prioritized()
        else:
            self._train_uniform()
    
    def _train_uniform(self):
        states, actions, rewards, next_states, dones = self.memory.sample()
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.BoolTensor(dones).to(self.device)
        
        # Current Q values
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # Next Q values from target network
        next_q_values = self.target_network(next_states).max(1)[0].detach()
        target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        # Compute loss
        loss = nn.MSELoss()(current_q_values.squeeze(), target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimizer.step()
        
        # Update metrics
        self.loss_history.append(loss.item())
        avg_q_value = current_q_values.mean().item()
        self.q_value_history.append(avg_q_value)
        
        self.training_step += 1
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def _train_prioritized(self):
        states, actions, rewards, next_states, dones, indices, weights = self.memory.sample()
        
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.BoolTensor(dones).to(self.device)
        weights = torch.FloatTensor(weights).to(self.device)
        
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        next_q_values = self.target_network(next_states).max(1)[0].detach()
        target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        # Compute TD errors
        td_errors = target_q_values - current_q_values.squeeze()
        
        # Weighted loss
        loss = (weights * td_errors.pow(2)).mean()
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimizer.step()
        
        # Update priorities
        priorities = np.abs(td_errors.detach().cpu().numpy()) + 1e-6
        self.memory.update_priorities(indices, priorities)
        
        self.loss_history.append(loss.item())
        self.training_step += 1
        
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def update_target_network(self):
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def _end_episode(self):
        # Reset episode tracking
        self.last_state = None
        self.last_action = None
        self.episode_reward = 0.0
        self.episode_steps = 0
    
    def save_model(self, filepath: str):
        torch.save({
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'training_step': self.training_step,
            'loss_history': self.loss_history,
            'q_value_history': self.q_value_history
        }, filepath)
    
    def load_model(self, filepath: str):
        if os.path.exists(filepath):
            checkpoint = torch.load(filepath, map_location=self.device)
            self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
            self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.epsilon = checkpoint.get('epsilon', self.epsilon_min)
            self.training_step = checkpoint.get('training_step', 0)
            self.loss_history = checkpoint.get('loss_history', [])
            self.q_value_history = checkpoint.get('q_value_history', [])
            return True
        return False
    
    def set_evaluation_mode(self):
        self.epsilon = 0.0  # No exploration during evaluation
    
    def set_training_mode(self, epsilon: Optional[float] = None):
        if epsilon is not None:
            self.epsilon = epsilon
    
    def get_training_stats(self) -> Dict[str, Any]:
        if not self.loss_history:
            return {"avg_loss": 0.0, "avg_q_value": 0.0, "epsilon": self.epsilon, "training_steps": self.training_step}
        
        recent_losses = self.loss_history[-100:]  # Last 100 training steps
        recent_q_values = self.q_value_history[-100:]
        
        return {
            "avg_loss": np.mean(recent_losses),
            "avg_q_value": np.mean(recent_q_values),
            "epsilon": self.epsilon,
            "training_steps": self.training_step,
            "memory_size": self.memory.size()
        }