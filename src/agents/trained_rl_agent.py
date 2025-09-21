import os
import torch
from typing import Dict, Any, List, Optional
import sys

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from agents.base import Agent
from agents.dqn_agent import DQNAgent
from game.core import Action


class TrainedRLAgent(Agent):
    """Wrapper for trained DQN agents to be used in the UI."""
    
    def __init__(self, 
                 name: str = "RL Agent",
                 model_path: Optional[str] = None,
                 use_dueling: bool = False,
                 device: Optional[str] = None):
        
        super().__init__(name)
        
        # Initialize DQN agent
        self.dqn_agent = DQNAgent(
            name=name,
            use_dueling=use_dueling,
            device=device
        )
        
        # Set to evaluation mode (no exploration)
        self.dqn_agent.set_evaluation_mode()
        
        # Load trained model if path provided
        if model_path and os.path.exists(model_path):
            if self.dqn_agent.load_model(model_path):
                print(f"Loaded trained model from {model_path}")
            else:
                print(f"Failed to load model from {model_path}")
        
        self.model_path = model_path
        self.thinking_enabled = True  # For UI display
    
    def get_action(self, game_info: Dict[str, Any], valid_actions: List[Action]) -> Action:
        """Get action using the trained DQN model."""
        return self.dqn_agent.get_action(game_info, valid_actions)
    
    def observe_result(self, game_info: Dict[str, Any], reward: float, done: bool):
        """Observe game result (no learning in evaluation mode)."""
        # Don't update the model during gameplay
        pass
    
    def get_action_probabilities(self, game_info: Dict[str, Any], valid_actions: List[Action]) -> Dict[str, float]:
        """Get action probabilities for analysis/display."""
        if not valid_actions:
            return {}
        
        state = self.dqn_agent._extract_state(game_info)
        q_values = self.dqn_agent._get_q_values(state)
        
        # Create mapping of valid actions to Q-values
        action_q_values = {}
        valid_action_indices = self.dqn_agent._map_actions_to_indices(valid_actions)
        
        for action, idx in zip(valid_actions, valid_action_indices):
            action_q_values[action.name] = q_values[idx]
        
        # Convert to probabilities using softmax
        import numpy as np
        q_vals = list(action_q_values.values())
        exp_q = np.exp(np.array(q_vals) - np.max(q_vals))  # Subtract max for numerical stability
        softmax_probs = exp_q / np.sum(exp_q)
        
        # Map back to action names
        action_probs = {}
        for i, action_name in enumerate(action_q_values.keys()):
            action_probs[action_name] = float(softmax_probs[i])
        
        return action_probs
    
    def get_q_values(self, game_info: Dict[str, Any]) -> Dict[str, float]:
        """Get Q-values for all actions."""
        state = self.dqn_agent._extract_state(game_info)
        q_values = self.dqn_agent._get_q_values(state)
        
        action_names = ['FOLD', 'CALL_CHECK', 'RAISE']
        return {name: float(q_val) for name, q_val in zip(action_names, q_values)}
    
    def get_confidence(self, game_info: Dict[str, Any], valid_actions: List[Action]) -> float:
        """Get confidence score based on Q-value spread."""
        if not valid_actions:
            return 0.0
        
        q_values_dict = self.get_q_values(game_info)
        valid_q_values = [q_values_dict[action.name] for action in valid_actions]
        
        if len(valid_q_values) <= 1:
            return 1.0
        
        # Confidence based on the difference between best and second-best Q-values
        sorted_q = sorted(valid_q_values, reverse=True)
        confidence = (sorted_q[0] - sorted_q[1]) / (max(abs(sorted_q[0]), abs(sorted_q[1])) + 1e-8)
        
        # Normalize to [0, 1]
        return max(0.0, min(1.0, confidence))
    
    def set_thinking_enabled(self, enabled: bool):
        """Enable/disable thinking display in UI."""
        self.thinking_enabled = enabled
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        return {
            'model_path': self.model_path,
            'agent_name': self.name,
            'training_steps': getattr(self.dqn_agent, 'training_step', 0),
            'network_type': 'Dueling DQN' if hasattr(self.dqn_agent.q_network, 'value_stream') else 'Standard DQN',
            'state_size': self.dqn_agent.state_size,
            'action_size': self.dqn_agent.action_size
        }


class ModelManager:
    """Manager for handling multiple trained models."""
    
    def __init__(self, models_dir: str = "models"):
        self.models_dir = models_dir
        self.available_models = self._scan_available_models()
    
    def _scan_available_models(self) -> Dict[str, str]:
        """Scan for available trained models."""
        models = {}
        
        if not os.path.exists(self.models_dir):
            return models
        
        for filename in os.listdir(self.models_dir):
            if filename.endswith('.pth'):
                model_name = filename.replace('.pth', '')
                # Create friendly names
                if 'final' in filename:
                    display_name = f"RL Agent (Final) - {model_name.split('_')[0]}"
                elif 'episode' in filename:
                    # Extract episode number
                    parts = filename.split('_')
                    episode_num = None
                    for part in parts:
                        if part.startswith('episode'):
                            episode_num = part.replace('episode', '').replace('.pth', '')
                            break
                    if episode_num:
                        display_name = f"RL Agent (Episode {episode_num})"
                    else:
                        display_name = f"RL Agent - {model_name}"
                else:
                    display_name = f"RL Agent - {model_name}"
                
                models[display_name] = os.path.join(self.models_dir, filename)
        
        return models
    
    def get_available_models(self) -> Dict[str, str]:
        """Get dictionary of available models {display_name: file_path}."""
        return self.available_models
    
    def load_agent(self, display_name: str, use_dueling: bool = None) -> Optional[TrainedRLAgent]:
        """Load a trained agent by display name."""
        if display_name not in self.available_models:
            return None
        
        model_path = self.available_models[display_name]
        
        # Try to detect architecture from saved model if not specified
        if use_dueling is None:
            use_dueling = self._detect_dueling_architecture(model_path)
        
        return TrainedRLAgent(
            name=display_name,
            model_path=model_path,
            use_dueling=use_dueling
        )
    
    def _detect_dueling_architecture(self, model_path: str) -> bool:
        """Detect if saved model uses dueling architecture."""
        try:
            import torch
            checkpoint = torch.load(model_path, map_location='cpu')
            state_dict = checkpoint.get('q_network_state_dict', {})
            
            # Check for dueling-specific layers
            dueling_keys = ['value_stream', 'advantage_stream', 'feature_layer']
            has_dueling = any(any(key in param_name for key in dueling_keys) 
                             for param_name in state_dict.keys())
            
            return has_dueling
        except Exception:
            # Default to standard DQN if detection fails
            return False
    
    def refresh_models(self):
        """Refresh the list of available models."""
        self.available_models = self._scan_available_models()