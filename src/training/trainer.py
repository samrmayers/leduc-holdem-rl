import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from typing import Dict, Any, List, Optional, Tuple
import logging
import json
from datetime import datetime
import sys

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from agents.dqn_agent import DQNAgent
from agents.rl_environment import LeducRLEnvironment, MultiAgentLeducEnvironment
from agents.random_agent import RandomAgent, HeuristicAgent


class LeducTrainer:
    def __init__(self,
                 save_dir: str = "models",
                 log_dir: str = "logs",
                 experiment_name: str = None):
        
        self.save_dir = save_dir
        self.log_dir = log_dir
        
        if experiment_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.experiment_name = f"leduc_training_{timestamp}"
        else:
            self.experiment_name = experiment_name
        
        # Create directories
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
        
        # Setup logging
        self._setup_logging()
        
        # Training metrics
        self.training_metrics = {
            'episodes': [],
            'rewards': [],
            'win_rates': [],
            'losses': [],
            'q_values': [],
            'epsilon_values': [],
            'episode_lengths': []
        }
        
        self.evaluation_metrics = {
            'episodes': [],
            'win_rates_vs_random': [],
            'avg_rewards_vs_random': [],
            'win_rates_vs_self': []
        }
    
    def _setup_logging(self):
        log_file = os.path.join(self.log_dir, f"{self.experiment_name}.log")
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def train_single_agent(self,
                          episodes: int = 10000,
                          eval_interval: int = 1000,
                          save_interval: int = 2000,
                          agent_config: Optional[Dict] = None,
                          opponent_type: str = "aggressive",
                          resume_checkpoint: Optional[str] = None) -> DQNAgent:
        
        self.logger.info(f"Starting single-agent training for {episodes} episodes")
        self.logger.info(f"Opponent type: {opponent_type}")
        
        # Initialize environment and agent
        env = LeducRLEnvironment()
        
        if agent_config is None:
            agent_config = {}
        
        agent = DQNAgent(name="DQN_Trainee", **agent_config)
        
        # Load checkpoint if resuming
        start_episode = 0
        if resume_checkpoint and os.path.exists(resume_checkpoint):
            if agent.load_model(resume_checkpoint):
                self.logger.info(f"Resumed training from checkpoint: {resume_checkpoint}")
                # Extract episode number from checkpoint filename if possible
                try:
                    filename = os.path.basename(resume_checkpoint)
                    if 'episode_' in filename:
                        start_episode = int(filename.split('episode_')[1].split('.')[0])
                        self.logger.info(f"Resuming from episode {start_episode}")
                except:
                    self.logger.warning("Could not extract episode number from checkpoint filename")
            else:
                self.logger.error(f"Failed to load checkpoint: {resume_checkpoint}")
        elif resume_checkpoint:
            self.logger.error(f"Checkpoint file not found: {resume_checkpoint}")
        
        # Initialize opponent
        if opponent_type == "random":
            opponent = RandomAgent("Random_Opponent")
        elif opponent_type == "aggressive":
            # Could add other opponent types here
            opponent = HeuristicAgent("Aggressive AI", aggression=0.8)
        
        # Training loop
        for episode in range(start_episode, start_episode + episodes):
            state = env.reset()
            episode_reward = 0
            episode_length = 0
            done = False
            
            while not done:
                current_player = env.get_current_player()
                
                if current_player == 0:  # Agent's turn
                    game_info = env.get_game_info()
                    valid_actions = env.get_valid_actions()
                    
                    if valid_actions:
                        # Convert to Action enum for compatibility
                        action_enums = [env._index_to_action(idx) for idx in valid_actions]
                        action = agent.get_action(game_info, action_enums)
                        action_idx = env._action_to_index(action)
                        
                        next_state, reward, done, info = env.step(action_idx)
                        agent.observe_result(env.get_game_info(), reward, done)
                        
                        # Only accumulate terminal rewards for RL agent
                        if done:
                            episode_reward = reward  # Use final reward, don't accumulate
                        episode_length += 1
                        state = next_state
                else:  # Opponent's turn
                    game_info = env.get_game_info()
                    valid_actions_enum = env.game.get_valid_actions(current_player)
                    
                    if valid_actions_enum:
                        action = opponent.get_action(game_info, valid_actions_enum)
                        action_idx = env._action_to_index(action)
                        
                        next_state, _, done, info = env.step(action_idx)
                        # When opponent ends game, get RL agent's final reward from environment
                        if done:
                            # Environment calculates rewards correctly, get RL agent's reward
                            final_rewards = env._calculate_final_rewards()
                            episode_reward = final_rewards[0]  # RL agent is player 0
                        state = next_state
            
            # Record metrics
            self.training_metrics['episodes'].append(episode)
            self.training_metrics['rewards'].append(episode_reward)
            self.training_metrics['episode_lengths'].append(episode_length)
            
            # Get agent training stats
            stats = agent.get_training_stats()
            self.training_metrics['losses'].append(stats.get('avg_loss', 0))
            self.training_metrics['q_values'].append(stats.get('avg_q_value', 0))
            self.training_metrics['epsilon_values'].append(stats.get('epsilon', 0))
            
            # Calculate recent win rate
            recent_rewards = self.training_metrics['rewards'][-100:]
            win_rate = sum(1 for r in recent_rewards if r > 0) / len(recent_rewards)
            self.training_metrics['win_rates'].append(win_rate)
            
            # Logging
            if episode % 100 == 0:
                self.logger.info(f"Episode {episode}: Reward={episode_reward:.2f}, "
                               f"Win Rate={win_rate:.3f}, Epsilon={stats.get('epsilon', 0):.3f}")
            
            # Evaluation
            if episode > 0 and episode % eval_interval == 0:
                eval_results = self._evaluate_agent(agent, episodes=100)
                self.evaluation_metrics['episodes'].append(episode)
                self.evaluation_metrics['win_rates_vs_random'].append(eval_results['win_rate_vs_random'])
                self.evaluation_metrics['avg_rewards_vs_random'].append(eval_results['avg_reward_vs_random'])
                
                self.logger.info(f"Evaluation at episode {episode}: "
                               f"Win rate vs Random: {eval_results['win_rate_vs_random']:.3f}")
            
            # Save model
            if episode > 0 and episode % save_interval == 0:
                model_path = os.path.join(self.save_dir, f"{self.experiment_name}_episode_{episode}.pth")
                agent.save_model(model_path)
                self.logger.info(f"Model saved: {model_path}")
                
                # Save training metrics
                self._save_metrics()
        
        # Final save
        final_model_path = os.path.join(self.save_dir, f"{self.experiment_name}_final.pth")
        agent.save_model(final_model_path)
        self._save_metrics()
        self._plot_training_curves()
        
        self.logger.info("Training completed!")
        return agent
    
    def train_mixed_opponents(self,
                             episodes: int = 10000,
                             eval_interval: int = 1000,
                             save_interval: int = 2000,
                             agent_config: Optional[Dict] = None,
                             opponent_mix: Optional[Dict[str, float]] = None,
                             resume_checkpoint: Optional[str] = None) -> DQNAgent:
        """
        Train agent against mixed opponents with specified probabilities.
        
        Args:
            opponent_mix: Dict mapping opponent type to probability
                         e.g., {"aggressive": 0.5, "conservative": 0.3, "random": 0.2}
        """
        
        if opponent_mix is None:
            opponent_mix = {"aggressive": 0.5, "conservative": 0.3, "random": 0.2}
        
        self.logger.info(f"Starting mixed-opponent training for {episodes} episodes")
        self.logger.info(f"Opponent mix: {opponent_mix}")
        
        # Initialize environment and agent
        env = LeducRLEnvironment()
        
        if agent_config is None:
            agent_config = {}
        
        agent = DQNAgent(name="DQN_Trainee", **agent_config)
        
        # Load checkpoint if resuming
        start_episode = 0
        if resume_checkpoint and os.path.exists(resume_checkpoint):
            try:
                if agent.load_model(resume_checkpoint):
                    self.logger.info(f"Resumed training from checkpoint: {resume_checkpoint}")
                    try:
                        filename = os.path.basename(resume_checkpoint)
                        if 'episode_' in filename:
                            start_episode = int(filename.split('episode_')[1].split('.')[0])
                            self.logger.info(f"Resuming from episode {start_episode}")
                    except:
                        self.logger.warning("Could not extract episode number from checkpoint filename")
                else:
                    self.logger.error(f"Failed to load checkpoint: {resume_checkpoint}")
            except Exception as e:
                self.logger.error(f"Error loading checkpoint {resume_checkpoint}: {str(e)}")
                self.logger.warning("Starting training from scratch due to checkpoint incompatibility")
        elif resume_checkpoint:
            self.logger.error(f"Checkpoint file not found: {resume_checkpoint}")
        
        # Initialize opponents
        from agents.random_agent import RandomAgent, HeuristicAgent
        opponents = {
            "random": RandomAgent("Random_Opponent"),
            "aggressive": HeuristicAgent("Aggressive_AI", aggression=0.8),
            "conservative": HeuristicAgent("Conservative_AI", aggression=0.3)
        }
        
        # Create opponent selection probabilities
        opponent_types = list(opponent_mix.keys())
        opponent_probs = list(opponent_mix.values())
        
        # Training loop
        for episode in range(start_episode, start_episode + episodes):
            # Select opponent for this episode
            opponent_type = np.random.choice(opponent_types, p=opponent_probs)
            opponent = opponents[opponent_type]
            
            state = env.reset()
            episode_reward = 0
            episode_length = 0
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
                        
                        next_state, reward, done, info = env.step(action_idx)
                        agent.observe_result(env.get_game_info(), reward, done)
                        
                        if done:
                            episode_reward = reward
                        episode_length += 1
                        state = next_state
                else:  # Opponent's turn
                    game_info = env.get_game_info()
                    valid_actions_enum = env.game.get_valid_actions(current_player)
                    
                    if valid_actions_enum:
                        action = opponent.get_action(game_info, valid_actions_enum)
                        action_idx = env._action_to_index(action)
                        
                        next_state, _, done, info = env.step(action_idx)
                        if done:
                            final_rewards = env._calculate_final_rewards()
                            episode_reward = final_rewards[0]
                        state = next_state
            
            # Record metrics
            self.training_metrics['episodes'].append(episode)
            self.training_metrics['rewards'].append(episode_reward)
            self.training_metrics['episode_lengths'].append(episode_length)
            
            # Get agent training stats
            stats = agent.get_training_stats()
            self.training_metrics['losses'].append(stats.get('avg_loss', 0))
            self.training_metrics['q_values'].append(stats.get('avg_q_value', 0))
            self.training_metrics['epsilon_values'].append(stats.get('epsilon', 0))
            
            # Calculate recent win rate
            recent_rewards = self.training_metrics['rewards'][-100:]
            win_rate = sum(1 for r in recent_rewards if r > 0) / len(recent_rewards)
            self.training_metrics['win_rates'].append(win_rate)
            
            # Logging
            if episode % 100 == 0:
                self.logger.info(f"Episode {episode}: Reward={episode_reward:.2f}, "
                               f"Win Rate={win_rate:.3f}, Epsilon={stats.get('epsilon', 0):.3f}, "
                               f"Opponent={opponent_type}")
            
            # Evaluation
            if episode > 0 and episode % eval_interval == 0:
                eval_results = self._evaluate_agent(agent, episodes=100)
                self.evaluation_metrics['episodes'].append(episode)
                self.evaluation_metrics['win_rates_vs_random'].append(eval_results['win_rate_vs_random'])
                self.evaluation_metrics['avg_rewards_vs_random'].append(eval_results['avg_reward_vs_random'])
                
                self.logger.info(f"Evaluation at episode {episode}: "
                               f"Win rate vs Random: {eval_results['win_rate_vs_random']:.3f}")
            
            # Save model
            if episode > 0 and episode % save_interval == 0:
                model_path = os.path.join(self.save_dir, f"{self.experiment_name}_episode_{episode}.pth")
                agent.save_model(model_path)
                self.logger.info(f"Model saved: {model_path}")
                
                # Save training metrics
                self._save_metrics()
        
        # Final save
        final_model_path = os.path.join(self.save_dir, f"{self.experiment_name}_final.pth")
        agent.save_model(final_model_path)
        self._save_metrics()
        self._plot_training_curves()
        
        self.logger.info("Mixed-opponent training completed!")
        return agent
    
    def train_self_play(self,
                       episodes: int = 20000,
                       eval_interval: int = 2000,
                       save_interval: int = 5000,
                       agent_configs: Optional[Dict] = None,
                       opponent_update_freq: int = 5000,
                       resume_checkpoint: Optional[str] = None) -> Tuple[DQNAgent, DQNAgent]:
        
        self.logger.info(f"Starting self-play training for {episodes} episodes")
        
        # Initialize environment
        env = MultiAgentLeducEnvironment()
        
        if agent_configs is None:
            agent_configs = {}
        
        # Create two agents
        agent1 = DQNAgent(name="DQN_Agent_1", **agent_configs)
        agent2 = DQNAgent(name="DQN_Agent_2", **agent_configs)
        
        # Load checkpoint if resuming (both agents start from same checkpoint)
        start_episode = 0
        if resume_checkpoint and os.path.exists(resume_checkpoint):
            try:
                if agent1.load_model(resume_checkpoint):
                    agent2.load_model(resume_checkpoint)  # Both start from same trained model
                    self.logger.info(f"Resumed self-play from checkpoint: {resume_checkpoint}")
                    try:
                        filename = os.path.basename(resume_checkpoint)
                        if 'episode_' in filename:
                            start_episode = int(filename.split('episode_')[1].split('.')[0])
                            self.logger.info(f"Resuming self-play from episode {start_episode}")
                    except:
                        self.logger.warning("Could not extract episode number from checkpoint filename")
                else:
                    self.logger.error(f"Failed to load checkpoint: {resume_checkpoint}")
            except Exception as e:
                self.logger.error(f"Error loading checkpoint {resume_checkpoint}: {str(e)}")
                self.logger.warning("Starting self-play from scratch due to checkpoint incompatibility")
        elif resume_checkpoint:
            self.logger.error(f"Checkpoint file not found: {resume_checkpoint}")
        
        # Track which agent is learning (the other acts as opponent)
        learning_agent = 0
        agents = [agent1, agent2]
        
        for episode in range(start_episode, start_episode + episodes):
            state1, state2 = env.reset()
            states = [state1, state2]
            done = False
            episode_rewards = [0, 0]
            episode_length = 0
            
            while not done:
                current_player = env.get_current_player()
                game_info = env.game._get_game_info()
                valid_actions = env.get_valid_actions(current_player)
                
                if valid_actions:
                    # Get action from current agent
                    valid_action_enums = [env._index_to_action(idx) for idx in valid_actions]
                    action = agents[current_player].get_action(game_info, valid_action_enums)
                    action_idx = env._action_to_index(action)
                    
                    # Execute action
                    next_state, reward, done, info = env.step(current_player, action_idx)
                    
                    # Only the learning agent observes and learns from the result
                    if current_player == learning_agent:
                        agents[current_player].observe_result(game_info, reward, done)
                    
                    # Only record final terminal rewards (not intermediate zeros)
                    if done:
                        # Get final rewards for both players
                        final_rewards = env._calculate_final_rewards()
                        episode_rewards[0] = final_rewards[0]
                        episode_rewards[1] = final_rewards[1]
                    
                    states[current_player] = next_state
                    episode_length += 1
            
            # Record metrics for learning agent
            self.training_metrics['episodes'].append(episode)
            self.training_metrics['rewards'].append(episode_rewards[learning_agent])
            self.training_metrics['episode_lengths'].append(episode_length)
            
            # Get learning agent stats
            stats = agents[learning_agent].get_training_stats()
            self.training_metrics['losses'].append(stats.get('avg_loss', 0))
            self.training_metrics['q_values'].append(stats.get('avg_q_value', 0))
            self.training_metrics['epsilon_values'].append(stats.get('epsilon', 0))
            
            # Calculate win rate for learning agent
            recent_rewards = self.training_metrics['rewards'][-100:]
            win_rate = sum(1 for r in recent_rewards if r > 0) / len(recent_rewards)
            self.training_metrics['win_rates'].append(win_rate)
            
            # Logging
            if episode % 100 == 0:
                self.logger.info(f"Episode {episode}: Learning Agent {learning_agent}, "
                               f"Reward={episode_rewards[learning_agent]:.2f}, "
                               f"Win Rate={win_rate:.3f}, "
                               f"Epsilon={stats.get('epsilon', 0):.3f}")
            
            # Switch learning agent periodically
            if episode % opponent_update_freq == 0 and episode > 0:
                learning_agent = 1 - learning_agent
                self.logger.info(f"Switched learning agent to Agent {learning_agent}")
            
            # Evaluation
            if episode > 0 and episode % eval_interval == 0:
                eval_results = self._evaluate_self_play_agents(agent1, agent2)
                self.evaluation_metrics['episodes'].append(episode)
                self.evaluation_metrics['win_rates_vs_random'].append(eval_results['agent1_vs_random'])
                
                self.logger.info(f"Evaluation at episode {episode}: "
                               f"Agent1 vs Random: {eval_results['agent1_vs_random']:.3f}")
            
            # Save models
            if episode > 0 and episode % save_interval == 0:
                for i, agent in enumerate(agents):
                    model_path = os.path.join(self.save_dir, f"{self.experiment_name}_agent{i+1}_episode_{episode}.pth")
                    agent.save_model(model_path)
                
                self._save_metrics()
                self.logger.info(f"Models saved at episode {episode}")
        
        # Final save
        for i, agent in enumerate(agents):
            final_model_path = os.path.join(self.save_dir, f"{self.experiment_name}_agent{i+1}_final.pth")
            agent.save_model(final_model_path)
        
        self._save_metrics()
        self._plot_training_curves()
        
        self.logger.info("Self-play training completed!")
        return agent1, agent2
    
    def _evaluate_agent(self, agent: DQNAgent, episodes: int = 100) -> Dict[str, float]:
        # Temporarily set agent to evaluation mode (disable exploration)
        original_epsilon = agent.epsilon
        agent.epsilon = 0.0  # Disable exploration for evaluation
        
        env = LeducRLEnvironment()
        opponent = RandomAgent("Random_Eval")
        
        wins = 0
        total_reward = 0
        
        for _ in range(episodes):
            state = env.reset()
            episode_reward = 0
            done = False
            
            while not done:
                current_player = env.get_current_player()
                
                if current_player == 0:  # Agent
                    game_info = env.get_game_info()
                    valid_actions_enum = env.game.get_valid_actions(0)
                    
                    if valid_actions_enum:
                        action = agent.get_action(game_info, valid_actions_enum)
                        action_idx = env._action_to_index(action)
                        next_state, reward, done, _ = env.step(action_idx)
                        if done:
                            episode_reward = reward  # Only use final terminal reward
                else:  # Opponent
                    game_info = env.get_game_info()
                    valid_actions_enum = env.game.get_valid_actions(1)
                    
                    if valid_actions_enum:
                        action = opponent.get_action(game_info, valid_actions_enum)
                        action_idx = env._action_to_index(action)
                        next_state, _, done, _ = env.step(action_idx)
                        if done:
                            # Get RL agent's final reward when opponent ends game
                            final_rewards = env._calculate_final_rewards()
                            episode_reward = final_rewards[0]  # Agent is player 0
            
            if episode_reward > 0:
                wins += 1
            total_reward += episode_reward
        
        # Restore original epsilon
        agent.epsilon = original_epsilon
        
        return {
            'win_rate_vs_random': wins / episodes,
            'avg_reward_vs_random': total_reward / episodes
        }
    
    def _evaluate_self_play_agents(self, agent1: DQNAgent, agent2: DQNAgent) -> Dict[str, float]:
        # Evaluate both agents against random opponent
        eval1 = self._evaluate_agent(agent1, episodes=50)
        eval2 = self._evaluate_agent(agent2, episodes=50)
        
        return {
            'agent1_vs_random': eval1['win_rate_vs_random'],
            'agent2_vs_random': eval2['win_rate_vs_random'],
            'agent1_avg_reward': eval1['avg_reward_vs_random'],
            'agent2_avg_reward': eval2['avg_reward_vs_random']
        }
    
    def _save_metrics(self):
        metrics_file = os.path.join(self.log_dir, f"{self.experiment_name}_metrics.json")
        
        # Convert numpy types to Python types for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            else:
                return obj
        
        # Clean metrics for JSON
        clean_training_metrics = {}
        for key, values in self.training_metrics.items():
            clean_training_metrics[key] = [convert_numpy(v) for v in values]
        
        clean_evaluation_metrics = {}
        for key, values in self.evaluation_metrics.items():
            clean_evaluation_metrics[key] = [convert_numpy(v) for v in values]
        
        metrics_data = {
            'training_metrics': clean_training_metrics,
            'evaluation_metrics': clean_evaluation_metrics,
            'experiment_name': self.experiment_name,
            'timestamp': datetime.now().isoformat()
        }
        
        with open(metrics_file, 'w') as f:
            json.dump(metrics_data, f, indent=2)
    
    def _plot_training_curves(self):
        if not self.training_metrics['episodes']:
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle(f'Training Progress - {self.experiment_name}')
        
        # Plot training reward
        axes[0, 0].plot(self.training_metrics['episodes'], self.training_metrics['rewards'])
        axes[0, 0].set_title('Episode Rewards')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        
        # Plot win rate
        axes[0, 1].plot(self.training_metrics['episodes'], self.training_metrics['win_rates'])
        axes[0, 1].set_title('Win Rate')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Win Rate')
        axes[0, 1].set_ylim(0, 1)
        
        # Plot epsilon
        axes[0, 2].plot(self.training_metrics['episodes'], self.training_metrics['epsilon_values'])
        axes[0, 2].set_title('Exploration (Epsilon)')
        axes[0, 2].set_xlabel('Episode')
        axes[0, 2].set_ylabel('Epsilon')
        
        # Plot loss
        if any(l > 0 for l in self.training_metrics['losses']):
            axes[1, 0].plot(self.training_metrics['episodes'], self.training_metrics['losses'])
        axes[1, 0].set_title('Training Loss')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Loss')
        
        # Plot Q-values
        axes[1, 1].plot(self.training_metrics['episodes'], self.training_metrics['q_values'])
        axes[1, 1].set_title('Average Q-Values')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Q-Value')
        
        # Plot episode length
        axes[1, 2].plot(self.training_metrics['episodes'], self.training_metrics['episode_lengths'])
        axes[1, 2].set_title('Episode Length')
        axes[1, 2].set_xlabel('Episode')
        axes[1, 2].set_ylabel('Steps')
        
        plt.tight_layout()
        
        plot_file = os.path.join(self.log_dir, f"{self.experiment_name}_training_curves.png")
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Training curves saved: {plot_file}")


if __name__ == "__main__":
    # Example usage
    trainer = LeducTrainer(experiment_name="test_run")
    
    # Single agent training
    agent_config = {
        'lr': 1e-3,
        'epsilon_decay': 0.999,
        'buffer_size': 50000,
        'use_dueling': True
    }
    
    trained_agent = trainer.train_single_agent(
        episodes=5000,
        eval_interval=500,
        save_interval=1000,
        agent_config=agent_config
    )