import random
from typing import List, Dict, Any
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from agents.base import Agent
from game.core import Action


class RandomAgent(Agent):
    def __init__(self, name: str = "Random AI", seed: int = None):
        super().__init__(name)
        if seed is not None:
            random.seed(seed)
    
    def get_action(self, game_info: Dict[str, Any], valid_actions: List[Action]) -> Action:
        if not valid_actions:
            return Action.FOLD
        return random.choice(valid_actions)
    
    def observe_result(self, game_info: Dict[str, Any], reward: float, done: bool):
        pass


class HeuristicAgent(Agent):
    def __init__(self, name: str = "Heuristic AI", aggression: float = 0.5):
        super().__init__(name)
        self.aggression = aggression  # 0.0 = very conservative, 1.0 = very aggressive
    
    def get_action(self, game_info: Dict[str, Any], valid_actions: List[Action]) -> Action:
        if not valid_actions:
            return Action.FOLD
        
        # Simple heuristic strategy
        current_player_id = game_info["current_player"]
        player_hand = game_info["players"][current_player_id]["hand"]
        community_card = game_info["community_card"]
        pot = game_info["pot"]
        
        # Parse hand rank
        hand_rank = self._get_card_rank(player_hand)
        
        # Check if we have a pair with community card
        has_pair = False
        if community_card:
            community_rank = self._get_card_rank(community_card)
            has_pair = hand_rank == community_rank
        
        # Decision logic based on hand strength and aggression
        if has_pair:
            # Strong hand - usually raise or call
            if Action.RAISE in valid_actions and random.random() < 0.8:
                return Action.RAISE
            elif Action.CALL_CHECK in valid_actions:
                return Action.CALL_CHECK
        else:
            # Weak hand - decisions based on aggression and pot odds
            if hand_rank == "K":  # King - medium strength
                if Action.CALL_CHECK in valid_actions and random.random() < 0.6 + self.aggression * 0.3:
                    return Action.CALL_CHECK
                elif Action.RAISE in valid_actions and random.random() < self.aggression * 0.4:
                    return Action.RAISE
            elif hand_rank == "Q":  # Queen - low-medium strength
                if Action.CALL_CHECK in valid_actions and random.random() < 0.4 + self.aggression * 0.3:
                    return Action.CALL_CHECK
                elif Action.RAISE in valid_actions and random.random() < self.aggression * 0.2:
                    return Action.RAISE
            else:  # Jack - weakest
                if Action.CALL_CHECK in valid_actions and random.random() < 0.2 + self.aggression * 0.3:
                    return Action.CALL_CHECK
        
        # Default to fold if no other action chosen
        return Action.FOLD
    
    def _get_card_rank(self, card_str: str) -> str:
        if card_str and len(card_str) > 0:
            return card_str[0]
        return "J"  # Default to Jack if parsing fails
    
    def observe_result(self, game_info: Dict[str, Any], reward: float, done: bool):
        pass