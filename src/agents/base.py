from abc import ABC, abstractmethod
from typing import List, Dict, Any
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from game.core import Action


class Agent(ABC):
    def __init__(self, name: str):
        self.name = name
    
    @abstractmethod
    def get_action(self, game_info: Dict[str, Any], valid_actions: List[Action]) -> Action:
        pass
    
    @abstractmethod
    def observe_result(self, game_info: Dict[str, Any], reward: float, done: bool):
        pass
    
    def reset(self):
        pass


class HumanAgent(Agent):
    def __init__(self, name: str = "Human"):
        super().__init__(name)
        self._last_action = None
    
    def get_action(self, game_info: Dict[str, Any], valid_actions: List[Action]) -> Action:
        # This will be overridden by the UI to get user input
        # For now, return a default action
        return valid_actions[0] if valid_actions else Action.FOLD
    
    def set_action(self, action: Action):
        self._last_action = action
    
    def observe_result(self, game_info: Dict[str, Any], reward: float, done: bool):
        pass