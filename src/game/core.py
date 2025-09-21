from enum import Enum
from dataclasses import dataclass
from typing import List, Optional, Tuple
import random


class Rank(Enum):
    JACK = 0
    QUEEN = 1
    KING = 2


class Suit(Enum):
    RED = 0
    BLACK = 1


@dataclass
class Card:
    rank: Rank
    suit: Suit
    
    def __str__(self) -> str:
        rank_symbols = {Rank.JACK: 'J', Rank.QUEEN: 'Q', Rank.KING: 'K'}
        suit_symbols = {Suit.RED: '♥', Suit.BLACK: '♠'}
        return f"{rank_symbols[self.rank]}{suit_symbols[self.suit]}"
    
    def __repr__(self) -> str:
        return str(self)


class Deck:
    def __init__(self):
        self.cards: List[Card] = []
        self.reset()
    
    def reset(self):
        self.cards = [
            Card(Rank.JACK, Suit.RED), Card(Rank.JACK, Suit.BLACK),
            Card(Rank.QUEEN, Suit.RED), Card(Rank.QUEEN, Suit.BLACK),
            Card(Rank.KING, Suit.RED), Card(Rank.KING, Suit.BLACK)
        ]
        random.shuffle(self.cards)
    
    def deal_card(self) -> Optional[Card]:
        return self.cards.pop() if self.cards else None
    
    def cards_remaining(self) -> int:
        return len(self.cards)


class Action(Enum):
    FOLD = 0
    CALL_CHECK = 1
    RAISE = 2


@dataclass
class Player:
    name: str
    tokens: int = 100
    hand: Optional[Card] = None
    is_human: bool = True
    
    def reset_hand(self):
        self.hand = None
    
    def can_afford(self, amount: int) -> bool:
        return self.tokens >= amount
    
    def bet(self, amount: int) -> int:
        if amount > self.tokens:
            amount = self.tokens
        self.tokens -= amount
        return amount
    
    def win_pot(self, amount: int):
        self.tokens += amount
    
    def __str__(self) -> str:
        return f"{self.name} ({self.tokens} tokens)"


@dataclass 
class GameState:
    round_number: int = 1
    current_player: int = 0
    pot: int = 0
    community_card: Optional[Card] = None
    betting_history: List[Action] = None
    players_folded: List[bool] = None
    current_bet: int = 0
    players_bet_this_round: List[int] = None
    players_total_bet: List[int] = None  # Track total bet across all rounds
    players_raises_this_round: List[int] = None  # Track raises per round
    round2_start_index: int = 0  # Index where round 2 actions start
    starting_player: int = 0  # Which player starts this game (alternates)
    
    def __post_init__(self):
        if self.betting_history is None:
            self.betting_history = []
        if self.players_folded is None:
            self.players_folded = [False, False]
        if self.players_bet_this_round is None:
            self.players_bet_this_round = [0, 0]
        if self.players_total_bet is None:
            self.players_total_bet = [0, 0]
        if self.players_raises_this_round is None:
            self.players_raises_this_round = [0, 0]
    
    def get_observation(self, player_id: int) -> List[float]:
        obs = [0.0] * 12
        
        # Player hand (3 dimensions)
        if hasattr(self, 'players') and len(self.players) > player_id:
            player_hand = self.players[player_id].hand
            if player_hand:
                obs[player_hand.rank.value] = 1.0
        
        # Public/community card (3 dimensions)
        if self.community_card:
            obs[3 + self.community_card.rank.value] = 1.0
        
        # Betting history (6 dimensions) 
        history_start_idx = 6
        for i, action in enumerate(self.betting_history):
            if i < 6:
                obs[history_start_idx + i] = float(action.value)
        
        # Pad remaining history slots with -1
        for i in range(len(self.betting_history), 6):
            if i < 6:
                obs[history_start_idx + i] = -1.0
        
        return obs
    
    def is_terminal(self) -> bool:
        return (any(self.players_folded) or 
                (self.round_number > 2) or
                (self.round_number == 2 and self._betting_round_complete()))
    
    def _betting_round_complete(self) -> bool:
        if len(self.betting_history) == 0:
            return False
        
        # Get actions for current round using the same logic as engine
        if self.round_number == 1:
            actions_this_round = self.betting_history.copy()
        else:
            actions_this_round = self.betting_history[self.round2_start_index:]
        
        if len(actions_this_round) < 2:
            return False
        
        # Both players have acted and bets are equal or someone folded
        return (len(actions_this_round) >= 2 and 
                (Action.FOLD in actions_this_round or
                 self.players_bet_this_round[0] == self.players_bet_this_round[1]))