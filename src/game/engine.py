from typing import List, Optional, Tuple, Dict
from .core import Deck, Player, Card, Action, GameState, Rank
import random


class LeducGame:
    def __init__(self, player1_name: str = "Player 1", player2_name: str = "Player 2"):
        self.deck = Deck()
        self.players = [
            Player(name=player1_name, tokens=100),
            Player(name=player2_name, tokens=100)
        ]
        self.state = GameState()
        self.state.players = self.players
        self.game_history = []
        self.game_count = 0  # Track total games played for alternating start
    
    def reset(self):
        self.deck.reset()
        for player in self.players:
            player.reset_hand()
        
        self.state = GameState()
        #self.state.pot = 0  # Clear the pot
        self.state.players = self.players
        
        # Deal initial cards
        self.players[0].hand = self.deck.deal_card()
        self.players[1].hand = self.deck.deal_card()
        
        # Collect ante
        ante = 1
        for i, player in enumerate(self.players):
            player.bet(ante)
            self.state.players_total_bet[i] = ante  # Track total contribution
        self.state.pot = 2 * ante
        
        # Alternate starting player between games
        self.state.starting_player = self.game_count % 2
        self.state.current_player = self.state.starting_player
        self.game_count += 1
        
        return self._get_game_info()
    
    def new_hand(self):
      """Start a new hand without resetting player tokens"""
      self.deck.reset()

      # Reset hands but keep tokens
      for player in self.players:
          player.hand = None  # Only reset hand, not tokens!

      # Reset game state
      self.state = GameState()
      self.state.players = self.players

      # Deal new cards
      self.players[0].hand = self.deck.deal_card()
      self.players[1].hand = self.deck.deal_card()

      # Collect ante (this will properly deduct from current tokens)
      ante = 1
      for i, player in enumerate(self.players):
          player.bet(ante)
          self.state.players_total_bet[i] = ante
      self.state.pot = 2 * ante

      # Alternate starting player between games
      self.state.starting_player = self.game_count % 2
      self.state.current_player = self.state.starting_player
      self.game_count += 1
      
      return self._get_game_info()
    
    def get_valid_actions(self, player_id: int) -> List[Action]:
        if self.state.is_terminal() or self.state.players_folded[player_id]:
            return []
        
        valid_actions = [Action.FOLD]
        
        # Check current betting situation
        opponent_id = 1 - player_id
        player_bet = self.state.players_bet_this_round[player_id]
        opponent_bet = self.state.players_bet_this_round[opponent_id]
        
        if player_bet < opponent_bet:
            # Need to call or raise
            call_amount = opponent_bet - player_bet
            if self.players[player_id].can_afford(call_amount):
                valid_actions.append(Action.CALL_CHECK)
        else:
            # Can check (bets are equal)
            valid_actions.append(Action.CALL_CHECK)
        
        # Can only raise if:
        # 1. Player hasn't raised this round yet
        # 2. Player can afford the raise
        # 3. We haven't exceeded the maximum number of raises for this round
        if self.state.players_raises_this_round[player_id] == 0:
            raise_amount = self._get_raise_amount()
            current_bet_to_match = max(self.state.players_bet_this_round) - self.state.players_bet_this_round[player_id]
            total_raise_cost = current_bet_to_match + raise_amount
            
            if self.players[player_id].can_afford(total_raise_cost):
                valid_actions.append(Action.RAISE)
        
        return valid_actions
    
    def step(self, action: Action) -> Tuple[Dict, float, bool, Dict]:
        if self.state.is_terminal():
            return self._get_game_info(), 0, True, {}
        
        player_id = self.state.current_player
        valid_actions = self.get_valid_actions(player_id)
        
        if action not in valid_actions:
            return self._get_game_info(), -10, True, {"error": "Invalid action"}
        
        reward = self._execute_action(player_id, action)
        
        # Check if round/game ended
        if self.state.is_terminal():
            final_rewards = self._resolve_game()
            return self._get_game_info(), final_rewards[player_id], True, {}
        
        # Move to next player or next round
        self._advance_game_state()
        
        return self._get_game_info(), reward, False, {}
    
    def _execute_action(self, player_id: int, action: Action) -> float:
        reward = 0
        
        if action == Action.FOLD:
            self.state.players_folded[player_id] = True
            self.state.betting_history.append(action)
            
        elif action == Action.CALL_CHECK:
            opponent_id = 1 - player_id
            call_amount = self.state.players_bet_this_round[opponent_id] - self.state.players_bet_this_round[player_id]
            
            if call_amount > 0:
                actual_bet = self.players[player_id].bet(call_amount)
                self.state.pot += actual_bet
                self.state.players_bet_this_round[player_id] += actual_bet
                self.state.players_total_bet[player_id] += actual_bet
            
            self.state.betting_history.append(action)
            
        elif action == Action.RAISE:
            opponent_id = 1 - player_id
            call_amount = self.state.players_bet_this_round[opponent_id] - self.state.players_bet_this_round[player_id]
            raise_amount = self._get_raise_amount()
            total_bet = call_amount + raise_amount
            
            actual_bet = self.players[player_id].bet(total_bet)
            self.state.pot += actual_bet
            self.state.players_bet_this_round[player_id] += actual_bet
            self.state.players_total_bet[player_id] += actual_bet
            self.state.players_raises_this_round[player_id] += 1  # Track the raise
            
            self.state.betting_history.append(action)
        
        return reward
    
    def _get_raise_amount(self) -> int:
        return 1 if self.state.round_number == 1 else 2
    
    def _advance_game_state(self):
        # Check if betting round is complete
        if self._is_betting_round_complete():
            if self.state.round_number == 1:
                # Move to round 2
                self.state.round_number = 2
                self.state.community_card = self.deck.deal_card()
                self.state.players_bet_this_round = [0, 0]
                self.state.players_raises_this_round = [0, 0]  # Reset raise counts for new round
                self.state.round2_start_index = len(self.state.betting_history)  # Mark where round 2 starts
                self.state.current_player = self.state.starting_player  # Same player starts round 2
            else:
                # Game should end - handled in is_terminal()
                self.state.pot = 0  # Clear the pot
                pass
        else:
            # Next player's turn
            self.state.current_player = 1 - self.state.current_player
    
    def _is_betting_round_complete(self) -> bool:
        # If someone folded, round is complete
        if any(self.state.players_folded):
            return True
        
        # Need at least one action from each player
        actions_this_round = self._get_actions_this_round()
        if len(actions_this_round) < 2:
            return False
        
        # Check if bets are equal and both players have acted
        if (self.state.players_bet_this_round[0] == self.state.players_bet_this_round[1] and 
            len(actions_this_round) >= 2):
            return True
        
        return False
    
    def _get_actions_this_round(self) -> List[Action]:
        """Get actions for the current betting round."""
        if self.state.round_number == 1:
            # Round 1: all actions so far
            return self.state.betting_history.copy()
        else:
            # Round 2: actions since round2_start_index
            return self.state.betting_history[self.state.round2_start_index:]
    
    def _resolve_game(self) -> List[float]:
        rewards = [0.0, 0.0]
        
        # If someone folded
        if any(self.state.players_folded):
            winner_id = 0 if self.state.players_folded[1] else 1
            loser_id = 1 - winner_id
            
            # Winner gets the pot
            pot_amount = self.state.pot
            self.players[winner_id].win_pot(pot_amount)
            
            # Calculate net gain/loss
            # Reward = what you get back - what you put in
            winner_net = pot_amount - self.state.players_total_bet[winner_id]
            loser_net = 0 - self.state.players_total_bet[loser_id]  # Lost everything they put in
            
            rewards[winner_id] = float(winner_net)
            rewards[loser_id] = float(loser_net)
            
        else:
            # Showdown
            winner_id = self._determine_winner()
            if winner_id is not None:
                # Clear winner
                loser_id = 1 - winner_id
                pot_amount = self.state.pot
                self.players[winner_id].win_pot(pot_amount)
                
                # Calculate net gain/loss
                winner_net = pot_amount - self.state.players_total_bet[winner_id]
                loser_net = 0 - self.state.players_total_bet[loser_id]
                
                rewards[winner_id] = float(winner_net)
                rewards[loser_id] = float(loser_net)
            else:
                # Tie - split pot
                split_pot = self.state.pot // 2
                for i, player in enumerate(self.players):
                    player.win_pot(split_pot)
                    # Net result = what you get back - what you put in
                    net_result = split_pot - self.state.players_total_bet[i]
                    rewards[i] = float(net_result)
        
        return rewards
    
    def _determine_winner(self) -> Optional[int]:
        if not self.state.community_card:
            return self._high_card_winner()
        
        # Check for pairs with community card
        player_has_pair = []
        for player in self.players:
            has_pair = player.hand.rank == self.state.community_card.rank
            player_has_pair.append(has_pair)
        
        if player_has_pair[0] and not player_has_pair[1]:
            return 0
        elif player_has_pair[1] and not player_has_pair[0]:
            return 1
        elif player_has_pair[0] and player_has_pair[1]:
            # Both have pairs - shouldn't happen in Leduc
            return self._high_card_winner()
        else:
            # No pairs - high card
            return self._high_card_winner()
    
    def _high_card_winner(self) -> Optional[int]:
        if self.players[0].hand.rank.value > self.players[1].hand.rank.value:
            return 0
        elif self.players[1].hand.rank.value > self.players[0].hand.rank.value:
            return 1
        else:
            return None  # Tie
    
    def _get_game_info(self) -> Dict:
        return {
            "round": self.state.round_number,
            "current_player": self.state.current_player,
            "pot": self.state.pot,
            "community_card": str(self.state.community_card) if self.state.community_card else None,
            "players": [
                {
                    "name": player.name,
                    "tokens": player.tokens,
                    "hand": str(player.hand) if player.hand else None,
                    "folded": self.state.players_folded[i],
                    "bet_this_round": self.state.players_bet_this_round[i]
                } 
                for i, player in enumerate(self.players)
            ],
            "betting_history": [action.name for action in self.state.betting_history],
            "valid_actions": [action.name for action in self.get_valid_actions(self.state.current_player)],
            "is_terminal": self.state.is_terminal()
        }