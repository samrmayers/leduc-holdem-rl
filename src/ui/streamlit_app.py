import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import time
from typing import Dict, Any, List
import sys
import os

# Add the src directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from game.engine import LeducGame
from game.core import Action
from agents.base import HumanAgent
from agents.random_agent import RandomAgent, HeuristicAgent
from agents.trained_rl_agent import TrainedRLAgent, ModelManager
from database.game_logger import GameLogger


def init_session_state():
    if 'game' not in st.session_state:
        st.session_state.game = None
    if 'human_agent' not in st.session_state:
        st.session_state.human_agent = HumanAgent("Human Player")
    if 'ai_agent' not in st.session_state:
        st.session_state.ai_agent = RandomAgent("AI Opponent")
    if 'game_history' not in st.session_state:
        st.session_state.game_history = []
    if 'logger' not in st.session_state:
        st.session_state.logger = GameLogger()
    if 'wins' not in st.session_state:
        st.session_state.wins = {'human': 0, 'ai': 0, 'ties': 0}
    if 'model_manager' not in st.session_state:
        st.session_state.model_manager = ModelManager()


def create_card_display(card_str: str, is_hidden: bool = False, size: str = "normal") -> str:
    if is_hidden:
        return """<div style='display: inline-block; width: {}px; height: {}px; background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%); border: 3px solid #ffffff; border-radius: 12px; margin: 5px; position: relative; box-shadow: 0 8px 16px rgba(0,0,0,0.3);'><div style='position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); color: white; font-size: {}px; font-weight: bold;'>?</div></div>""".format(
            120 if size == "normal" else 80,
            180 if size == "normal" else 120,
            48 if size == "normal" else 32
        )
    
    if not card_str:
        return ""
    
    # Parse card
    rank = card_str[0] if len(card_str) > 0 else 'J'
    suit_symbol = card_str[1] if len(card_str) > 1 else '♠'
    
    # Colors based on suit
    color = "#dc3545" if suit_symbol == '♥' else "#343a40"
    bg_color = "#ffffff"
    
    return """<div style='display: inline-block; width: {}px; height: {}px; background: {}; border: 3px solid {}; border-radius: 12px; margin: 5px; position: relative; box-shadow: 0 8px 16px rgba(0,0,0,0.3); transition: transform 0.3s ease;'><div style='position: absolute; top: 10px; left: 10px; color: {}; font-size: {}px; font-weight: bold; font-family: serif;'>{}</div><div style='position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); color: {}; font-size: {}px;'>{}</div><div style='position: absolute; bottom: 10px; right: 10px; color: {}; font-size: {}px; font-weight: bold; font-family: serif; transform: rotate(180deg);'>{}</div></div>""".format(
        120 if size == "normal" else 80,
        180 if size == "normal" else 120,
        bg_color,
        color,
        color,
        18 if size == "normal" else 14,
        rank,
        color,
        36 if size == "normal" else 24,
        suit_symbol,
        color,
        18 if size == "normal" else 14,
        rank
    )


def create_pot_display(pot_amount: int) -> str:
    return f"""
    <div style='
        text-align: center;
        background: linear-gradient(135deg, #ffd700 0%, #ffed4e 100%);
        border: 3px solid #cc9900;
        border-radius: 50%;
        width: 120px;
        height: 120px;
        margin: 20px auto;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        box-shadow: 0 8px 16px rgba(0,0,0,0.3);
        animation: pulse 2s infinite;
    '>
        <div style='font-size: 14px; color: #8b4513; font-weight: bold;'>POT</div>
        <div style='font-size: 24px; color: #8b4513; font-weight: bold;'>{pot_amount}</div>
        <div style='font-size: 12px; color: #8b4513;'>tokens</div>
    </div>
    
    <style>
    @keyframes pulse {{
        0% {{ transform: scale(1); }}
        50% {{ transform: scale(1.05); }}
        100% {{ transform: scale(1); }}
    }}
    </style>
    """


def render_game_state(game_info: Dict[str, Any]):
    st.markdown("## 🃏 Leduc Hold'em")
    
    # Game header with round and pot
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col1:
        st.markdown(f"### Round {game_info['round']}")
    
    with col2:
        st.markdown(create_pot_display(game_info['pot']), unsafe_allow_html=True)
    
    with col3:
        if game_info.get('is_terminal', False):
            st.markdown("### 🏁 GAME OVER")
        else:
            current_player = game_info['players'][game_info['current_player']]['name']
            st.markdown(f"### 👤 {current_player}'s Turn")
    
    # Community card
    if game_info.get('community_card'):
        st.markdown("### 🌟 Community Card")
        st.markdown(f"""
        <div style='text-align: center;'>
            {create_card_display(game_info['community_card'])}
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("### Round 1 - No Community Card Yet")
    
    # Players display
    st.markdown("---")
    player_cols = st.columns(2)
    
    for i, player_info in enumerate(game_info['players']):
        with player_cols[i]:
            # Player name and status
            status_emoji = "🔥" if i == game_info.get('current_player', -1) else "💤"
            if player_info.get('folded', False):
                status_emoji = "❌"
            
            st.markdown(f"### {status_emoji} {player_info['name']}")
            
            # Player hand (show human's hand, hide AI's hand)
            if player_info['name'] == "Human Player" or game_info.get('is_terminal', False):
                st.markdown("**Hand:**")
                card_html = create_card_display(player_info.get('hand', ''), size='small')
                if card_html:
                    st.markdown(f"""
                    <div style='text-align: center;'>
                        {card_html}
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.markdown("**Hand:**")
                card_html = create_card_display('', is_hidden=True, size='small')
                if card_html:
                    st.markdown(f"""
                    <div style='text-align: center;'>
                        {card_html}
                    </div>
                    """, unsafe_allow_html=True)
            
            # Player stats
            col_tokens, col_bet = st.columns(2)
            with col_tokens:
                st.metric("💰 Tokens", player_info.get('tokens', 0))
            with col_bet:
                st.metric("🎲 Bet This Round", player_info.get('bet_this_round', 0))
            
            if player_info.get('folded', False):
                st.error("FOLDED")


def create_stats_dashboard():
    st.sidebar.markdown("## 📊 Game Statistics")
    
    wins = st.session_state.wins
    total_games = wins['human'] + wins['ai'] + wins['ties']
    
    if total_games > 0:
        # Win rate pie chart
        fig = go.Figure(data=[go.Pie(
            labels=['Human Wins', 'AI Wins', 'Ties'],
            values=[wins['human'], wins['ai'], wins['ties']],
            marker_colors=['#28a745', '#dc3545', '#ffc107'],
            hole=0.4
        )])
        
        fig.update_layout(
            title="Win Distribution",
            height=300,
            showlegend=True
        )
        
        st.sidebar.plotly_chart(fig, use_container_width=True)
        
        # Detailed stats
        st.sidebar.metric("Total Games", total_games)
        if total_games > 0:
            human_rate = (wins['human'] / total_games) * 100
            st.sidebar.metric("Human Win Rate", f"{human_rate:.1f}%")
        
        # Recent games history
        if st.session_state.game_history:
            st.sidebar.markdown("### 📈 Recent Games")
            recent_games = st.session_state.game_history[-5:]
            for i, result in enumerate(reversed(recent_games)):
                icon = "🏆" if result == "human" else "🤖" if result == "ai" else "🤝"
                st.sidebar.write(f"{icon} Game {len(st.session_state.game_history) - i}")
    else:
        st.sidebar.info("Play some games to see statistics!")


def handle_human_action(game_info: Dict[str, Any]):
    if game_info.get('is_terminal', False):
        return None
    
    current_player = game_info.get('current_player', 0)
    if game_info['players'][current_player]['name'] != "Human Player":
        return None
    
    valid_actions = game_info.get('valid_actions', [])
    
    st.markdown("### 🎯 Your Turn - Choose an Action:")
    
    action_cols = st.columns(len(valid_actions))
    
    action_buttons = {}
    for i, action_name in enumerate(valid_actions):
        with action_cols[i]:
            button_style = {
                'FOLD': ('🚫', 'Fold', '#dc3545'),
                'CALL_CHECK': ('✅', 'Call/Check', '#28a745'),
                'RAISE': ('⬆️', 'Raise', '#fd7e14')
            }
            
            emoji, label, color = button_style.get(action_name, ('🎲', action_name, '#007bff'))
            
            if st.button(f"{emoji} {label}", key=f"action_{action_name}", use_container_width=True):
                return Action[action_name]
    
    return None


def execute_ai_turn(game_info: Dict[str, Any]):
    if game_info.get('is_terminal', False):
        return
    
    current_player = game_info.get('current_player', 0)
    if game_info['players'][current_player]['name'] == "Human Player":
        return
    
    # Get AI action
    valid_actions = [Action[name] for name in game_info.get('valid_actions', [])]
    if not valid_actions:
        return
    
    ai_action = st.session_state.ai_agent.get_action(game_info, valid_actions)
    
    # Show AI thinking animation
    with st.spinner(f"🤖 AI is thinking..."):
        time.sleep(1)  # Add suspense
    
    # Execute AI action
    result = st.session_state.game.step(ai_action)
    
    # Show AI action
    action_name = ai_action.name.replace('_', '/').title()
    st.success(f"🤖 AI chose: {action_name}")
    
    return result


def start_new_game():
    st.session_state.game = LeducGame("Human Player", "AI Opponent")
    game_info = st.session_state.game.reset()
    return game_info


def main():
    st.set_page_config(
        page_title="Leduc Hold'em AI",
        page_icon="🃏",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS
    st.markdown("""
    <style>
    .main > div {
        padding-top: 2rem;
    }
    .stButton > button {
        width: 100%;
        height: 3rem;
        font-size: 1.2rem;
        font-weight: bold;
        border-radius: 10px;
        border: 2px solid;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
    }
    </style>
    """, unsafe_allow_html=True)
    
    init_session_state()
    create_stats_dashboard()
    
    # Main game area
    st.title("🃏 Leduc Hold'em vs AI")
    st.markdown("*Test your poker skills against different AI opponents!*")
    
    # Game controls
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        # AI opponent selection
        ai_types = {
            "Random AI": RandomAgent("Random AI"),
            "Conservative AI": HeuristicAgent("Conservative AI", aggression=0.3),
            "Aggressive AI": HeuristicAgent("Aggressive AI", aggression=0.8)
        }
        
        # Add trained RL models
        available_models = st.session_state.model_manager.get_available_models()
        if available_models:
            ai_types.update({name: None for name in available_models.keys()})  # Placeholder, will load on selection
        
        selected_ai = st.selectbox("🤖 Choose Your Opponent:", list(ai_types.keys()))
        
        # Handle agent switching
        if st.session_state.ai_agent.name != selected_ai:
            if selected_ai in available_models:
                # Load RL agent
                rl_agent = st.session_state.model_manager.load_agent(selected_ai)
                if rl_agent:
                    st.session_state.ai_agent = rl_agent
                    st.success(f"✅ Loaded {selected_ai}")
                else:
                    st.error(f"❌ Failed to load {selected_ai}")
                    st.session_state.ai_agent = RandomAgent("Random AI")
            else:
                # Standard agent
                st.session_state.ai_agent = ai_types[selected_ai]
    
    with col2:
        if st.button("🎮 New Game", use_container_width=True):
            game_info = start_new_game()
            st.rerun()
    
    with col3:
        if st.button("📊 Reset Stats", use_container_width=True):
            st.session_state.wins = {'human': 0, 'ai': 0, 'ties': 0}
            st.session_state.game_history = []
            st.rerun()
    
    # Game display
    if st.session_state.game is None:
        st.info("🎯 Click 'New Game' to start playing!")
        return
    
    game_info = st.session_state.game._get_game_info()
    render_game_state(game_info)
    
    # Game interaction
    if not game_info.get('is_terminal', False):
        current_player = game_info.get('current_player', 0)
        
        if game_info['players'][current_player]['name'] == "Human Player":
            # Human turn
            action = handle_human_action(game_info)
            if action:
                result = st.session_state.game.step(action)
                st.session_state.logger.log_action(game_info, action, result[1])
                st.rerun()
        else:
            # AI turn
            ai_col1, ai_col2 = st.columns([1, 1])
            
            with ai_col1:
                if st.button("🎲 Let AI Play", use_container_width=True):
                    execute_ai_turn(game_info)
                    st.rerun()
            
            # Show RL agent insights if it's a trained RL agent
            with ai_col2:
                if isinstance(st.session_state.ai_agent, TrainedRLAgent):
                    if st.button("🧠 Show AI Thinking", use_container_width=True):
                        show_rl_agent_insights(game_info)
    else:
        # Game ended
        st.markdown("---")
        winner_info = determine_winner(game_info)
        
        if winner_info['winner']:
            if winner_info['winner'] == "Human Player":
                st.success(f"🎉 Congratulations! You won and earned {winner_info['pot']} tokens!")
                st.session_state.wins['human'] += 1
                st.session_state.game_history.append('human')
            else:
                st.error(f"😔 AI wins this round and takes {winner_info['pot']} tokens.")
                st.session_state.wins['ai'] += 1
                st.session_state.game_history.append('ai')
        else:
            st.warning(f"🤝 It's a tie! Pot of {winner_info['pot']} tokens is split.")
            st.session_state.wins['ties'] += 1
            st.session_state.game_history.append('tie')
        
        # Show final hands
        st.markdown("### 👁️ Final Hands Revealed")
        final_cols = st.columns(2)
        for i, player_info in enumerate(game_info['players']):
            with final_cols[i]:
                st.markdown(f"**{player_info['name']}:**")
                card_html = create_card_display(player_info.get('hand', ''), size='small')
                if card_html:
                    st.markdown(f"""
                    <div style='text-align: center;'>
                        {card_html}
                    </div>
                    """, unsafe_allow_html=True)
        
        # Log complete game
        st.session_state.logger.log_complete_game(game_info, winner_info['winner'])
        
        if st.button("🔄 Play Again", use_container_width=True):
            game_info = st.session_state.game.new_hand()
            st.rerun()


def show_rl_agent_insights(game_info: Dict[str, Any]):
    """Display RL agent's thinking process."""
    if not isinstance(st.session_state.ai_agent, TrainedRLAgent):
        return
    
    agent = st.session_state.ai_agent
    
    st.markdown("### 🧠 RL Agent Analysis")
    
    # Get valid actions for current player
    current_player = game_info.get('current_player', 0)
    if current_player != 1:  # AI is player 1
        st.warning("It's not the AI's turn!")
        return
    
    valid_actions = st.session_state.game.get_valid_actions(current_player)
    
    if not valid_actions:
        st.warning("No valid actions available!")
        return
    
    # Get Q-values and probabilities
    q_values = agent.get_q_values(game_info)
    action_probs = agent.get_action_probabilities(game_info, valid_actions)
    confidence = agent.get_confidence(game_info, valid_actions)
    
    # Display insights
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Q-Values (Action Values):**")
        for action in valid_actions:
            q_val = q_values[action.name]
            st.metric(f"{action.name.replace('_', '/')}", f"{q_val:.3f}")
    
    with col2:
        st.markdown("**Action Probabilities:**")
        for action_name, prob in action_probs.items():
            st.metric(f"{action_name.replace('_', '/')}", f"{prob:.1%}")
    
    # Confidence meter
    st.markdown("**AI Confidence:**")
    st.progress(confidence)
    st.caption(f"Confidence: {confidence:.1%}")
    
    # Model info
    with st.expander("Model Information"):
        model_info = agent.get_model_info()
        for key, value in model_info.items():
            st.text(f"{key.replace('_', ' ').title()}: {value}")


def determine_winner(game_info: Dict[str, Any]) -> Dict[str, Any]:
    # Use the game engine's winner determination logic
    players = game_info['players']
    
    # Check for folds
    for i, player in enumerate(players):
        if player.get('folded', False):
            winner = players[1-i]['name']
            return {'winner': winner, 'pot': game_info['pot'], 'reason': 'opponent folded'}
    
    # Use the game engine's _determine_winner method for showdown
    winner_id = st.session_state.game._determine_winner()
    
    if winner_id is not None:
        winner_name = players[winner_id]['name']
        return {'winner': winner_name, 'pot': game_info['pot'], 'reason': 'showdown'}
    else:
        # Tie
        return {'winner': None, 'pot': game_info['pot'], 'reason': 'tie'}


if __name__ == "__main__":
    main()