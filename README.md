# 🃏 Leduc Hold'em RL

I wanted to try creating a poker-playing model using reinforcement learning. I started with a basic DQN agent training against random opponents, and initially I was pretty excited by my first model. It was winning 80%+ of games! But when I actually played against it, I quickly realized something was very wrong. 

The AI was a classic "calling station"; it would call almost any bet and rarely fold, even when it was clearly beaten. Sure, it won against random opponents who played terribly, but against any reasonable opponent who could bluff or value bet properly, it was just hemorrhaging chips.

So I implemented fold-aware training with aggressive opponents to combat this behavior. The model learned to fold more strategically, but I still found that it was inconsistent and easy for me to beat. The behavioral improvement was there, but it wasn't robust enough.

Finally, I implemented a full curriculum learning pipeline: starting with random opponents, progressing through mixed opponents, and finishing with self-play. But even after all this, I still find that **win rate and profitability aren't always the same thing**. A model can win more games but still lose more tokens overall due to bet sizing and aggression patterns.

This project taught me that poker AI is way more nuanced than I expected, and that training robust poker behavior requires careful opponent selection and curriculum design. I also didn't know much about poker to start, so thinking through how to train a model well to beat a human was challenging, as I had to learn the same thing for myself. Most of the progressions I made to my models came from playing against them, and figuring out what behaviors would make the model stronger.

## 🎯 Final Results

![Training Results](final_training_results_dashboard.png)

Note: these results look different every run! The behavior is very variable as poker is stochastic, and how the first few rounds look can influence each model's behavior as the games progress.
**Key Insights:**
- **Original Model**: 80+% win rate vs random, but only 4% fold rate (classic calling station)
- **Fold-Aware Model**: Better strategic folding (60+% fold rate), more balanced play
- **Mixed-Opponents Model**: Most robust across different opponent types (30ish% fold rate vs aggressive)

**Head-to-Head Tournament Results:**
- Fold-Aware vs Original: 42% - 48% (even though original wins more, fold-aware ends with more tokens. This phenomenon was one of the reasons I wanted a model that knew win rates does not equal final token count, and why my first model is so aggressive, because it did not consider its long term token amount.)
- Mixed-Opponents vs Original: 45% - 35% (mixed opponent model crushes original, but also suffers against fold-aware. However, this is not always the case, it depends on the run.)

## ✨ What I Built

### 🎮 Core Game Engine
- **Complete Leduc Hold'em Implementation**: 6-card deck (2J, 2Q, 2K), 2 rounds, proper betting mechanics (I had to learn "call" "raise" etc)
- **RL Environment**: 14-dimensional state space optimized for neural network training (tried to keep it simple)

### 🤖 AI Training Pipeline
- **Curriculum Learning**: 3-stage training pipeline (Random → Mixed → Self-play)
- **DQN/Dueling DQN**: Deep Q-Networks with prioritized experience replay
- **Anti-Calling Station**: Specialized training to fix over-calling behavior
- **Multiple Opponent Types**: Random, Conservative, Aggressive, and Trained agents

### 🎨 Web Interface
- **Interactive Gameplay**: Play against trained AI models
- **Real-Time Visualization**: Animated cards, pot display, player stats
- **Game Statistics**: Win rates and performance tracking

## 🚀 Try It Yourself

### Installation
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Play Against My Trained Models
```bash
streamlit run src/ui/streamlit_app.py
```

### Train Your Own AI
```bash
# Complete curriculum training (recommended)
python train_curriculum.py

# Reproduce my specific experiments
python enhanced_training.py          # Anti-calling station training
python human_style_training.py       # Human-style aggressive training

# Generate the final dashboard
python create_final_dashboard.py
```

### Available Pre-Trained Models
- `poker_master_dueling_FINAL_MASTER.pth` - Original strong model (calling station)
- `fold_master_v1_FINAL.pth` - Improved model with better folding behavior
- `mixed_opponents_master_FINAL.pth` - Most balanced model from curriculum learning

## 🎯 Training Pipeline Details

### Curriculum Learning (Recommended)
```bash
python train_curriculum.py
```
**3-Stage Pipeline:**
1. **Foundation** (5k episodes): vs Random opponents - builds basic poker knowledge
2. **Adaptation** (10k episodes): vs Mixed opponents (50% Aggressive, 30% Conservative, 20% Random) - learns balance
3. **Mastery** (15k episodes): Self-play training - refines strategy against itself

### Specialized Training Scripts
- `enhanced_training.py` - Fixes calling station behavior (teaches strategic folding)
- `human_style_training.py` - Trains against human-like aggressive opponents
- `create_final_dashboard.py` - Generates comprehensive results comparison

## 📊 Game Rules (Leduc Hold'em)
1. **Setup**: 6 cards (2J, 2Q, 2K), 2 players, 1 token ante each
2. **Round 1**: Each player gets 1 private card, betting round (1 token raise max)
3. **Round 2**: Community card revealed, second betting round (2 token raise max) 
4. **Showdown**: Pairs beat high card, ties split pot
   - Pairs: Same rank as community card
   - High Card: Highest individual card wins

## 🏗️ Key Components
- `src/training/trainer.py` - Main training orchestrator with curriculum support
- `src/agents/dqn_agent.py` - DQN/Dueling DQN implementation with prioritized replay
- `src/agents/rl_environment.py` - RL training environment with 14D state space
- `src/ui/streamlit_app.py` - Interactive web interface for playing against AI
- `create_final_dashboard.py` - Comprehensive evaluation and visualization

## 🔍 What I Learned

1. **Behavioral vs Performance**: Better poker behavior doesn't always mean higher win rates
2. **Opponent Diversity**: Training against varied opponents creates more robust agents
3. **Curriculum Importance**: Progressive difficulty leads to better learning outcomes
4. **Evaluation Complexity**: Win rate vs profitability can tell very different stories

---

**Want to see if you can beat my AI? Give it a try! 🏆**