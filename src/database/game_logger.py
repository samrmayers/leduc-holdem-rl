import sqlite3
import json
import datetime
from typing import Dict, List, Any, Optional
from pathlib import Path


class GameLogger:
    def __init__(self, db_path: str = "data/leduc_games.db"):
        self.db_path = db_path
        self._ensure_db_directory()
        self._init_database()
    
    def _ensure_db_directory(self):
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
    
    def _init_database(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS games (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    player1_name TEXT NOT NULL,
                    player2_name TEXT NOT NULL,
                    winner TEXT,
                    total_rounds INTEGER,
                    final_pot INTEGER,
                    game_data TEXT
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS actions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    game_id INTEGER,
                    round_number INTEGER,
                    player_id INTEGER,
                    action TEXT,
                    game_state TEXT,
                    reward REAL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (game_id) REFERENCES games (id)
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS training_data (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    game_id INTEGER,
                    observation TEXT,
                    action INTEGER,
                    reward REAL,
                    next_observation TEXT,
                    done BOOLEAN,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (game_id) REFERENCES games (id)
                )
            """)
    
    def start_game(self, player1_name: str, player2_name: str) -> int:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                INSERT INTO games (player1_name, player2_name)
                VALUES (?, ?)
            """, (player1_name, player2_name))
            return cursor.lastrowid
    
    def log_action(self, game_info: Dict[str, Any], action, reward: float, game_id: Optional[int] = None):
        if game_id is None:
            # Create new game if not provided
            players = game_info.get('players', [])
            player1_name = players[0].get('name', 'Player 1') if len(players) > 0 else 'Player 1'
            player2_name = players[1].get('name', 'Player 2') if len(players) > 1 else 'Player 2'
            game_id = self.start_game(player1_name, player2_name)
        
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO actions (game_id, round_number, player_id, action, game_state, reward)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                game_id,
                game_info.get('round', 1),
                game_info.get('current_player', 0),
                str(action),
                json.dumps(game_info),
                reward
            ))
    
    def log_training_experience(self, game_id: int, observation: List[float], action: int, 
                               reward: float, next_observation: List[float], done: bool):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO training_data (game_id, observation, action, reward, next_observation, done)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                game_id,
                json.dumps(observation),
                action,
                reward,
                json.dumps(next_observation),
                done
            ))
    
    def log_complete_game(self, final_game_info: Dict[str, Any], winner: str, game_id: Optional[int] = None):
        if game_id is None:
            players = final_game_info.get('players', [])
            player1_name = players[0].get('name', 'Player 1') if len(players) > 0 else 'Player 1'
            player2_name = players[1].get('name', 'Player 2') if len(players) > 1 else 'Player 2'
            game_id = self.start_game(player1_name, player2_name)
        
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                UPDATE games 
                SET winner = ?, total_rounds = ?, final_pot = ?, game_data = ?
                WHERE id = ?
            """, (
                winner,
                final_game_info.get('round', 1),
                final_game_info.get('pot', 0),
                json.dumps(final_game_info),
                game_id
            ))
    
    def get_training_data(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        query = """
            SELECT observation, action, reward, next_observation, done
            FROM training_data
            ORDER BY timestamp DESC
        """
        
        if limit:
            query += f" LIMIT {limit}"
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(query)
            results = cursor.fetchall()
        
        training_data = []
        for row in results:
            training_data.append({
                'observation': json.loads(row[0]),
                'action': row[1],
                'reward': row[2],
                'next_observation': json.loads(row[3]),
                'done': row[4]
            })
        
        return training_data
    
    def get_game_statistics(self) -> Dict[str, Any]:
        with sqlite3.connect(self.db_path) as conn:
            # Total games
            total_games = conn.execute("SELECT COUNT(*) FROM games WHERE winner IS NOT NULL").fetchone()[0]
            
            # Win statistics
            win_stats = conn.execute("""
                SELECT winner, COUNT(*) 
                FROM games 
                WHERE winner IS NOT NULL 
                GROUP BY winner
            """).fetchall()
            
            # Average game length
            avg_rounds = conn.execute("""
                SELECT AVG(total_rounds) 
                FROM games 
                WHERE total_rounds IS NOT NULL
            """).fetchone()[0] or 0
            
            # Recent games
            recent_games = conn.execute("""
                SELECT player1_name, player2_name, winner, final_pot, timestamp
                FROM games 
                WHERE winner IS NOT NULL
                ORDER BY timestamp DESC 
                LIMIT 10
            """).fetchall()
        
        return {
            'total_games': total_games,
            'win_statistics': dict(win_stats),
            'average_rounds': round(avg_rounds, 2),
            'recent_games': [
                {
                    'player1': row[0],
                    'player2': row[1], 
                    'winner': row[2],
                    'final_pot': row[3],
                    'timestamp': row[4]
                } for row in recent_games
            ]
        }
    
    def export_training_dataset(self, output_file: str = "data/training_dataset.json"):
        training_data = self.get_training_data()
        
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, 'w') as f:
            json.dump(training_data, f, indent=2)
        
        return len(training_data)
    
    def clear_data(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM training_data")
            conn.execute("DELETE FROM actions") 
            conn.execute("DELETE FROM games")
            conn.commit()