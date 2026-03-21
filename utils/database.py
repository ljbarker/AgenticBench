"""Database management for storing results"""
import sqlite3
import json
from pathlib import Path
from typing import List
from core.models import BenchmarkResult

class ResultDatabase:
    """SQLite database for storing benchmark results"""
    
    def __init__(self, db_path: str = "results/experiments.db"):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
    
    def _init_db(self):
        """Initialize database schema"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id TEXT UNIQUE,
                timestamp DATETIME,
                framework TEXT,
                agent_pattern TEXT,
                model_name TEXT,
                benchmark TEXT,
                config TEXT
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id TEXT,
                task_id TEXT,
                accuracy REAL,
                latency REAL,
                total_energy_j REAL,
                cpu_energy_j REAL,
                gpu_energy_j REAL,
                avg_power_w REAL,
                total_tokens INTEGER,
                num_tool_calls INTEGER,
                num_turns INTEGER,
                trace TEXT,
                FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id)
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS benchmark_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id TEXT,
                avg_accuracy REAL,
                avg_latency REAL,
                avg_energy_j REAL,
                total_energy_j REAL,
                accuracy_per_joule REAL,
                FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id)
            )
        """)
        
        conn.commit()
        conn.close()
    
    def save_result(self, result: BenchmarkResult):
        """Save benchmark result to database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Insert experiment
        cursor.execute("""
            INSERT OR REPLACE INTO experiments 
            (experiment_id, timestamp, framework, agent_pattern, model_name, benchmark, config)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            result.experiment_id,
            result.timestamp.isoformat(),
            result.framework,
            result.agent_pattern,
            result.model_name,
            result.benchmark_name,
            json.dumps(result.config)
        ))
        
        # Insert metrics
        cursor.execute("""
            INSERT INTO benchmark_metrics
            (experiment_id, avg_accuracy, avg_latency, avg_energy_j, total_energy_j, accuracy_per_joule)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            result.experiment_id,
            result.metrics.accuracy,
            result.metrics.avg_latency,
            result.metrics.energy_per_task,
            result.metrics.total_energy_j,
            result.metrics.performance_energy_ratio
        ))
        
        conn.commit()
        conn.close()
    
    def get_results(self, experiment_id: str = None) -> List[dict]:
        """Retrieve results from database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        if experiment_id:
            cursor.execute("SELECT * FROM experiments WHERE experiment_id = ?", (experiment_id,))
        else:
            cursor.execute("SELECT * FROM experiments")
        
        results = cursor.fetchall()
        conn.close()
        
        return results
