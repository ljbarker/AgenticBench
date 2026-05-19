"""Database management for storing results."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Dict, List

from core.models import BenchmarkMetrics, BenchmarkResult

# Default database path expressed as a Path so it is constructed correctly on
# all platforms (forward-slash literals work everywhere Python runs, but using
# Path makes the intent explicit and avoids any future copy-paste errors).
_DEFAULT_DB_PATH = Path("results") / "experiments.db"


class ResultDatabase:
    """SQLite database for storing benchmark results."""

    def __init__(self, db_path: str = str(_DEFAULT_DB_PATH)):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def close(self) -> None:
        """No-op kept for API symmetry; connections are opened per-operation.

        On Windows, SQLite holds a file lock for the lifetime of each
        ``sqlite3.Connection`` object.  Because ``ResultDatabase`` opens a new
        connection for every public method and closes it via the context manager,
        there is normally nothing to release here.  Callers that need to delete
        the database file immediately after use (e.g. tests) should call this
        method to make the intent explicit and to allow future implementations
        that cache a connection to clean up correctly.
        """

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _init_db(self) -> None:
        with self._connect() as connection:
            cursor = connection.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    framework TEXT NOT NULL,
                    agent_pattern TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    benchmark TEXT NOT NULL,
                    config TEXT NOT NULL,
                    benchmark_metadata TEXT,
                    system_info TEXT
                )
                """
            )
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS trial_results (
                    experiment_id TEXT NOT NULL,
                    trial_index INTEGER NOT NULL,
                    started_at TEXT NOT NULL,
                    duration REAL NOT NULL,
                    total_energy_j REAL NOT NULL,
                    avg_power_w REAL NOT NULL,
                    peak_power_w REAL NOT NULL,
                    cpu_energy_j REAL NOT NULL,
                    gpu_energy_j REAL NOT NULL,
                    memory_energy_j REAL NOT NULL,
                    estimated_energy INTEGER NOT NULL,
                    accuracy REAL NOT NULL,
                    avg_score REAL NOT NULL,
                    success_rate REAL NOT NULL,
                    avg_latency REAL NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    num_tool_calls INTEGER NOT NULL,
                    PRIMARY KEY (experiment_id, trial_index),
                    FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id)
                )
                """
            )
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS task_results (
                    experiment_id TEXT NOT NULL,
                    trial_index INTEGER NOT NULL,
                    task_id TEXT NOT NULL,
                    success INTEGER NOT NULL,
                    score REAL NOT NULL,
                    latency REAL NOT NULL,
                    tokens INTEGER NOT NULL,
                    tool_calls INTEGER NOT NULL,
                    num_turns INTEGER NOT NULL,
                    output TEXT,
                    normalized_prediction TEXT,
                    error TEXT,
                    trace TEXT,
                    metadata TEXT,
                    PRIMARY KEY (experiment_id, trial_index, task_id),
                    FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id)
                )
                """
            )
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS benchmark_metrics (
                    experiment_id TEXT PRIMARY KEY,
                    accuracy REAL NOT NULL,
                    avg_score REAL NOT NULL,
                    score_std REAL NOT NULL,
                    success_rate REAL NOT NULL,
                    avg_latency REAL NOT NULL,
                    latency_std REAL NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    avg_tokens_per_task REAL NOT NULL,
                    num_tool_calls INTEGER NOT NULL,
                    avg_tool_calls_per_task REAL NOT NULL,
                    total_energy_j REAL NOT NULL,
                    energy_std_j REAL NOT NULL,
                    energy_per_task REAL NOT NULL,
                    avg_power_w REAL NOT NULL,
                    energy_per_token REAL NOT NULL,
                    performance_energy_ratio REAL NOT NULL,
                    completed_tasks INTEGER NOT NULL,
                    estimated_energy INTEGER NOT NULL,
                    FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id)
                )
                """
            )
            connection.commit()
            # Migrate existing databases that predate the system_info column.
            self._migrate_add_system_info(connection)

    def _migrate_add_system_info(self, connection: sqlite3.Connection) -> None:
        """Add system_info column to experiments table if it doesn't exist yet.

        Safe to call on both new and existing databases — ALTER TABLE is a
        no-op if the column already exists (caught and ignored).
        """
        try:
            connection.execute("ALTER TABLE experiments ADD COLUMN system_info TEXT")
            connection.commit()
        except sqlite3.OperationalError:
            pass  # column already exists — nothing to do

    def save_result(self, result: BenchmarkResult) -> None:
        system_info_json = (
            json.dumps(result.system_info.to_dict())
            if result.system_info is not None
            else None
        )
        with self._connect() as connection:
            cursor = connection.cursor()
            cursor.execute(
                """
                INSERT OR REPLACE INTO experiments
                (experiment_id, timestamp, framework, agent_pattern, model_name, benchmark,
                 config, benchmark_metadata, system_info)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.experiment_id,
                    result.timestamp.isoformat(),
                    result.framework,
                    result.agent_pattern,
                    result.model_name,
                    result.benchmark_name,
                    json.dumps(result.config),
                    json.dumps(result.benchmark_metadata),
                    system_info_json,
                ),
            )
            cursor.execute("DELETE FROM trial_results WHERE experiment_id = ?", (result.experiment_id,))
            cursor.execute("DELETE FROM task_results WHERE experiment_id = ?", (result.experiment_id,))
            cursor.execute("DELETE FROM benchmark_metrics WHERE experiment_id = ?", (result.experiment_id,))

            for trial in result.trial_results:
                cursor.execute(
                    """
                    INSERT INTO trial_results
                    (experiment_id, trial_index, started_at, duration, total_energy_j, avg_power_w, peak_power_w,
                     cpu_energy_j, gpu_energy_j, memory_energy_j, estimated_energy, accuracy, avg_score,
                     success_rate, avg_latency, total_tokens, num_tool_calls)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        result.experiment_id,
                        trial.trial_index,
                        trial.started_at.isoformat(),
                        trial.duration,
                        trial.energy.total_energy_j,
                        trial.energy.avg_power_w,
                        trial.energy.peak_power_w,
                        trial.energy.cpu_energy_j,
                        trial.energy.gpu_energy_j,
                        trial.energy.memory_energy_j,
                        int(trial.energy.is_estimated),
                        trial.metrics.accuracy,
                        trial.metrics.avg_score,
                        trial.metrics.success_rate,
                        trial.metrics.avg_latency,
                        trial.metrics.total_tokens,
                        trial.metrics.num_tool_calls,
                    ),
                )
                for task_result in trial.task_results:
                    cursor.execute(
                        """
                        INSERT INTO task_results
                        (experiment_id, trial_index, task_id, success, score, latency, tokens, tool_calls, num_turns,
                         output, normalized_prediction, error, trace, metadata)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            result.experiment_id,
                            trial.trial_index,
                            task_result.task_id,
                            int(task_result.success),
                            task_result.score,
                            task_result.latency,
                            task_result.tokens,
                            task_result.tool_calls,
                            task_result.num_turns,
                            task_result.output,
                            # Store strings directly; only JSON-encode non-string types
                            task_result.normalized_prediction
                            if isinstance(task_result.normalized_prediction, (str, type(None)))
                            else json.dumps(task_result.normalized_prediction),
                            task_result.error,
                            json.dumps(task_result.trace),
                            json.dumps(task_result.metadata),
                        ),
                    )

            self._insert_aggregate_metrics(cursor, result.experiment_id, result.metrics)
            connection.commit()

    def _insert_aggregate_metrics(self, cursor: sqlite3.Cursor, experiment_id: str, metrics: BenchmarkMetrics) -> None:
        cursor.execute(
            """
            INSERT INTO benchmark_metrics
            (experiment_id, accuracy, avg_score, score_std, success_rate, avg_latency, latency_std,
             total_tokens, avg_tokens_per_task, num_tool_calls, avg_tool_calls_per_task, total_energy_j,
             energy_std_j, energy_per_task, avg_power_w, energy_per_token, performance_energy_ratio,
             completed_tasks, estimated_energy)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                experiment_id,
                metrics.accuracy,
                metrics.avg_score,
                metrics.score_std,
                metrics.success_rate,
                metrics.avg_latency,
                metrics.latency_std,
                metrics.total_tokens,
                metrics.avg_tokens_per_task,
                metrics.num_tool_calls,
                metrics.avg_tool_calls_per_task,
                metrics.total_energy_j,
                metrics.energy_std_j,
                metrics.energy_per_task,
                metrics.avg_power_w,
                metrics.energy_per_token,
                metrics.performance_energy_ratio,
                metrics.completed_tasks,
                int(metrics.estimated_energy),
            ),
        )

    def get_experiment_summaries(self) -> List[Dict[str, object]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT e.experiment_id, e.timestamp, e.framework, e.agent_pattern, e.model_name, e.benchmark,
                       m.avg_score, m.score_std, m.success_rate, m.avg_latency, m.total_energy_j,
                       m.performance_energy_ratio, m.completed_tasks, m.estimated_energy
                FROM experiments e
                JOIN benchmark_metrics m ON m.experiment_id = e.experiment_id
                ORDER BY e.timestamp DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def get_experiment_detail(self, experiment_id: str) -> Dict[str, object]:
        with self._connect() as connection:
            experiment = connection.execute(
                "SELECT * FROM experiments WHERE experiment_id = ?",
                (experiment_id,),
            ).fetchone()
            metrics = connection.execute(
                "SELECT * FROM benchmark_metrics WHERE experiment_id = ?",
                (experiment_id,),
            ).fetchone()
            trials = connection.execute(
                "SELECT * FROM trial_results WHERE experiment_id = ? ORDER BY trial_index",
                (experiment_id,),
            ).fetchall()
            tasks = connection.execute(
                "SELECT * FROM task_results WHERE experiment_id = ? ORDER BY trial_index, task_id",
                (experiment_id,),
            ).fetchall()

        if experiment is None or metrics is None:
            raise ValueError(f"Experiment '{experiment_id}' not found")

        exp_dict = dict(experiment)
        # Parse system_info JSON if present
        raw_si = exp_dict.get("system_info")
        exp_dict["system_info"] = json.loads(raw_si) if raw_si else None

        return {
            "experiment": exp_dict,
            "metrics": dict(metrics),
            "trials": [dict(row) for row in trials],
            "tasks": [dict(row) for row in tasks],
        }
