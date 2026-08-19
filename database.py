"""Lightweight SQLite persistence layer.

In a production/big-data deployment this module is the seam you'd swap out:
replace sqlite3 with a Postgres/MySQL connection pool (e.g. via SQLAlchemy)
without touching any calling code, since every function here already
returns plain dicts/lists.
"""
import sqlite3
import time
from pathlib import Path

DB_PATH = Path(__file__).parent / "db" / "canopy.db"
DB_PATH.parent.mkdir(exist_ok=True)


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            reference TEXT NOT NULL,
            timestamp REAL NOT NULL,
            filename TEXT,
            predicted_class TEXT NOT NULL,
            confidence REAL NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def log_prediction(reference, filename, predicted_class, confidence):
    conn = get_conn()
    conn.execute(
        """INSERT INTO predictions
           (reference, timestamp, filename, predicted_class, confidence)
           VALUES (?, ?, ?, ?, ?)""",
        (reference, time.time(), filename, predicted_class, confidence),
    )
    conn.commit()
    conn.close()


def log_predictions_batch(records):
    """Batch-insert multiple predictions efficiently in a single transaction.
    
    Args:
        records: list of tuples (reference, filename, predicted_class, confidence)
    """
    if not records:
        return
    now = time.time()
    rows = [(r[0], now, r[1], r[2], r[3]) for r in records]
    conn = get_conn()
    conn.executemany(
        """INSERT INTO predictions
           (reference, timestamp, filename, predicted_class, confidence)
           VALUES (?, ?, ?, ?, ?)""",
        rows,
    )
    conn.commit()
    conn.close()


def get_recent_predictions(limit=20):
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [
        {
            "id": r["id"],
            "reference": r["reference"],
            "timestamp": r["timestamp"],
            "filename": r["filename"],
            "predicted_class": r["predicted_class"],
            "confidence": r["confidence"],
        }
        for r in rows
    ]


def get_prediction_count():
    conn = get_conn()
    n = conn.execute("SELECT COUNT(*) as c FROM predictions").fetchone()["c"]
    conn.close()
    return n
