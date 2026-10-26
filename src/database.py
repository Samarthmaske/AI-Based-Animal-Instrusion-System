import sqlite3
from pathlib import Path

import pandas as pd

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "detections.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
_OWNED_CONNECTION_IDS = set()


def get_connection():
    """Return a SQLite connection to the detections database."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    _OWNED_CONNECTION_IDS.add(id(conn))
    return conn


def init_db():
    """Create the detections table if it does not already exist."""
    create_table_sql = """
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            animal_name TEXT,
            confidence FLOAT,
            risk_level TEXT,
            camera_id TEXT,
            camera_location TEXT,
            user_distance_km FLOAT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """
    create_users_table_sql = """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            phone TEXT NOT NULL,
            email TEXT NOT NULL,
            password TEXT NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """
    conn = get_connection()
    try:
        conn.execute(create_table_sql)
        conn.execute(create_users_table_sql)
    except sqlite3.Error as exc:
        raise RuntimeError(f"Failed to initialize database: {exc}") from exc
    finally:
        if id(conn) in _OWNED_CONNECTION_IDS:
            conn.close()
            _OWNED_CONNECTION_IDS.discard(id(conn))


def log_detection(animal_name, confidence, risk_level, camera_id, camera_loc, distance_km):
    """Insert a detection record into the database."""
    insert_sql = """
        INSERT INTO detections (
            animal_name,
            confidence,
            risk_level,
            camera_id,
            camera_location,
            user_distance_km
        ) VALUES (?, ?, ?, ?, ?, ?)
    """
    conn = get_connection()
    try:
        conn.execute(
            insert_sql,
            (animal_name, confidence, risk_level, camera_id, camera_loc, distance_km),
        )
        conn.commit()
    except sqlite3.Error as exc:
        raise RuntimeError(f"Failed to log detection: {exc}") from exc
    finally:
        if id(conn) in _OWNED_CONNECTION_IDS:
            conn.close()
            _OWNED_CONNECTION_IDS.discard(id(conn))


def log_detection_async(animal_name, confidence, risk_level, camera_id, camera_loc, distance_km):
    """Insert a detection record asynchronously in a background daemon thread.

    Prevents SQLite disk commit (fsync) I/O from stalling the live video rendering loop.
    """
    import threading
    threading.Thread(
        target=log_detection,
        args=(animal_name, confidence, risk_level, camera_id, camera_loc, distance_km),
        daemon=True,
    ).start()


def get_all_detections():
    """Return all detection records as a pandas DataFrame."""
    conn = get_connection()
    try:
        df = pd.read_sql_query("SELECT * FROM detections ORDER BY timestamp DESC", conn)
        return df
    except sqlite3.Error as exc:
        raise RuntimeError(f"Failed to read detections: {exc}") from exc
    finally:
        if id(conn) in _OWNED_CONNECTION_IDS:
            conn.close()
            _OWNED_CONNECTION_IDS.discard(id(conn))


def delete_all_detections():
    """Delete all detection records from the database."""
    conn = get_connection()
    try:
        conn.execute("DELETE FROM detections")
        conn.commit()
    except sqlite3.Error as exc:
        raise RuntimeError(f"Failed to delete detections: {exc}") from exc
    finally:
        if id(conn) in _OWNED_CONNECTION_IDS:
            conn.close()
            _OWNED_CONNECTION_IDS.discard(id(conn))


def get_detection_stats():
    """Return summary counts for total, high-risk, and low-risk detections."""
    stats_sql = """
        SELECT
            COUNT(*) AS total_detections,
            SUM(CASE WHEN UPPER(risk_level) = 'HIGH' THEN 1 ELSE 0 END) AS high_risk_count,
            SUM(CASE WHEN UPPER(risk_level) = 'LOW' THEN 1 ELSE 0 END) AS low_risk_count
        FROM detections
    """
    conn = get_connection()
    try:
        cursor = conn.execute(stats_sql)
        row = cursor.fetchone()
        return {
            "total_detections": row[0] or 0,
            "high_risk_count": row[1] or 0,
            "low_risk_count": row[2] or 0,
        }
    except sqlite3.Error as exc:
        raise RuntimeError(f"Failed to compute detection stats: {exc}") from exc
    finally:
        if id(conn) in _OWNED_CONNECTION_IDS:
            conn.close()
            _OWNED_CONNECTION_IDS.discard(id(conn))


def register_user(username, phone, email, password):
    """Register a new user for alerts."""
    insert_sql = """
        INSERT INTO users (username, phone, email, password)
        VALUES (?, ?, ?, ?)
    """
    conn = get_connection()
    try:
        conn.execute(insert_sql, (username, phone, email, password))
        conn.commit()
    except sqlite3.Error as exc:
        raise RuntimeError(f"Failed to register user: {exc}") from exc
    finally:
        if id(conn) in _OWNED_CONNECTION_IDS:
            conn.close()
            _OWNED_CONNECTION_IDS.discard(id(conn))


def get_all_users():
    """Retrieve all registered users."""
    conn = get_connection()
    try:
        cursor = conn.execute("SELECT * FROM users")
        return [dict(row) for row in cursor.fetchall()]
    except sqlite3.Error as exc:
        raise RuntimeError(f"Failed to fetch users: {exc}") from exc
    finally:
        if id(conn) in _OWNED_CONNECTION_IDS:
            conn.close()
            _OWNED_CONNECTION_IDS.discard(id(conn))


def update_user(user_id, username, phone, email, password=None):
    """Update an existing user's details."""
    conn = get_connection()
    try:
        if password:
            update_sql = "UPDATE users SET username=?, phone=?, email=?, password=? WHERE id=?"
            conn.execute(update_sql, (username, phone, email, password, user_id))
        else:
            update_sql = "UPDATE users SET username=?, phone=?, email=? WHERE id=?"
            conn.execute(update_sql, (username, phone, email, user_id))
        conn.commit()
    except sqlite3.Error as exc:
        raise RuntimeError(f"Failed to update user: {exc}") from exc
    finally:
        if id(conn) in _OWNED_CONNECTION_IDS:
            conn.close()
            _OWNED_CONNECTION_IDS.discard(id(conn))
