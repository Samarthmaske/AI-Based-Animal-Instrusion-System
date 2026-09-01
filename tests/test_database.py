import sqlite3
import tempfile
from pathlib import Path

import pandas as pd

import src.database as database


def setup_temp_db(monkeypatch):
    temp_dir = tempfile.TemporaryDirectory()
    db_path = Path(temp_dir.name) / "detections.db"
    monkeypatch.setattr(database, "DB_PATH", db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return temp_dir


def test_delete_all_detections_removes_records(monkeypatch):
    temp_dir = setup_temp_db(monkeypatch)
    try:
        database.init_db()
        database.log_detection(
            animal_name="tiger",
            confidence=0.95,
            risk_level="HIGH",
            camera_id="cam1",
            camera_loc="12.34, 56.78",
            distance_km=1.2,
        )
        database.log_detection(
            animal_name="deer",
            confidence=0.60,
            risk_level="LOW",
            camera_id="cam2",
            camera_loc="12.34, 56.78",
            distance_km=3.1,
        )

        detections_df = database.get_all_detections()
        assert len(detections_df) == 2

        database.delete_all_detections()
        empty_df = database.get_all_detections()
        assert empty_df.empty
    finally:
        temp_dir.cleanup()


def test_get_detection_stats_counts_high_and_low(monkeypatch):
    temp_dir = setup_temp_db(monkeypatch)
    try:
        database.init_db()
        database.log_detection(
            animal_name="lion",
            confidence=0.90,
            risk_level="HIGH",
            camera_id="cam1",
            camera_loc="12.34, 56.78",
            distance_km=0.5,
        )
        database.log_detection(
            animal_name="sheep",
            confidence=0.45,
            risk_level="low",
            camera_id="cam2",
            camera_loc="12.34, 56.78",
            distance_km=5.0,
        )

        stats = database.get_detection_stats()
        assert stats["total_detections"] == 2
        assert stats["high_risk_count"] == 1
        assert stats["low_risk_count"] == 1
    finally:
        temp_dir.cleanup()
