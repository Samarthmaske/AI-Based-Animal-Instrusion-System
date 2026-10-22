import sqlite3

import pytest

from src import database
from src.risk_engine import calculate_distance, evaluate_risk


def test_calculate_distance_known_values():
    # Coordinates separated by approximately 2 km and 13.6 km
    point_a = (12.9715987, 77.5945660)
    point_b = (12.9900000, 77.5945660)
    point_c = (12.9715987, 77.7200000)

    distance_ab = calculate_distance(point_a, point_b)
    distance_ac = calculate_distance(point_a, point_c)

    assert pytest.approx(distance_ab, rel=0.05, abs=0.05) == 2.03
    assert pytest.approx(distance_ac, rel=0.05, abs=0.2) == 13.61


@pytest.mark.parametrize(
    "animal_name,distance_km,expected_risk",
    [
        ("tiger", 4.0, "HIGH"),
        ("tiger", 6.0, "LOW"),
        ("deer", 0.5, "HIGH"),
        ("deer", 2.0, "LOW"),
    ],
)
def test_evaluate_risk_edge_cases(animal_name, distance_km, expected_risk):
    result = evaluate_risk(animal_name, distance_km)

    assert result["risk_level"] == expected_risk
    assert isinstance(result["reason"], str)
    assert animal_name in result["reason"]


@pytest.fixture
def in_memory_db(monkeypatch):
    test_conn = sqlite3.connect(":memory:")
    test_conn.row_factory = sqlite3.Row

    def fake_get_connection():
        return test_conn

    monkeypatch.setattr(database, "get_connection", fake_get_connection)
    database.init_db()
    yield test_conn
    test_conn.close()


def test_log_detection_and_stats(in_memory_db):
    database.log_detection(
        animal_name="tiger",
        confidence=0.92,
        risk_level="HIGH",
        camera_id="camera_1",
        camera_loc="12.9715987, 77.5945660",
        distance_km=3.8,
    )
    database.log_detection(
        animal_name="deer",
        confidence=0.81,
        risk_level="LOW",
        camera_id="camera_1",
        camera_loc="12.9715987, 77.5945660",
        distance_km=2.5,
    )

    stats = database.get_detection_stats()
    assert stats["total_detections"] == 2
    assert stats["high_risk_count"] == 1
    assert stats["low_risk_count"] == 1

    all_detections = database.get_all_detections()
    assert len(all_detections) == 2
    first_row = all_detections.iloc[0]
    assert first_row["animal_name"] in {"tiger", "deer"}
    assert first_row["confidence"] in {0.92, 0.81}


def test_evaluate_risk_domestic_animal_is_low():
    result = evaluate_risk("dog", 0.2)
    assert result["risk_level"] == "LOW"
    assert "Domestic animal" in result["reason"]


def test_evaluate_risk_wild_animal_within_threshold_is_high():
    result = evaluate_risk("tiger", 1.5)
    assert result["risk_level"] == "HIGH"
    assert "Dangerous wildlife" in result["reason"]


def test_evaluate_risk_custom_wild_label_high():
    result = evaluate_risk("tiger_cub", 3.0)
    assert result["risk_level"] == "HIGH"
    assert "Dangerous wildlife" in result["reason"]


def test_evaluate_risk_custom_domestic_label_low():
    result = evaluate_risk("dog_breed", 0.2)
    assert result["risk_level"] == "LOW"
    assert "Domestic animal" in result["reason"]


def test_calculate_distance_haversine_fallback(monkeypatch):
    import src.risk_engine as risk_engine
    monkeypatch.setattr(risk_engine, "geodesic", None)
    dist = risk_engine.calculate_distance((12.9715987, 77.5945660), (12.9900000, 77.5945660))
    assert pytest.approx(dist, rel=0.05, abs=0.05) == 2.03

