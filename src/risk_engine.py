import re

try:
    from geopy.distance import geodesic
except Exception:
    geodesic = None

from config import (
    DANGEROUS_ANIMALS,
    DOMESTIC_ANIMALS,
    RISK_DISTANCE_THRESHOLD_BY_ANIMAL,
    RISK_DISTANCE_THRESHOLD_KM,
)


def _normalize_label(label: str) -> str:
    normalized = re.sub(r"[^a-z0-9_]+", "_", label.lower().strip())
    normalized = re.sub(r"__+", "_", normalized).strip("_")
    return normalized


def _label_tokens(label: str) -> list[str]:
    normalized = _normalize_label(label)
    return [token for token in re.split(r"[\s_-]+", normalized) if token]


def _matches_keyword_tokens(label: str, keywords: list[str]) -> bool:
    tokens = _label_tokens(label)
    return any(token in keywords for token in tokens)


def _get_distance_threshold(label: str) -> float:
    tokens = _label_tokens(label)
    for animal_name, threshold in RISK_DISTANCE_THRESHOLD_BY_ANIMAL.items():
        if animal_name in tokens:
            return threshold
    return RISK_DISTANCE_THRESHOLD_KM


def _haversine_km(a: tuple, b: tuple) -> float:
    """Lightweight fallback using the haversine formula if geopy is not available."""
    import math

    lat1, lon1 = a
    lat2, lon2 = b
    R = 6371.0  # Earth radius in kilometers

    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    hav = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    c = 2 * math.atan2(math.sqrt(hav), math.sqrt(1 - hav))
    return R * c


def calculate_distance(camera_coords: tuple, user_coords: tuple) -> float:
    """Calculate geodesic distance in kilometers between two GPS coordinates.

    Uses `geopy.geodesic` when available; otherwise falls back to a haversine
    implementation so unit tests can run in environments without geopy.
    """
    if not camera_coords or not user_coords:
        raise ValueError("Both camera_coords and user_coords must be provided.")

    try:
        if geodesic is not None:
            return geodesic(camera_coords, user_coords).kilometers
        return _haversine_km(camera_coords, user_coords)
    except Exception as exc:
        raise RuntimeError(f"Failed to calculate distance: {exc}") from exc


def evaluate_risk(animal_name: str, distance_km: float) -> dict:
    """Evaluate intrusion risk based on animal type and distance."""
    if distance_km is None:
        raise ValueError("distance_km must be provided for risk evaluation.")

    normalized_name = animal_name.lower().strip() if animal_name else ""

    if _matches_keyword_tokens(normalized_name, DOMESTIC_ANIMALS):
        return {
            "risk_level": "LOW",
            "reason": f"Domestic animal '{animal_name}' detected; no high-risk alert for this species.",
        }

    if _matches_keyword_tokens(normalized_name, DANGEROUS_ANIMALS) or "wild" in _label_tokens(normalized_name):
        threshold = _get_distance_threshold(normalized_name)
        if distance_km <= threshold:
            return {
                "risk_level": "HIGH",
                "reason": f"Dangerous wildlife '{animal_name}' detected within {distance_km:.2f} km.",
            }
        return {
            "risk_level": "LOW",
            "reason": f"Dangerous wildlife '{animal_name}' detected beyond the high-risk threshold ({distance_km:.2f} km).",
        }

    return {
        "risk_level": "LOW",
        "reason": f"Wildlife or unknown animal '{animal_name}' detected at a safe distance ({distance_km:.2f} km).",
    }
