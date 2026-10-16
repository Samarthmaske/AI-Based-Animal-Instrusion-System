# Global configuration for the AI-Based Animal Intrusion Detection and Alert System

CAMERA_LOCATIONS = [
    {
        "id": "camera_1",
        "name": "Camera 1",
        "latitude": 12.9715987,
        "longitude": 77.594566,
    },
    {
        "id": "camera_2",
        "name": "Camera 2",
        "latitude": 12.2958104,
        "longitude": 76.6393805,
    },
]

# Distance threshold in kilometers for high vs low risk classification
RISK_DISTANCE_THRESHOLD_KM = 5.0
RISK_DISTANCE_THRESHOLD_BY_ANIMAL = {
    "tiger": 5.0,
    "lion": 5.0,
    "elephant": 5.0,
    "bear": 4.0,
    "deer": 1.0,
    "wolf": 3.0,
    "rhino": 5.0,
    "crocodile": 4.0,
    "alligator": 4.0,
}

WILD_ANIMALS = [
    "tiger",
    "lion",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "fox",
    "wolf",
    "deer",
    "monkey",
    "wild_boar",
    "rhino",
    "hippopotamus",
    "crocodile",
    "alligator",
    "kangaroo",
    "buffalo",
    "bison",
    "antelope",
    "leopard",
    "panther",
    "jaguar",
    "hyena",
    "otter",
    "panda",
    "moose",
    "raccoon",
    "elk",
]
DOMESTIC_ANIMALS = [
    "cat",
    "dog",
    "cow",
    "sheep",
    "horse",
    "goat",
    "rabbit",
    "pig",
    "chicken",
    "duck",
    "turkey",
    "mouse",
    "rat",
    "parrot",
    "sparrow",
]
ANIMAL_KEYWORDS = sorted(set(WILD_ANIMALS + DOMESTIC_ANIMALS + ["bird"]))
DANGEROUS_ANIMALS = WILD_ANIMALS

import os

def _get_setting(key: str, default: str) -> str:
    """Read configuration from environment variable, Streamlit secrets, or fallback default."""
    val = os.getenv(key)
    if val:
        return val
    try:
        import streamlit as st
        if hasattr(st, "secrets") and key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return default

# Twilio credentials
TWILIO_ACCOUNT_SID = _get_setting("TWILIO_ACCOUNT_SID", "AC67a24562d4b26956c0ff9d975260fe67")
TWILIO_AUTH_TOKEN = _get_setting("TWILIO_AUTH_TOKEN", "ab4d8f92918526594519bf57267e3d66")
TWILIO_FROM_NUMBER = _get_setting("TWILIO_FROM_NUMBER", "+17372583742")
TWILIO_TO_NUMBER = _get_setting("TWILIO_TO_NUMBER", "+917276123098")

# Fast2SMS Credentials
FAST2SMS_API_KEY = _get_setting("FAST2SMS_API_KEY", "fBidXFeE2DrZdHO8LDMK40r2asm7aQAYShXKa9EC4PnE2Bdjm4jz1Cfsk4Jj")

# Email credentials
SMTP_SERVER = _get_setting("SMTP_SERVER", "smtp.gmail.com")
SMTP_PORT = int(_get_setting("SMTP_PORT", "587"))
SENDER_EMAIL = _get_setting("SENDER_EMAIL", "samarthmaske1234@gmail.com")
SENDER_PASSWORD = _get_setting("SENDER_PASSWORD", "xxec drkt ptbw hsgq")
RECEIVER_EMAIL = _get_setting("RECEIVER_EMAIL", "receiver_email@example.com")

# Firebase Credentials
FIREBASE_CRED_PATH = _get_setting("FIREBASE_CRED_PATH", "animal-alerts-653be-firebase-adminsdk-fbsvc-375bab2c5e.json")
