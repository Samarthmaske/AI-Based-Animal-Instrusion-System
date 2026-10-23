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
    "cheetah": 5.0,
    "leopard": 5.0,
    "jaguar": 5.0,
    "panther": 5.0,
    "rhino": 5.0,
    "rhinoceros": 5.0,
    "hippopotamus": 4.0,
    "crocodile": 4.0,
    "alligator": 4.0,
    "wolf": 3.0,
    "fox": 2.0,
    "lynx": 3.0,
    "snake": 2.0,
    "scorpion": 1.0,
    "shark": 5.0,
    "bull": 2.0,
    "deer": 1.0,
}

WILD_ANIMALS = [
    # Apex predators and dangerous big cats / carnivores
    "tiger",
    "lion",
    "leopard",
    "cheetah",
    "jaguar",
    "panther",
    "lynx",
    "bear",
    "brown_bear",
    "polar_bear",
    "wolf",
    "fox",
    "hyena",
    # Large dangerous mammals / pachyderms
    "elephant",
    "rhino",
    "rhinoceros",
    "hippopotamus",
    "buffalo",
    "bison",
    "wild_boar",
    # Dangerous reptiles and aquatic predators
    "crocodile",
    "alligator",
    "snake",
    "shark",
    # Venomous critters
    "scorpion",
    "spider",
    "centipede",
    # Wild herbivores and general wildlife
    "zebra",
    "giraffe",
    "deer",
    "monkey",
    "kangaroo",
    "koala",
    "antelope",
    "moose",
    "elk",
    "otter",
    "panda",
    "red_panda",
    "raccoon",
    "hedgehog",
    "squirrel",
    "harbor_seal",
    "sea_lion",
    "whale",
    "lizard",
    "frog",
    "tortoise",
    "turtle",
    "sea_turtle",
    "ostrich",
]
DOMESTIC_ANIMALS = [
    # Livestock & Farm animals
    "cow",
    "cattle",
    "bull",
    "horse",
    "mule",
    "camel",
    "donkey",
    "sheep",
    "goat",
    "pig",
    # Poultry & Birds
    "chicken",
    "duck",
    "turkey",
    "goose",
    "canary",
    "parrot",
    "sparrow",
    "eagle",
    "owl",
    "penguin",
    "raven",
    "magpie",
    "swan",
    "woodpecker",
    # Pets & Small Animals
    "cat",
    "dog",
    "rabbit",
    "hamster",
    "mouse",
    "rat",
    # Marine & Invertebrates
    "fish",
    "goldfish",
    "seahorse",
    "starfish",
    "crab",
    "shrimp",
    "squid",
    "jellyfish",
    "snail",
    "worm",
    "tick",
    "butterfly",
    "caterpillar",
    "ladybug",
    "moths_and_butterflies",
]
ANIMAL_KEYWORDS = sorted(set(WILD_ANIMALS + DOMESTIC_ANIMALS + ["bird"]))
DANGEROUS_ANIMALS = WILD_ANIMALS

# Marine and aquatic creatures that can be filtered out for terrestrial / farm surveillance
AQUATIC_MARINE_ANIMALS = [
    "whale",
    "shark",
    "jellyfish",
    "squid",
    "shrimp",
    "starfish",
    "seahorse",
    "fish",
    "goldfish",
    "sea_turtle",
    "sea_lion",
    "harbor_seal",
]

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
