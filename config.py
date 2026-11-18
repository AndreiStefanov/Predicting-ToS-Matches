"""Project configuration module for Destiny 2 Trials of Osiris match prediction.

Defines API keys, endpoints, manifest database paths, filtering thresholds,
and feature schema specifications for the data warehousing and modeling pipeline.
"""

from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

# ==============================================================================
# Path Configurations
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Sub-paths for raw data and SQLite manifest
RAW_PGCR_DIR = RAW_DATA_DIR / "pgcr"
MANIFEST_DIR = RAW_DATA_DIR / "manifest"
MANIFEST_DB_PATH = MANIFEST_DIR / "destiny_manifest.sqlite"

# Processed & Raw feature dataset paths
RAW_CSV_PATH = RAW_DATA_DIR / "trials_matches_unfiltered.csv"
RAW_PARQUET_PATH = RAW_DATA_DIR / "trials_matches_unfiltered.parquet"

CLEANED_CSV_PATH = PROCESSED_DATA_DIR / "trials_matches_cleaned.csv"
CLEANED_PARQUET_PATH = PROCESSED_DATA_DIR / "trials_matches_cleaned.parquet"

# Aliases for backward compatibility
PROCESSED_CSV_PATH = CLEANED_CSV_PATH
PROCESSED_PARQUET_PATH = CLEANED_PARQUET_PATH

# Ensure directories exist
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, RAW_PGCR_DIR, MANIFEST_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# Bungie API Configurations
# ==============================================================================
BUNGIE_API_KEY = os.getenv("BUNGIE_API_KEY", "YOUR_BUNGIE_API_KEY_HERE")
BUNGIE_BASE_URL = "https://www.bungie.net/Platform"

API_HEADERS = {
    "X-API-Key": BUNGIE_API_KEY,
    "User-Agent": "TrialsOfOsirisMatchPredictor/1.0"
}

# Endpoints
PGCR_ENDPOINT_URL = f"{BUNGIE_BASE_URL}/Destiny2/Stats/PostGameCarnageReport"
MANIFEST_ENDPOINT_URL = f"{BUNGIE_BASE_URL}/Destiny2/Manifest/"

# Activity Mode 84 = Trials of Osiris in Destiny 2
TRIALS_ACTIVITY_MODE = 84

# Proactive rate-limiting cooldown between API calls (in seconds)
API_COOLDOWN_SECONDS = 1.0

# ==============================================================================
# Data Hygiene & Lobby Filtering Thresholds
# ==============================================================================
# Number of players expected per team in standard Trials of Osiris
REQUIRED_TEAM_SIZE = 3
TOTAL_MATCH_PLAYERS = 6

# Maximum allowable absolute K/D delta between teams. Lobbies exceeding this
# threshold represent extreme blowouts (e.g., top 0.1% stack vs. beginners)
# and are pruned to maintain predictive variance in loadout analysis.
KD_SAFETY_THRESHOLD = 1.0

# Minimum valid match records targeted for the training dataset
MIN_TARGET_MATCHES = 1000

# ==============================================================================
# Bungie Item SubType & Tier Type Definitions
# ==============================================================================
# Bungie DestinyItemSubType enum values:
# 6 = Hand Cannon, 12 = Sniper Rifle, 8 = Shotgun, 9 = Fusion Rifle,
# 7 = Pulse Rifle, 14 = Scout Rifle, 11 = Auto Rifle, 24 = Submachine Gun, 25 = Sidearm
ITEM_SUBTYPE_HAND_CANNON = 6
ITEM_SUBTYPE_PULSE_RIFLE = 7
ITEM_SUBTYPE_SCOUT_RIFLE = 14
ITEM_SUBTYPE_AUTO_RIFLE = 11
ITEM_SUBTYPE_SMG = 24
ITEM_SUBTYPE_SIDEARM = 25
ITEM_SUBTYPE_SNIPER = 12
ITEM_SUBTYPE_SHOTGUN = 8
ITEM_SUBTYPE_FUSION_RIFLE = 9

# TierType enum: 6 = Exotic
TIER_TYPE_EXOTIC = 6

# DestinyClass enum values: 0 = Titan, 1 = Hunter, 2 = Warlock, 3 = Unknown
CLASS_TITAN = 0
CLASS_HUNTER = 1
CLASS_WARLOCK = 2

# ==============================================================================
# Feature Schema Specification
# ==============================================================================
COMPOSITION_FEATURES = [
    "map_hash",                      # Environment
    "delta_warlocks",                 # Class Comp
    "delta_hunters",                  # Class Comp
    "delta_titans",                   # Class Comp
    "delta_class_diversity",          # Class Comp
    "delta_hand_cannons",             # Loadout (Primary)
    "delta_pulse_scouts",             # Loadout (Primary)
    "delta_auto_smg_sidearm",         # Loadout (Primary)
    "delta_snipers",                  # Loadout (Special)
    "delta_shotguns_fusions",         # Loadout (Special)
    "delta_exotic_weapons",           # Loadout (Tier)
    "delta_premade_clan_pairs",       # Team Synergy
    "delta_ability_reliance",         # Playstyle
    "delta_precision_ratio",          # Playstyle
    "delta_recent_fireteam_matches"   # Team Synergy
]

CONTROL_VARIABLE = "delta_team_kd"
TARGET_LABEL = "target_A_wins"

# Model A (Composition & Loadout Only) vs. Model B (Composition + Skill Control)
MODEL_A_FEATURES = COMPOSITION_FEATURES
MODEL_B_FEATURES = COMPOSITION_FEATURES + [CONTROL_VARIABLE]
