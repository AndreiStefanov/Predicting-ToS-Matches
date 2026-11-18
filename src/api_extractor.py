"""Module 1: API Extractor & Manifest Handler.

Extracts Post-Game Carnage Reports (PGCRs) from the Bungie.net API and cross-references
entity hashes with the local SQLite Bungie Manifest (DestinyInventoryItemDefinition and
DestinyActivityDefinition).
"""

import json
import logging
import sqlite3
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import requests

# Ensure project root is in python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import (
    API_COOLDOWN_SECONDS,
    API_HEADERS,
    BUNGIE_BASE_URL,
    MANIFEST_DB_PATH,
    MANIFEST_DIR,
    MANIFEST_ENDPOINT_URL,
    PGCR_ENDPOINT_URL,
    RAW_PGCR_DIR,
    TRIALS_ACTIVITY_MODE,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class BungieAPIExtractor:
    """Interacts with the Bungie.net Platform API and local SQLite Manifest."""

    def __init__(
        self,
        api_headers: Optional[Dict[str, str]] = None,
        cooldown_seconds: float = API_COOLDOWN_SECONDS,
    ):
        self.headers = api_headers or API_HEADERS
        self.manifest_db_path = MANIFEST_DB_PATH
        self.cooldown_seconds = cooldown_seconds
        self.session = requests.Session()
        self.session.headers.update(self.headers)
        adapter = requests.adapters.HTTPAdapter(pool_connections=25, pool_maxsize=25, max_retries=2)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

    def download_and_extract_manifest(self, language: str = "en") -> Path:
        """Downloads the mobile World Content SQLite database from Bungie manifest.

        Args:
            language: Manifest locale code (default: 'en').

        Returns:
            Path to extracted SQLite database file.
        """
        logger.info("Checking Bungie Manifest metadata...")
        if self.cooldown_seconds > 0:
            time.sleep(self.cooldown_seconds)
        response = requests.get(MANIFEST_ENDPOINT_URL, headers=self.headers, timeout=30)
        response.raise_for_status()
        manifest_data = response.json()

        db_path_relative = manifest_data["Response"]["mobileWorldContentPaths"][language]
        download_url = f"https://www.bungie.net{db_path_relative}"
        zip_target_path = MANIFEST_DIR / "manifest.zip"

        logger.info("Downloading manifest archive from %s...", download_url)
        with requests.get(download_url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(zip_target_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)

        logger.info("Extracting SQLite manifest database...")
        with zipfile.ZipFile(zip_target_path, "r") as zip_ref:
            extracted_filename = zip_ref.namelist()[0]
            zip_ref.extract(extracted_filename, MANIFEST_DIR)

            extracted_file = MANIFEST_DIR / extracted_filename
            if self.manifest_db_path.exists():
                self.manifest_db_path.unlink()
            extracted_file.rename(self.manifest_db_path)

        zip_target_path.unlink(missing_ok=True)
        logger.info("Bungie SQLite manifest ready at %s", self.manifest_db_path)
        return self.manifest_db_path

    def get_manifest_entity(self, table_name: str, entity_id: int) -> Optional[Dict[str, Any]]:
        """Queries an entity JSON record by hash from the SQLite manifest database.

        In SQLite, unsigned 32-bit Bungie hashes may be stored as signed 32-bit integers.
        """
        if not self.manifest_db_path.exists():
            logger.warning("Manifest database not found. Call download_and_extract_manifest() first.")
            return None

        # Handle 32-bit signed integer conversion if necessary
        try:
            converted_id = int(entity_id)
            if converted_id > 2147483647:
                converted_id -= 4294967296
        except (ValueError, TypeError):
            return None

        conn = sqlite3.connect(self.manifest_db_path)
        cursor = conn.cursor()
        try:
            cursor.execute(f"SELECT json FROM {table_name} WHERE id = ?", (converted_id,))
            row = cursor.fetchone()
            if row:
                return json.loads(row[0])
            return None
        except sqlite3.Error as e:
            logger.error("SQLite query error on table %s: %s", table_name, e)
            return None
        finally:
            conn.close()

    def get_manifest_item(self, item_hash: int) -> Optional[Dict[str, Any]]:
        """Queries DestinyInventoryItemDefinition from the SQLite manifest database."""
        return self.get_manifest_entity("DestinyInventoryItemDefinition", item_hash)

    def fetch_pgcr(self, activity_id: int, save_raw: bool = True) -> Optional[Dict[str, Any]]:
        """Fetches the Post-Game Carnage Report (PGCR) for a specified match ID.

        Enforces proactive cooldown between API calls. Checks local cache first.

        Args:
            activity_id: The unique Destiny 2 match activity ID.
            save_raw: If True, writes raw JSON to data/raw/pgcr/{activity_id}.json.

        Returns:
            Dictionary containing the parsed Bungie API response.
        """
        output_file = RAW_PGCR_DIR / f"{activity_id}.json"
        if output_file.exists():
            try:
                with open(output_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass

        url = f"{PGCR_ENDPOINT_URL}/{activity_id}/"
        for attempt in range(3):
            try:
                # Proactive cooldown delay to prevent throttling
                if self.cooldown_seconds > 0:
                    time.sleep(self.cooldown_seconds)

                response = self.session.get(url, timeout=20)
                if response.status_code == 429:
                    logger.warning("Throttled (429) by Bungie API. Backing off for 5 seconds...")
                    time.sleep(5)
                    continue

                if response.status_code >= 500:
                    time.sleep(2)
                    continue

                response.raise_for_status()
                data = response.json()

                if data.get("ErrorCode") != 1:
                    logger.warning("Bungie API returned ErrorCode %s: %s", data.get("ErrorCode"), data.get("Message"))
                    return None

                pgcr_payload = data.get("Response", {})

                if save_raw and pgcr_payload:
                    output_file = RAW_PGCR_DIR / f"{activity_id}.json"
                    with open(output_file, "w", encoding="utf-8") as f:
                        json.dump(pgcr_payload, f, indent=2)

                return pgcr_payload
            except requests.RequestException as e:
                if attempt == 2:
                    logger.error("Failed to fetch PGCR for activity %s: %s", activity_id, e)
                    return None
                time.sleep(1)

        return None

    def batch_fetch_pgcrs(self, activity_ids: List[int], save_raw: bool = True) -> List[Dict[str, Any]]:
        """Sequentially fetches multiple PGCRs with rate-limit cooldowns.

        Args:
            activity_ids: List of match activity IDs.
            save_raw: Whether to save raw JSON to disk.

        Returns:
            List of parsed raw match schemas.
        """
        matches = []
        total = len(activity_ids)
        logger.info(
            "Starting batch extraction for %d matches (cooldown: %.1fs per call)...",
            total,
            self.cooldown_seconds,
        )

        for idx, act_id in enumerate(activity_ids, start=1):
            logger.info("[%d/%d] Fetching PGCR for activity %s...", idx, total, act_id)
            pgcr = self.fetch_pgcr(act_id, save_raw=save_raw)
            if pgcr:
                raw_schema = self.extract_raw_match_schema(pgcr)
                if raw_schema:
                    matches.append(raw_schema)
                else:
                    logger.debug("Skipped non-Trials activity %s", act_id)

        logger.info("Batch extraction complete: %d valid matches parsed.", len(matches))
        return matches

    def search_player_membership(self, display_name: str, display_name_code: Optional[int] = None) -> Optional[Tuple[int, str]]:
        """Searches for a player's membershipType and membershipId by Bungie Global Name.

        Supports both exact match (Name#Code) and prefix search (Name only).
        """
        try:
            if self.cooldown_seconds > 0:
                time.sleep(self.cooldown_seconds)

            # If 4-digit code is provided, use exact search
            if display_name_code is not None:
                url = f"{BUNGIE_BASE_URL}/Destiny2/SearchDestinyPlayerByBungieName/-1/"
                payload = {"displayName": display_name, "displayNameCode": display_name_code}
                resp = self.session.post(url, json=payload, timeout=20)
                resp.raise_for_status()
                results = resp.json().get("Response", [])
                if results:
                    return results[0].get("membershipType"), str(results[0].get("membershipId"))

            # Fallback to Global Name Prefix search
            prefix_url = f"{BUNGIE_BASE_URL}/User/Search/GlobalName/0/"
            resp = self.session.post(prefix_url, json={"displayNamePrefix": display_name}, timeout=20)
            resp.raise_for_status()
            search_results = resp.json().get("Response", {}).get("searchResults", [])
            for res in search_results:
                destiny_memberships = res.get("destinyMemberships", [])
                if destiny_memberships:
                    chosen = destiny_memberships[0]
                    found_tag = f"{res.get('bungieGlobalDisplayName')}#{res.get('bungieGlobalDisplayNameCode')}"
                    logger.info("Found player matching prefix: %s (MembershipId: %s)", found_tag, chosen.get("membershipId"))
                    return chosen.get("membershipType"), str(chosen.get("membershipId"))

            return None
        except requests.RequestException as e:
            logger.error("Player search failed for %s: %s", display_name, e)
            return None

    def get_recent_trials_activity_ids(
        self, membership_type: int, membership_id: str, count: int = 50, max_pages: int = 10
    ) -> List[int]:
        """Queries recent Trials of Osiris activity IDs for a player's characters across pages."""
        profile_url = f"{BUNGIE_BASE_URL}/Destiny2/{membership_type}/Profile/{membership_id}/?components=200"
        activity_ids = []
        try:
            if self.cooldown_seconds > 0:
                time.sleep(self.cooldown_seconds)
            resp = self.session.get(profile_url, timeout=20)
            if resp.status_code != 200:
                return []
            chars = resp.json().get("Response", {}).get("characters", {}).get("data", {})

            for char_id in chars.keys():
                if len(activity_ids) >= count:
                    break
                page = 0
                while page < max_pages and len(activity_ids) < count:
                    page_size = min(250, count - len(activity_ids))
                    hist_url = (
                        f"{BUNGIE_BASE_URL}/Destiny2/{membership_type}/Account/{membership_id}"
                        f"/Character/{char_id}/Stats/Activities/?mode={TRIALS_ACTIVITY_MODE}&count={page_size}&page={page}"
                    )
                    if self.cooldown_seconds > 0:
                        time.sleep(self.cooldown_seconds)
                    hist_resp = self.session.get(hist_url, timeout=20)
                    if hist_resp.status_code == 429:
                        time.sleep(5)
                        hist_resp = self.session.get(hist_url, timeout=20)
                    if hist_resp.status_code != 200:
                        break
                    acts = hist_resp.json().get("Response", {}).get("activities") or []
                    if not acts:
                        break
                    for act in acts:
                        inst_id = int(act.get("activityDetails", {}).get("instanceId"))
                        if inst_id not in activity_ids:
                            activity_ids.append(inst_id)
                        if len(activity_ids) >= count:
                            break
                    if len(acts) < page_size:
                        break
                    page += 1

            return activity_ids[:count]
        except requests.RequestException as e:
            logger.error("Failed to query activity history for member %s: %s", membership_id, e)
            return []

    def extract_raw_match_schema(self, pgcr: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Parses a raw PGCR into the intermediate match schema before delta calculation.

        Verifies 3v3 Trials structure and extracts team entries, weapons, and stats.
        """
        activity_details = pgcr.get("activityDetails", {})
        mode = activity_details.get("mode")

        if mode != TRIALS_ACTIVITY_MODE:
            logger.debug("Skipping non-Trials activity (mode: %s)", mode)
            return None

        map_hash = activity_details.get("referenceId")
        teams = pgcr.get("teams", [])
        entries = pgcr.get("entries", [])

        if len(teams) < 2 or not entries:
            return None

        # Build raw match structure
        raw_match = {
            "activity_id": activity_details.get("instanceId"),
            "period": pgcr.get("period"),
            "map_hash": map_hash,
            "teams": {},
            "players": []
        }

        # Identify winning team: standing 0 = Victory, 1 = Defeat
        for team in teams:
            team_id = team.get("teamId")
            standing = team.get("standing", {}).get("basic", {}).get("value")
            score = team.get("score", {}).get("basic", {}).get("value", 0)
            raw_match["teams"][team_id] = {
                "standing": standing,
                "won": (standing == 0),
                "score": score
            }

        for entry in entries:
            values = entry.get("values", {})
            extended = entry.get("extended", {})
            extended_values = extended.get("values", {})
            player_info = entry.get("player", {})

            # Calculate ability kills (super + melee + grenade)
            super_kills = extended_values.get("weaponKillsSuper", {}).get("basic", {}).get("value", 0)
            melee_kills = extended_values.get("weaponKillsMelee", {}).get("basic", {}).get("value", 0)
            grenade_kills = extended_values.get("weaponKillsGrenade", {}).get("basic", {}).get("value", 0)
            ability_kills = super_kills + melee_kills + grenade_kills

            # Map character class to integer (0=Titan, 1=Hunter, 2=Warlock)
            char_class_str = str(player_info.get("characterClass", "")).strip().lower()
            class_hash = player_info.get("classHash")
            if char_class_str == "titan" or class_hash == 3655393761:
                class_type = 0
            elif char_class_str == "hunter" or class_hash == 671679327:
                class_type = 1
            elif char_class_str == "warlock" or class_hash == 2271682572:
                class_type = 2
            else:
                class_type = player_info.get("classType")

            # Precision kills reside in extended.values
            precision_kills = extended_values.get("precisionKills", {}).get("basic", {}).get("value")
            if precision_kills is None:
                precision_kills = values.get("precisionKills", {}).get("basic", {}).get("value", 0)

            destiny_user = player_info.get("destinyUserInfo", {})

            player_data = {
                "character_id": entry.get("characterId"),
                "destiny_membership_id": destiny_user.get("membershipId"),
                "membership_type": destiny_user.get("membershipType"),
                "class_type": class_type,
                "team_id": values.get("team", {}).get("basic", {}).get("value"),
                "clan_tag": player_info.get("clanTag", ""),
                "kills": values.get("kills", {}).get("basic", {}).get("value", 0),
                "deaths": values.get("deaths", {}).get("basic", {}).get("value", 0),
                "kd": values.get("killsDeathsRatio", {}).get("basic", {}).get("value", 0.0),
                "weapons": [],
                "ability_kills": ability_kills,
                "precision_kills": precision_kills,
                "fireteam_id": entry.get("values", {}).get("fireteamId", {}).get("basic", {}).get("value")
            }

            # Extract weapon hashes from extended stats
            for weapon in extended.get("weapons", []):
                weapon_hash = weapon.get("referenceId")
                weapon_kills = weapon.get("values", {}).get("uniqueWeaponKills", {}).get("basic", {}).get("value", 0)
                player_data["weapons"].append({
                    "reference_id": weapon_hash,
                    "kills": weapon_kills
                })

            raw_match["players"].append(player_data)

        return raw_match

    def crawl_network_from_seed(
        self,
        seed_membership_type: int,
        seed_membership_id: str,
        target_matches: int = 100,
        matches_per_player: int = 15,
        save_raw: bool = True,
    ) -> List[Dict[str, Any]]:
        """Snowball / Spider graph crawler for data mining.

        Discovers matches across the Destiny 2 Trials player graph:
        1. Starts with a seed player (your gamer tag).
        2. Retrieves that player's recent Trials matches.
        3. Parses each match PGCR and identifies the 5 other participating players.
        4. Enqueues new players to fetch their past Trials matches against thousands of other players.
        5. Recursively expands the network until target_matches is reached.
        """
        from collections import deque

        visited_matches = set()
        visited_players = {seed_membership_id}
        player_queue = deque([(seed_membership_type, seed_membership_id)])
        extracted_matches = []

        logger.info(
            "Starting Snowball Graph Crawler from seed (%s). Target: %d matches...",
            seed_membership_id,
            target_matches,
        )

        while player_queue and len(extracted_matches) < target_matches:
            mem_type, mem_id = player_queue.popleft()
            activity_ids = self.get_recent_trials_activity_ids(mem_type, mem_id, count=matches_per_player)

            for act_id in activity_ids:
                if len(extracted_matches) >= target_matches:
                    break
                if act_id in visited_matches:
                    continue

                visited_matches.add(act_id)
                pgcr = self.fetch_pgcr(act_id, save_raw=save_raw)
                if not pgcr:
                    continue

                match_schema = self.extract_raw_match_schema(pgcr)
                if not match_schema:
                    continue

                extracted_matches.append(match_schema)
                logger.info(
                    "[%d/%d] Ingested Match %s (Network size: %d discovered players)",
                    len(extracted_matches),
                    target_matches,
                    act_id,
                    len(visited_players),
                )

                # Snowball expansion: Add newly discovered players to the crawl queue
                for p in match_schema.get("players", []):
                    p_mid = str(p.get("destiny_membership_id", ""))
                    p_mtype = p.get("membership_type")
                    if p_mid and p_mtype and p_mid not in visited_players:
                        visited_players.add(p_mid)
                        player_queue.append((int(p_mtype), p_mid))

        logger.info(
            "Crawling complete! Successfully harvested %d unique Trials matches across %d players.",
            len(extracted_matches),
            len(visited_players),
        )
        return extracted_matches
