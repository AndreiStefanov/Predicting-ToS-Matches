"""Large-Scale Multi-Seed Dataset Harvester for Destiny 2 Trials of Osiris Match Prediction.

Uses a Snowball / Spider Graph Crawler to discover and harvest matches across multiple seed players
and their extended player networks until the target number of matches and minimum clean entries
are achieved.

Guarantees:
1. Resumes cleanly without deleting or overwriting prior CSV data.
2. Supports multi-seed crawling (e.g. erfeko#4288 and xd ArcticPanda#7628).
3. Automatically retries on any transient API or network failure without stopping.
4. Continues harvesting until the cleaned dataset contains more than the required clean entries.
5. Saves both unfiltered baseline and hygiene-filtered datasets with periodic checkpointing.

Outputs:
- RAW UNFILTERED DATASET : data/raw/trials_matches_unfiltered.csv
- CLEANED DATASET        : data/processed/trials_matches_cleaned.csv
"""

import argparse
from collections import deque
from datetime import datetime
import logging
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Optional, Set, Tuple
import pandas as pd

from config import (
    API_COOLDOWN_SECONDS,
    BUNGIE_API_KEY,
    CLEANED_CSV_PATH,
    KD_SAFETY_THRESHOLD,
    RAW_CSV_PATH,
)
from src.api_extractor import BungieAPIExtractor
from src.dataset_cleaner import DatasetCleaner
from src.transformers import MatchFeatureTransformer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Harvester")


def parse_seed_spec(seed_spec: str) -> List[Tuple[str, int]]:
    """Parses seed specifications like 'erfeko#4288:3000,xd ArcticPanda#7628:2000'."""
    seeds = []
    for item in seed_spec.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            tag, count_str = item.split(":", 1)
            seeds.append((tag.strip(), int(count_str.strip())))
        else:
            seeds.append((item.strip(), 2000))
    return seeds


def run_harvest(
    seeds: List[Tuple[str, int]],
    min_clean_target: int = 2000,
    cooldown: float = 0.15,
    threshold: float = KD_SAFETY_THRESHOLD,
    save_interval: int = 25,
):
    start_time = time.time()
    total_raw_target = sum(target for _, target in seeds)

    logger.info("=" * 85)
    logger.info("STARTING TRIALS MULTI-SEED DATASET HARVEST")
    logger.info("Seed Plan            : %s", ", ".join(f"{tag} ({count})" for tag, count in seeds))
    logger.info("Target Raw Matches   : >= %d", total_raw_target)
    logger.info("Target Clean Matches : >= %d", min_clean_target)
    logger.info("API Request Cooldown : %.2fs", cooldown)
    logger.info("K/D Safety Threshold : <= %.2f", threshold)
    logger.info("Save Interval        : Every %d matches", save_interval)
    logger.info("=" * 85)

    if not BUNGIE_API_KEY or BUNGIE_API_KEY == "YOUR_BUNGIE_API_KEY_HERE":
        logger.error("Missing Bungie API key! Please verify BUNGIE_API_KEY in .env")
        sys.exit(1)

    extractor = BungieAPIExtractor(cooldown_seconds=cooldown)

    # 1. Ensure SQLite Manifest is downloaded and accessible
    if not extractor.manifest_db_path.exists():
        logger.info("Manifest database not found. Downloading Bungie SQLite Manifest...")
        extractor.download_and_extract_manifest()

    transformer = MatchFeatureTransformer(item_lookup_fn=extractor.get_manifest_item)
    cleaner = DatasetCleaner(kd_safety_threshold=threshold)

    # 2. Resumption & Preloading Existing Records
    visited_matches: Set[int] = set()
    visited_players: Set[str] = set()
    transformed_records: List[Dict] = []
    all_known_players: List[Tuple[int, str]] = []

    if RAW_CSV_PATH.exists():
        try:
            existing_df = pd.read_csv(RAW_CSV_PATH)
            if not existing_df.empty:
                transformed_records = existing_df.to_dict("records")
                for row in transformed_records:
                    if "activity_id" in row and pd.notna(row["activity_id"]):
                        visited_matches.add(int(row["activity_id"]))
                logger.info(
                    "Resumed from disk: Loaded %d existing matches from %s",
                    len(transformed_records),
                    RAW_CSV_PATH,
                )
        except Exception as e:
            logger.warning("Could not read existing raw CSV for resumption: %s", e)

    # Compute current clean count
    current_clean = sum(
        1 for r in transformed_records if abs(float(r.get("delta_team_kd", 999))) <= threshold
    )
    logger.info(
        "Current Status: %d Raw Matches | %d Clean Matches (Goal: %d)",
        len(transformed_records),
        current_clean,
        min_clean_target,
    )

    player_queue: deque = deque()
    last_checkpoint_count = len(transformed_records)

    # Helper function to save checkpoints safely
    def save_checkpoint(records: List[Dict]):
        if not records:
            return
        df_all = pd.DataFrame(records).drop_duplicates(subset=["activity_id"])
        # 1. Save Unfiltered Raw
        cleaner.save_unfiltered_dataset(df_all, csv_path=str(RAW_CSV_PATH))
        # 2. Save Cleaned (filtered)
        df_clean, stats = cleaner.clean_and_export(df_all, csv_path=str(CLEANED_CSV_PATH))
        c_clean = len(df_clean)
        logger.info(
            "💾 Checkpoint Saved: %d Total Raw Matches | %d Clean Matches (Goal: %d)",
            len(df_all),
            c_clean,
            min_clean_target,
        )
        return c_clean

    # 3. Process Seeds Sequentially
    cumulative_raw_target = 0
    for seed_tag, seed_target in seeds:
        cumulative_raw_target += seed_target
        logger.info("-" * 80)
        logger.info("Processing Seed: %s (Targeting raw pool: %d)", seed_tag, cumulative_raw_target)

        # Locate seed account on Bungie
        if "#" in seed_tag:
            name, code = seed_tag.split("#", 1)
            code_int = int(code)
        else:
            name, code_int = seed_tag, None

        membership = None
        for attempt in range(5):
            try:
                membership = extractor.search_player_membership(name, code_int)
                if membership:
                    break
            except Exception as e:
                logger.warning("Error looking up player %s: %s (attempt %d/5)", seed_tag, e, attempt + 1)
                time.sleep(3)

        if not membership:
            logger.error("Could not find Bungie account for seed '%s'! Skipping...", seed_tag)
            continue

        seed_type, seed_id = membership
        logger.info("Found seed player %s: Type=%s, ID=%s", seed_tag, seed_type, seed_id)
        if seed_id not in visited_players:
            visited_players.add(seed_id)
            player_queue.appendleft((seed_type, seed_id))
            all_known_players.append((seed_type, seed_id))

        # Crawl until this seed's cumulative raw target is reached
        while player_queue and len(transformed_records) < cumulative_raw_target:
            try:
                curr_mtype, curr_mid = player_queue.popleft()
                # Fetch recent trials activities for player across characters and pages
                activity_ids = extractor.get_recent_trials_activity_ids(curr_mtype, curr_mid, count=50)

                for act_id in activity_ids:
                    if len(transformed_records) >= cumulative_raw_target:
                        break
                    if act_id in visited_matches:
                        continue

                    visited_matches.add(act_id)
                    pgcr = extractor.fetch_pgcr(act_id, save_raw=True)
                    if not pgcr:
                        continue

                    match_schema = extractor.extract_raw_match_schema(pgcr)
                    if not match_schema:
                        continue

                    # Transform match into 15 differential features + delta_team_kd + target_A_wins
                    feat_row = transformer.transform_match(match_schema)
                    if feat_row:
                        transformed_records.append(feat_row)

                    # Snowball player discovery
                    for p in match_schema.get("players", []):
                        p_mid = str(p.get("destiny_membership_id", ""))
                        p_mtype = p.get("membership_type")
                        if p_mid and p_mtype and p_mid not in visited_players:
                            visited_players.add(p_mid)
                            tup = (int(p_mtype), p_mid)
                            player_queue.append(tup)
                            all_known_players.append(tup)

                    # Periodic Progress Logging
                    tot = len(transformed_records)
                    if tot % 10 == 0:
                        elapsed = time.time() - start_time
                        rate = tot / max(1, elapsed)
                        cur_clean = sum(
                            1 for r in transformed_records if abs(float(r.get("delta_team_kd", 999))) <= threshold
                        )
                        logger.info(
                            "Progress: [%d / %d Raw] | Clean: %d / %d | Queue: %d | Rate: %.2f matches/s",
                            tot,
                            cumulative_raw_target,
                            cur_clean,
                            min_clean_target,
                            len(player_queue),
                            rate,
                        )

                    # Periodic Checkpoint Saving
                    if tot - last_checkpoint_count >= save_interval:
                        last_checkpoint_count = tot
                        save_checkpoint(transformed_records)

            except Exception as exc:
                logger.warning("Crawler exception during seed %s: %s. Retrying in 5 seconds...", seed_tag, exc)
                time.sleep(5)
                # Ensure queue has players
                if not player_queue and all_known_players:
                    sampled = random.sample(all_known_players, min(20, len(all_known_players)))
                    for s in sampled:
                        player_queue.append(s)

        # Save checkpoint after each seed
        save_checkpoint(transformed_records)

    # 4. Continuation Phase: Guarantee Clean Matches >= min_clean_target
    current_clean = sum(
        1 for r in transformed_records if abs(float(r.get("delta_team_kd", 999))) <= threshold
    )
    logger.info("=" * 80)
    logger.info(
        "Seeds finished. Current clean count: %d (Minimum required: %d). Total raw: %d",
        current_clean,
        min_clean_target,
        len(transformed_records),
    )

    if current_clean < min_clean_target:
        logger.info(
            "Clean target of %d not yet met. Continuing snowball crawl until >= %d clean matches...",
            min_clean_target,
            min_clean_target,
        )

    while current_clean < min_clean_target:
        try:
            if not player_queue and all_known_players:
                logger.info("Queue exhausted, sampling 50 known players to continue crawl...")
                sampled = random.sample(all_known_players, min(50, len(all_known_players)))
                for s in sampled:
                    player_queue.append(s)

            if not player_queue:
                logger.warning("No players left in queue or pool to continue! Stopping.")
                break

            curr_mtype, curr_mid = player_queue.popleft()
            activity_ids = extractor.get_recent_trials_activity_ids(curr_mtype, curr_mid, count=50)

            for act_id in activity_ids:
                if act_id in visited_matches:
                    continue

                visited_matches.add(act_id)
                pgcr = extractor.fetch_pgcr(act_id, save_raw=True)
                if not pgcr:
                    continue

                match_schema = extractor.extract_raw_match_schema(pgcr)
                if not match_schema:
                    continue

                feat_row = transformer.transform_match(match_schema)
                if feat_row:
                    transformed_records.append(feat_row)
                    if abs(float(feat_row.get("delta_team_kd", 999))) <= threshold:
                        current_clean += 1

                # Snowball player discovery
                for p in match_schema.get("players", []):
                    p_mid = str(p.get("destiny_membership_id", ""))
                    p_mtype = p.get("membership_type")
                    if p_mid and p_mtype and p_mid not in visited_players:
                        visited_players.add(p_mid)
                        tup = (int(p_mtype), p_mid)
                        player_queue.append(tup)
                        all_known_players.append(tup)

                tot = len(transformed_records)
                if tot % 10 == 0:
                    elapsed = time.time() - start_time
                    rate = tot / max(1, elapsed)
                    logger.info(
                        "Continuation: Raw: %d | Clean: %d / %d (%.1f%%) | Queue: %d | Rate: %.2f matches/s",
                        tot,
                        current_clean,
                        min_clean_target,
                        (current_clean / min_clean_target) * 100,
                        len(player_queue),
                        rate,
                    )

                if tot - last_checkpoint_count >= save_interval:
                    last_checkpoint_count = tot
                    save_checkpoint(transformed_records)

                if current_clean >= min_clean_target:
                    logger.info("🎉 SUCCESS! Clean target reached: %d clean matches!", current_clean)
                    break

        except Exception as exc:
            logger.warning("Crawler exception during continuation: %s. Retrying in 5 seconds...", exc)
            time.sleep(5)
            if not player_queue and all_known_players:
                sampled = random.sample(all_known_players, min(25, len(all_known_players)))
                for s in sampled:
                    player_queue.append(s)

    # 5. Final Export
    logger.info("Harvest complete! Finalizing datasets...")
    df_final = pd.DataFrame(transformed_records).drop_duplicates(subset=["activity_id"])

    df_raw = cleaner.save_unfiltered_dataset(df_final, csv_path=str(RAW_CSV_PATH))
    df_clean, filter_stats = cleaner.clean_and_export(df_final, csv_path=str(CLEANED_CSV_PATH))

    total_time = time.time() - start_time
    print("\n" + "=" * 90)
    print("DESTINY 2 TRIALS OF OSIRIS - FINAL HARVESTING REPORT")
    print("=" * 90)
    print(f"Total Matches Ingested (RAW UNFILTERED) : {len(df_raw)}")
    print(f"Raw Output Location                     : {RAW_CSV_PATH}")
    print("-" * 90)
    print(f"Lobby Blowouts Filtered (|Δ K/D| > {threshold})  : {filter_stats['dropped_blowout_lobbies']}")
    print(f"Final Competitive Matches (CLEANED)     : {len(df_clean)}")
    print(f"Cleaned Output Location                 : {CLEANED_CSV_PATH}")
    print(f"Total Execution Time                    : {total_time / 60:.2f} minutes")
    print("=" * 90 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Harvest large-scale Destiny 2 Trials dataset.")
    parser.add_argument(
        "--seeds",
        type=str,
        default="erfeko#4288:3000,xd ArcticPanda#7628:2000",
        help="Comma-separated seeds with targets, e.g. 'erfeko#4288:3000,xd ArcticPanda#7628:2000'",
    )
    parser.add_argument(
        "--min-clean",
        type=int,
        default=2000,
        help="Minimum number of clean entries required before stopping (default: 2000)",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=0.15,
        help="Rate-limiting delay between API calls in seconds (default: 0.15)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=KD_SAFETY_THRESHOLD,
        help=f"K/D safety filter threshold (default: {KD_SAFETY_THRESHOLD})",
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=25,
        help="Checkpoint save interval (default: 25 matches)",
    )

    args = parser.parse_args()
    seed_list = parse_seed_spec(args.seeds)
    run_harvest(
        seeds=seed_list,
        min_clean_target=args.min_clean,
        cooldown=args.cooldown,
        threshold=args.threshold,
        save_interval=args.save_interval,
    )


if __name__ == "__main__":
    main()
