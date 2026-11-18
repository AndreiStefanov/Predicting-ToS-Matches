"""Module 2: Feature Engineering & Differential Transformers.

Calculates the 15 distinct differential features (Team A minus Team B),
the auxiliary skill control variable (delta_team_kd), and the binary target label.
"""

from collections import Counter
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Optional
import pandas as pd

# Ensure project root is in python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import (
    CLASS_HUNTER,
    CLASS_TITAN,
    CLASS_WARLOCK,
    ITEM_SUBTYPE_AUTO_RIFLE,
    ITEM_SUBTYPE_FUSION_RIFLE,
    ITEM_SUBTYPE_HAND_CANNON,
    ITEM_SUBTYPE_PULSE_RIFLE,
    ITEM_SUBTYPE_SCOUT_RIFLE,
    ITEM_SUBTYPE_SHOTGUN,
    ITEM_SUBTYPE_SIDEARM,
    ITEM_SUBTYPE_SMG,
    ITEM_SUBTYPE_SNIPER,
    TIER_TYPE_EXOTIC,
)


class MatchFeatureTransformer:
    """Transforms raw match and player records into differential match-level features."""

    def __init__(self, item_lookup_fn: Optional[Callable[[int], Optional[Dict[str, Any]]]] = None):
        """
        Args:
            item_lookup_fn: Optional function to query DestinyInventoryItemDefinition
                            from manifest given a weapon referenceId.
        """
        self.item_lookup = item_lookup_fn or (lambda h: None)

    def classify_weapon(self, item_hash: int) -> Dict[str, Any]:
        """Classifies a weapon hash into archetype and tier."""
        item_def = self.item_lookup(item_hash)
        if not item_def:
            return {"sub_type": None, "tier_type": None}

        sub_type = item_def.get("itemSubType")
        inventory = item_def.get("inventory", {})
        tier_type = inventory.get("tierType")

        return {
            "sub_type": sub_type,
            "tier_type": tier_type,
            "name": item_def.get("displayProperties", {}).get("name", "Unknown")
        }

    def compute_team_metrics(self, players: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Aggregates tactical composition, loadouts, playstyle, and skill for a 3-player team."""
        class_counts = Counter(p.get("class_type") for p in players)
        unique_classes = len(set(p.get("class_type") for p in players if p.get("class_type") is not None))

        # Class counts
        warlocks = class_counts.get(CLASS_WARLOCK, 0)
        hunters = class_counts.get(CLASS_HUNTER, 0)
        titans = class_counts.get(CLASS_TITAN, 0)

        # Loadouts
        hand_cannons = 0
        pulse_scouts = 0
        auto_smg_sidearms = 0
        snipers = 0
        shotguns_fusions = 0
        exotic_weapons = 0

        total_kills = 0
        total_precision_kills = 0
        total_ability_kills = 0
        total_kd_sum = 0.0

        clan_tags = []
        fireteam_ids = []

        for p in players:
            clan = p.get("clan_tag", "").strip()
            if clan:
                clan_tags.append(clan)

            ft_id = p.get("fireteam_id")
            if ft_id is not None:
                fireteam_ids.append(ft_id)

            p_kills = p.get("kills", 0)
            p_prec = p.get("precision_kills", 0)
            p_ability = p.get("ability_kills", 0)
            p_kd = p.get("kd", 0.0)

            total_kills += p_kills
            total_precision_kills += p_prec
            total_ability_kills += p_ability
            total_kd_sum += p_kd

            player_subtypes = set()
            player_has_exotic = False
            for weapon in p.get("weapons", []):
                ref_id = weapon.get("reference_id")
                if not ref_id:
                    continue
                info = self.classify_weapon(ref_id)
                st = info.get("sub_type")
                tt = info.get("tier_type")

                if st is not None:
                    player_subtypes.add(st)
                if tt == TIER_TYPE_EXOTIC:
                    player_has_exotic = True

            # Count distinct users per archetype for the 3-player team
            if ITEM_SUBTYPE_HAND_CANNON in player_subtypes:
                hand_cannons += 1
            if ITEM_SUBTYPE_PULSE_RIFLE in player_subtypes or ITEM_SUBTYPE_SCOUT_RIFLE in player_subtypes:
                pulse_scouts += 1
            if any(st in player_subtypes for st in (ITEM_SUBTYPE_AUTO_RIFLE, ITEM_SUBTYPE_SMG, ITEM_SUBTYPE_SIDEARM)):
                auto_smg_sidearms += 1
            if ITEM_SUBTYPE_SNIPER in player_subtypes:
                snipers += 1
            if any(st in player_subtypes for st in (ITEM_SUBTYPE_SHOTGUN, ITEM_SUBTYPE_FUSION_RIFLE)):
                shotguns_fusions += 1
            if player_has_exotic:
                exotic_weapons += 1

        # Synergy: Clan tag pairs
        premade_clan_pairs = 0
        clan_counter = Counter(clan_tags)
        for count in clan_counter.values():
            if count >= 2:
                premade_clan_pairs += (count * (count - 1)) // 2

        # Synergy: Prior fireteam matches queued together
        fireteam_match_freq = 1 if len(set(fireteam_ids)) == 1 and len(fireteam_ids) == len(players) else 0

        # Ratios (safe division)
        weapon_kills = max(1, total_kills - total_ability_kills)
        ability_reliance = total_ability_kills / weapon_kills if total_kills > 0 else 0.0
        precision_ratio = total_precision_kills / max(1, total_kills) if total_kills > 0 else 0.0
        team_avg_kd = total_kd_sum / max(1, len(players))

        return {
            "warlocks": warlocks,
            "hunters": hunters,
            "titans": titans,
            "class_diversity": unique_classes,
            "hand_cannons": hand_cannons,
            "pulse_scouts": pulse_scouts,
            "auto_smg_sidearm": auto_smg_sidearms,
            "snipers": snipers,
            "shotguns_fusions": shotguns_fusions,
            "exotic_weapons": exotic_weapons,
            "premade_clan_pairs": premade_clan_pairs,
            "recent_fireteam_matches": fireteam_match_freq,
            "ability_reliance": ability_reliance,
            "precision_ratio": precision_ratio,
            "team_avg_kd": team_avg_kd
        }

    def transform_match(self, raw_match: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Calculates difference vector (Team A - Team B) for a single match."""
        players = raw_match.get("players", [])
        if len(players) != 6:
            return None

        # Partition players by team ID
        team_ids = list(raw_match.get("teams", {}).keys())
        if len(team_ids) != 2:
            return None

        team_a_id, team_b_id = team_ids[0], team_ids[1]
        team_a_players = [p for p in players if p.get("team_id") == team_a_id]
        team_b_players = [p for p in players if p.get("team_id") == team_b_id]

        if len(team_a_players) != 3 or len(team_b_players) != 3:
            return None

        metrics_a = self.compute_team_metrics(team_a_players)
        metrics_b = self.compute_team_metrics(team_b_players)

        # Target label: 1 if Team A won, 0 otherwise
        target_a_wins = 1 if raw_match["teams"][team_a_id].get("won", False) else 0

        # Construct differential feature row
        return {
            "activity_id": raw_match.get("activity_id"),
            # 1. Environment
            "map_hash": raw_match.get("map_hash"),
            # 2-5. Class Comp Deltas
            "delta_warlocks": metrics_a["warlocks"] - metrics_b["warlocks"],
            "delta_hunters": metrics_a["hunters"] - metrics_b["hunters"],
            "delta_titans": metrics_a["titans"] - metrics_b["titans"],
            "delta_class_diversity": metrics_a["class_diversity"] - metrics_b["class_diversity"],
            # 6-8. Primary Loadout Deltas
            "delta_hand_cannons": metrics_a["hand_cannons"] - metrics_b["hand_cannons"],
            "delta_pulse_scouts": metrics_a["pulse_scouts"] - metrics_b["pulse_scouts"],
            "delta_auto_smg_sidearm": metrics_a["auto_smg_sidearm"] - metrics_b["auto_smg_sidearm"],
            # 9-10. Special Loadout Deltas
            "delta_snipers": metrics_a["snipers"] - metrics_b["snipers"],
            "delta_shotguns_fusions": metrics_a["shotguns_fusions"] - metrics_b["shotguns_fusions"],
            # 11. Tier Delta
            "delta_exotic_weapons": metrics_a["exotic_weapons"] - metrics_b["exotic_weapons"],
            # 12. Synergy Delta
            "delta_premade_clan_pairs": metrics_a["premade_clan_pairs"] - metrics_b["premade_clan_pairs"],
            # 13-14. Playstyle Deltas
            "delta_ability_reliance": round(metrics_a["ability_reliance"] - metrics_b["ability_reliance"], 4),
            "delta_precision_ratio": round(metrics_a["precision_ratio"] - metrics_b["precision_ratio"], 4),
            # 15. Synergy Frequency Delta
            "delta_recent_fireteam_matches": metrics_a["recent_fireteam_matches"] - metrics_b["recent_fireteam_matches"],
            # Auxiliary Control Variable
            "delta_team_kd": round(metrics_a["team_avg_kd"] - metrics_b["team_avg_kd"], 4),
            # Binary Target Label
            "target_A_wins": target_a_wins
        }

    def transform_batch_to_dataframe(self, raw_matches: List[Dict[str, Any]]) -> pd.DataFrame:
        """Transforms a collection of raw matches into a feature DataFrame."""
        rows = []
        for match in raw_matches:
            transformed = self.transform_match(match)
            if transformed:
                rows.append(transformed)
        return pd.DataFrame(rows)
