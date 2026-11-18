# Cleaned Dataset Schema Specification (Destiny 2 Trials of Osiris)

Master's Project: Data Mining and Data Warehousing (DMDW)  
Target File: data/processed/trials_matches_cleaned.csv  

---

## 1. Overview and Dataset Purpose

The cleaned dataset represents the final sanitized dataset engineered specifically for machine learning benchmarking. It resolves the two primary data threats identified in competitive Destiny 2 research:

1. Target Leakage: Match-outcome artifacts (such as post-game victory medals or round scores) are excluded from the feature space so models predict outcomes based solely on team makeup and combat setup.
2. Skill Gap Confounding (Blowout Lobbies): When a high-tier fireteam plays against novices, player skill overwhelms loadout dynamics. The cleaned dataset isolates closely contested lobbies so tactical features have genuine predictive value.

Key Parameters:
- Output CSV: data/processed/trials_matches_cleaned.csv
- Filter Rule: Absolute Delta Team K/D must be 1.0 or lower (-1.0 to +1.0)
- Match Format: Valid 3v3 matches with exactly 3 players on Team A and 3 players on Team B
- Target Usage: Benchmarking Model A (tactical composition only) against Model B (tactical composition with skill control)

---

## 2. Why Lobby Filtering is Essential

In open Trials of Osiris matchmaking, roughly 40% to 60% of lobbies are extreme blowouts where the difference in team K/D reaches +3.0, +4.5, or even +5.6. In these matches:

1. Skill Dominates Strategy: A top-tier player with off-meta weapons will consistently defeat beginner players regardless of sightlines, weapon ranges, or subclass synergy.
2. Distortion of Tactical Signals in Model A: If blowout matches remain in the dataset, Model A (which intentionally excludes skill metrics) will mistakenly associate victory with whatever random weapons the winning team happened to hold.
3. Loss Function Skewing in Model B: In decision tree ensembles and gradient boosted models (such as Random Forest and XGBoost), massive K/D outliers monopolize decision tree splits, blinding the algorithm to weapon and class interactions.

The Cleaning Rule:
Only matches where Absolute Delta Team K/D is less than or equal to 1.0 are retained.

This preserves closely contested, highly competitive matches (for example, Delta Team K/D values of +0.02 or -0.05) where tactical choices, weapon ranges, and team synergy determine the winner.

---

## 3. Feature Definitions and Schema Details

Every row represents one competitive 3v3 match. All tactical features are differential metrics calculated as:  
Delta = (Team A Metric) - (Team B Metric)

A positive value means Team A has more of that attribute, zero means equal representation, and a negative value means Team B has more.


### Match Identifiers

- activity_id
  - Type: Integer (64-bit)
  - Range: Positive integers
  - Purpose: Unique Bungie activity instance ID. Used for tracking, caching, and deduplication across data collection runs.

- map_hash
  - Type: Categorical / String
  - Range: Unique Destiny 2 map reference IDs
  - Purpose: Identifies the arena where the match took place. Maps dictate sightline distances, engagement zones, and the viability of long-range versus close-quarters loadouts.


### Class Composition Differential Features

- delta_warlocks
  - Type: Integer
  - Range: -3 to +3
  - Purpose: Difference in Warlock count. Tests the advantage of healing rifts, recovery utility, and area-denial grenades.

- delta_hunters
  - Type: Integer
  - Range: -3 to +3
  - Purpose: Difference in Hunter count. Tests the impact of mobility, dodge evasiveness, and radar manipulation.

- delta_titans
  - Type: Integer
  - Range: -3 to +3
  - Purpose: Difference in Titan count. Tests the tactical value of barricades for zone control and aggressive overshield pushes.

- delta_class_diversity
  - Type: Integer
  - Range: -2 to +2
  - Purpose: Difference in unique class count per team. Compares whether mono-class teams (such as 3 Titans) perform better or worse than flexible, mixed setups (Titan, Hunter, Warlock).


### Weapon Archetype Differential Features

- delta_hand_cannons
  - Type: Integer
  - Range: -3 to +3
  - Purpose: Difference in equipped hand cannons. Measures peak-shooting and cover-play capability at mid-range.

- delta_pulse_scouts
  - Type: Integer
  - Range: -3 to +3
  - Purpose: Difference in equipped pulse rifles and scout rifles. Measures lane suppression and defensive perimeter control.

- delta_auto_smg_sidearm
  - Type: Integer
  - Range: -3 to +3
  - Purpose: Difference in rapid-fire close-range weapons (auto rifles, submachine guns, and sidearms). Measures aggressive tracking and fast time-to-kill pushes.

- delta_snipers
  - Type: Integer
  - Range: -3 to +3
  - Purpose: Difference in sniper rifles. Measures long-range opening-pick potential at the start of each round.

- delta_shotguns_fusions
  - Type: Integer
  - Range: -3 to +3
  - Purpose: Difference in close-quarters special weapons (shotguns and fusion rifles). Measures corner denial and lethal push stopping power.

- delta_exotic_weapons
  - Type: Integer
  - Range: -3 to +3
  - Purpose: Difference in exotic weapon count. Measures the deployment of high-potency, unique exotic weapon perks.


### Fireteam Synergy and Coordination Features

- delta_premade_clan_pairs
  - Type: Integer
  - Range: -3 to +3
  - Purpose: Difference in teammates sharing the same clan tag. Acts as a proxy for premade voice communication, callouts, and coordination.

- delta_recent_fireteam_matches
  - Type: Integer
  - Range: -1 to +1
  - Purpose: Indicator of established fireteam chemistry and repeated cooperation over recent matches.


### Combat Playstyle Differential Features

- delta_ability_reliance
  - Type: Float
  - Range: -1.0 to +1.0
  - Purpose: Difference in the ratio of ability kills (grenades, melees, supers) relative to total kills. Measures reliance on abilities versus primary gunplay.

- delta_precision_ratio
  - Type: Float
  - Range: -1.0 to +1.0
  - Purpose: Difference in headshot precision kill percentage. Reflects the mechanical aiming discipline of each team in that lobby.


### Auxiliary Skill Control Variable

- delta_team_kd
  - Type: Float
  - Range: -1.0 to +1.0 (restricted by the hygiene filter)
  - Purpose: Difference in average team K/D ratio during the match. Used strictly in Model B as an auxiliary control feature to test how much additional explanatory power tactical composition provides beyond raw combat efficiency.


### Target Prediction Label

- target_A_wins
  - Type: Binary Integer (0 or 1)
  - Range: 1 if Team A won the match; 0 if Team B won the match
  - Purpose: Ground truth target label for binary classification algorithms.

---

## 4. Machine Learning Benchmark Model Configurations

The cleaned schema directly feeds into the project ablation framework:

- Model A (Pure Composition Model):
  - Uses the 15 tactical composition features (Features 1 through 15).
  - Explicitly excludes delta_team_kd.
  - Research Question: Can pre-match tactical loadout and team synergy alone predict match winners in competitive lobbies?

- Model B (Composition Plus Skill Control):
  - Uses all 15 tactical composition features plus delta_team_kd as a control variable.
  - Research Question: Does team composition provide statistically significant predictive lift even when controlling for baseline player combat efficiency?

---

## 5. Summary of Storage Files

- Cleaned Dataset (Filtered): data/processed/trials_matches_cleaned.csv
- Cleaned Dataset (Parquet Format): data/processed/trials_matches_cleaned.parquet
- Raw Dataset (Unfiltered Baseline): data/raw/trials_matches_unfiltered.csv
