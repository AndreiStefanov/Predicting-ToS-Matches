# Raw Data Schema Specification (Destiny 2 Trials of Osiris)

> **Master's Project – Data Mining and Data Warehousing (DMDW)**  
> **Dataset Target:** `data/raw/trials_matches_unfiltered.csv` & `data/raw/pgcr/*.json`

---

## 1. Overview & Data Sources

The raw data layer preserves complete, unaltered match telemetry directly extracted from Bungie.net and cross-referenced with the local SQLite Bungie World Content Manifest.

* **Primary Endpoint:** Bungie.net Platform API — `GET /Destiny2/Stats/PostGameCarnageReport/{activityId}/`
* **Manifest Database:** Local SQLite database (`data/raw/manifest/destiny_manifest.sqlite`) containing `DestinyInventoryItemDefinition` and `DestinyActivityDefinition`.
* **Activity Mode:** Mode `84` (Trials of Osiris, competitive 3v3 elimination).
* **Filtering Status:** **UNFILTERED.** Contains all valid 3v3 matches regardless of skill disparity, blowout scores, or statistical outliers.

---

## 2. Bungie PGCR Raw JSON Architecture

Every unique match JSON stored under `data/raw/pgcr/{activity_id}.json` conforms to Bungie's Post-Game Carnage Report schema:

```text
PostGameCarnageReport
│
├── activityDetails
│   ├── referenceId                     # Map Reference Hash (e.g. 2487439334 = Burnout)
│   ├── instanceId                      # Unique 64-bit Match Activity ID
│   ├── mode                            # 84 (Trials of Osiris)
│   └── modes                           # [5, 84] (Crucible, Trials)
│
├── teams [Team A, Team B]
│   ├── teamId                          # Team identifier (e.g. 16, 17, 18, or 19)
│   ├── standing                        # 0 = Victory (Winner), 1 = Defeat
│   └── score                           # Final round score (e.g. 5 - 0, 5 - 4)
│
└── entries [6 Players]
    ├── characterId                     # Active Character ID
    ├── player
    │   ├── destinyUserInfo.membershipId# Unique Account ID
    │   ├── characterClass              # "Titan", "Hunter", or "Warlock"
    │   ├── classHash                   # Class Hash from manifest
    │   └── clanTag                     # Clan acronym (e.g. "FLAWLESS")
    ├── values
    │   ├── team                        # Team assignment
    │   ├── kills                       # Match total kills
    │   ├── deaths                      # Match total deaths
    │   ├── killsDeathsRatio            # Match K/D ratio
    │   └── fireteamId                  # Premade party identifier
    └── extended
        ├── values
        │   ├── weaponKillsSuper        # Super ability kills
        │   ├── weaponKillsMelee        # Melee ability kills
        │   ├── weaponKillsGrenade      # Grenade ability kills
        │   └── precisionKills          # Headshot precision kills
        └── weapons [List of weapon hashes deployed by player]
            ├── referenceId             # Weapon Item Definition Hash
            └── values.uniqueWeaponKills# Kills recorded with weapon
```

---

## 3. Raw Tabular Dataset Schema (`trials_matches_unfiltered.csv`)

The raw transformed table aggregates player telemetry into team-differential vectors ($\Delta = \text{Team A} - \text{Team B}$) across all 3v3 lobbies before data hygiene pruning:

| # | Column Name | Category | Data Type | Bungie API Source | Description |
|---|---|---|---|---|---|
| — | `activity_id` | Metadata | Integer (int64) | `activityDetails.instanceId` | Unique Destiny 2 match instance ID |
| 1 | `map_hash` | Environment | String / Cat | `activityDetails.referenceId` | PvP map reference hash (identifies map geometry and sightlines) |
| 2 | `delta_warlocks` | Class Comp | Integer | `entry.player.characterClass` | Team A Warlock count minus Team B Warlock count |
| 3 | `delta_hunters` | Class Comp | Integer | `entry.player.characterClass` | Team A Hunter count minus Team B Hunter count |
| 4 | `delta_titans` | Class Comp | Integer | `entry.player.characterClass` | Team A Titan count minus Team B Titan count |
| 5 | `delta_class_diversity` | Class Comp | Integer | Calculated | Unique class count difference ($\{1, 2, 3\}$ classes per team) |
| 6 | `delta_hand_cannons` | Primary Archetype | Integer | `itemSubType == 6` | Hand Cannon users difference |
| 7 | `delta_pulse_scouts` | Primary Archetype | Integer | `itemSubType in (7, 14)` | Long-range primary rifle users difference |
| 8 | `delta_auto_smg_sidearm`| Primary Archetype | Integer | `itemSubType in (11, 24, 25)`| Close-range automatic primary users difference |
| 9 | `delta_snipers` | Special Archetype | Integer | `itemSubType == 12` | Sniper rifle users difference |
| 10 | `delta_shotguns_fusions`| Special Archetype | Integer | `itemSubType in (8, 9)` | Close-quarters special weapon users difference |
| 11 | `delta_exotic_weapons` | Weapon Tier | Integer | `inventory.tierType == 6` | Exotic-tier weapons deployed difference |
| 12 | `delta_premade_clan_pairs`| Synergy | Integer | `player.clanTag` | Difference in shared clan member pairs within fireteams |
| 13 | `delta_ability_reliance`| Playstyle | Float | `extended.values` | Difference in team ratio of ability kills to weapon kills |
| 14 | `delta_precision_ratio` | Playstyle | Float | `extended.values.precisionKills`| Difference in ratio of headshot kills to total kills |
| 15 | `delta_recent_fireteam_matches`| Synergy | Integer | `values.fireteamId` | Frequency teammates queued together as pre-made fireteam |
| 16 | `delta_team_kd` | Auxiliary Control | Float | `values.killsDeathsRatio` | Difference in rolling team average K/D ratio (contains blowouts) |
| 17 | `target_A_wins` | Target Label ($Y$)| Binary (0 or 1) | `teams[teamA].standing == 0` | Binary target: `1` if Team A won, `0` if Team B won |

---

## 4. Characteristics of the Raw Unfiltered Data

* **Skill Blowout Matches Present:** Contains lobbies with extreme historical skill disparities ($|\Delta\text{Team K/D}| > 1.0$, including blowout deltas exceeding $+4.5$ or $+5.6$).
* **Outlier Retention:** Preserves top 0.1% fireteam stomps against solo novices for exploratory data analysis (EDA) and baseline comparison.
* **Storage Location:** Generated at `data/raw/trials_matches_unfiltered.csv`.
