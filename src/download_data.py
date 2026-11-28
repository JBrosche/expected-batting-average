from pathlib import Path
import pandas as pd
from pybaseball import statcast, statcast_sprint_speed, cache 


# Set up path for data into data/raw
cache.enable()
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

# Seasons to iterate over and columns that havve important info from statcast
SEASONS = range(2023, 2027) 
COLS = ["game_year", "game_type", "batter", "stand", "home_team", "type", "events", "des", "launch_speed",
        "launch_angle", "hc_x", "hc_y", "if_fielding_alignment", "of_fielding_alignment"]

# Iterate over seasons and download statcast data for each year
for yr in SEASONS:
    out = RAW / f"statcast_bip_{yr}.parquet"
    # Skip if file already exists
    if out.exists():
        print(f"{yr}: already downloaded")
        continue
    print(f"{yr}: downloading...")
    # Download statcast data
    raw = statcast(start_dt=f"{yr}-03-01", end_dt=f"{yr}-11-30")
    # Filter for balls in play and relevant columns
    bip = raw.loc[raw["type"] == "X", COLS].reset_index(drop=True)
    bip.to_parquet(out) 
    print(f"{yr}: saved {len(bip):,} balls in play")

# Path for sprint speed data and download if it doesn't exist
ss_out = RAW / "sprint_speed.parquet"
if not ss_out.exists():
    # Get one seasons leaderboard
    ss = pd.concat([statcast_sprint_speed(yr, min_opp=10).assign(game_year=yr) 
                    for yr in SEASONS], ignore_index=True)
    print("sprint speed columns:", list(ss.columns))
    ss.to_parquet(ss_out)
    print(f"sprint speed: saved {len(ss):,} player-seasons")
        