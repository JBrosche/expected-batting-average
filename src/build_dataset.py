from pathlib import Path
import numpy as np
import pandas as pd
from torch.utils.data import random_split
import torch

# Create path and seed
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
SEED = 12345

# Create sets of hit and nonhit events
HITS = {"single", "double", "triple", "home_run"}
NONHITS = {"field_out", "force_out", "grounded_into_double_play", "double_play", 
           "triple_play", "fielders_choice", "fielders_choice_out", "field_error",
           "sac_fly", "sac_fly_double_play"}

# Lists of continuous events and categorical events that will be tracked
CONTINUOUS = ["launch_speed", "launch_angle", "launch_angle_sq", "spray_angle", "sprint_speed"]
CATEGORICAL = ["stand", "if_fielding_alignment", "of_fielding_alignment", "home_team"]
KEEP = ["game_year", "batter", "events", "des", "hit"] + CONTINUOUS + CATEGORICAL

# Load the data, sort it, and concatenate it into a df, also return sprint speed dataframe
def load_raw():
    files = sorted(RAW.glob("statcast_bip*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    ss = pd.read_parquet(RAW / "sprint_speed.parquet")
    return df, ss

# Filter the data
def filter_and_label(df):
    df = df[df["game_type"] == "R"] # regular season games
    df = df[~df["des"].str.contains("bunt", case=False, na=False)] # drop bunts
    df = df[df["events"].isin(HITS | NONHITS)].copy() # drop non events
    df["hit"] = df["events"].isin(HITS).astype(int) # New column that is 1 for hits 0 for nonhits
    return df

def add_spray_angle(df):
    # Albert's transformation which was cited in the write up
    x = df["hc_x"] - 125.42
    y = 198.27 - df["hc_y"]
    df["spray_angle"] = np.degrees(np.arctan2(x,y))
    df.loc[df["stand"] == "L", "spray_angle"] *= -1
    return df

# Create a dataframe of sprint speed for players based on the specific year
def add_sprint_speed(df, ss):
    # Filter and rename so can concat to statcast data
    ss = ss[["player_id", "game_year", "sprint_speed"]].rename(columns={"player_id": "batter"})
    # Make sure matching types to merge
    ss = ss.astype({"batter": "int64", "game_year": "int64"})
    df = df.astype({"batter": "int64", "game_year": "int64"})
    # Merge and fill missing values with mean
    df = df.merge(ss, on=["batter", "game_year"], how="left")
    df["sprint_speed"] = df["sprint_speed"].fillna(ss["sprint_speed"].mean())
    return df

# Split the indices for train, dev, and test at 70%, 10%, 20% respectively
def split_indices(N, seed):
    splits = random_split(range(N), [0.7, 0.1, 0.2], generator=torch.Generator().manual_seed(seed))
    return [s.indices for s in splits]

def featurize(df, train_idx):
    # Standardize the continuous values
    cont = df[CONTINUOUS]
    mean = cont.iloc[train_idx].mean()
    std = cont.iloc[train_idx].std()
    cont = (cont - mean) / std
    # One hot envoding for categorical values
    cat = pd.get_dummies(df[CATEGORICAL], dtype=float)
    # Concatenate the now fully numeric dataset
    X_df = pd.concat([cont, cat], axis=1)
    return X_df.to_numpy(dtype=np.float32), list(X_df.columns), mean.to_numpy(), std.to_numpy()

# Print split stat numbers, y is labels
def print_split_stats(y, splits):
    for name, idx in splits + [("total", np.arange(len(y)))]:
        # Count batted balls
        n = len(idx)
        # Count hits
        h = int(y[idx].sum())
        print(f"    {name:5s}  {n:>8,}  hits {h:>7,}  non-hits {n - h:>7,}  hit rate {h / n:.3f}")

def main():
    # Create folder
    PROCESSED.mkdir(parents=True, exist_ok=True)

    # Load raw data
    df, ss = load_raw()
    n_downloaded = len(df)

    # Clean and filter raw data
    df = filter_and_label(df)
    df = add_spray_angle(df)
    df = add_sprint_speed(df, ss)
    n_filtered = len(df)
    df["launch_angle_sq"] = df["launch_angle"] ** 2 # Create the baseline squared feature
    df = df.dropna(subset=CONTINUOUS + CATEGORICAL).reset_index(drop=True) # Drop rows missing any features

    # Split the data and build the feature matrix
    train_idx, dev_idx, test_idx = split_indices(len(df), SEED)
    X, feature_names, mean, std = featurize(df, train_idx)
    y = df["hit"].to_numpy(dtype=np.float32)

    # Dictionary of data
    all_data = {
        "X_train": X[train_idx], "y_train": y[train_idx],
        "X_dev": X[dev_idx], "y_dev": y[dev_idx],
        "X_test": X[test_idx], "y_test": y[test_idx],
        "feature_names": feature_names, "mean": mean, "std": std
    }
    np.save(PROCESSED / "batted_balls.npy", all_data)

    splits = [("train", train_idx), ("dev", dev_idx), ("test", test_idx)]
    for name, idx in splits:
        df.iloc[idx][KEEP].reset_index(drop=True).to_parquet(PROCESSED / f"{name}.parquet")

    # Report numbers for writeup
    print(f"Balls in play downloaded:    {n_downloaded:,}")
    print(f"After filtering:             {n_filtered:,}")
    print(f"Removed for missing values:  {n_filtered - len(df):,}")
    print(f"Number of features (D):      {X.shape[1]}")
    print("Splits:")
    print_split_stats(y, splits)

if __name__ == "__main__":
    main()