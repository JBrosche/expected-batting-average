# Expected Batting Average on Batted Ball

CSCI 467 (Intro to Machine Learning) final project, Josef Brosche.

Predicts the probability that an MLB batted ball becomes a hit from information available at the moment of contact (exit velocity, launch angle, spray angle, batter handedness, sprint speed, ballpark, and defensive alignment). Three models are compared: logistic regression (baseline), a multilayer perceptron (MLP), and a random forest (RF).

| Model | Test log loss | Test accuracy |
|---|---|---|
| Logistic regression | 0.5452 | 0.7383 |
| MLP (3 hidden layers, h = 32) | 0.3125 | 0.8609 |
| Random forest (300 trees) | 0.3210 | 0.8587 |

## Repository structure

```
src/
  download_data.py     # downloads Statcast batted balls and sprint speed (2023-2026)
  build_dataset.py     # filters, labels, builds features, splits train/dev/test
  logreg.py            # logistic regression baseline 
  mlp.py               # MLP 
  rand_forest.py       # random forest 
error_analysis.ipynb   # dev set error analysis 
results/               # saved dev set predictions used by the notebook
```

## Data

All data comes from MLB Statcast through Baseball Savant, downloaded with the `pybaseball` library:

- Statcast Search: https://baseballsavant.mlb.com/statcast_search
- Sprint speed leaderboard: https://baseballsavant.mlb.com/leaderboard/sprint_speed

The `data/` folder is not included in this repository, the commands to create it are below

## Setup

Python 3.11

```
pip install numpy pandas pyarrow matplotlib tqdm torch scikit-learn pybaseball jupyter
```

All commands below are run from the repository root. Every script prints its train/dev (and test, with `--test`) log loss and accuracy to the console. Random seeds are fixed (split seed 12345 in `build_dataset.py`, `torch.manual_seed(0)` in `mlp.py`, `random_state=0` in `rand_forest.py`), so results are reproducible

## Commands to reproduce all results

### 1. Build the dataset

```
python src/download_data.py
python src/build_dataset.py
```

`download_data.py` saves raw parquet files to `data/raw/` 
`build_dataset.py` saves the processed train/dev/test splits to `data/processed/`

### 2. Logistic regression (Table 1)

```
python src/logreg.py --l2 0,1e-4,1e-3,1e-2,1e-1
python src/logreg.py --l2 1e-4 --test --save-preds
```

The first command runs the L2 sweep and saves `results/logreg_l2_sweep.png`. The second is the final model.

### 3. MLP (Tables 2-4)

`mlp2`, `mlp3`, and `mlp4` have 1, 2, and 3 hidden layers.

Table 2, learning rate and batch size:

```
python src/mlp.py mlp3 -i 64 -r 3e-4 -b 256
python src/mlp.py mlp3 -i 64 -r 3e-4 -b 1024
python src/mlp.py mlp3 -i 64 -r 1e-3 -b 256
python src/mlp.py mlp3 -i 64 -r 1e-3 -b 1024
python src/mlp.py mlp3 -i 64 -r 3e-3 -b 256
python src/mlp.py mlp3 -i 64 -r 3e-3 -b 1024
python src/mlp.py mlp3 -i 64 -r 1e-2 -b 256
python src/mlp.py mlp3 -i 64 -r 1e-2 -b 1024
```

Table 3, number of hidden layers and hidden size:

```
python src/mlp.py mlp2 -i 32 -r 3e-3 -b 1024
python src/mlp.py mlp2 -i 64 -r 3e-3 -b 1024
python src/mlp.py mlp2 -i 128 -r 3e-3 -b 1024
python src/mlp.py mlp3 -i 32 -r 3e-3 -b 1024
python src/mlp.py mlp3 -i 64 -r 3e-3 -b 1024
python src/mlp.py mlp3 -i 128 -r 3e-3 -b 1024
python src/mlp.py mlp4 -i 32 -r 3e-3 -b 1024
python src/mlp.py mlp4 -i 64 -r 3e-3 -b 1024
python src/mlp.py mlp4 -i 128 -r 3e-3 -b 1024
```

Table 4, dropout and weight decay (dopout 0 and weight decay 0 row is from Table 3):

```
python src/mlp.py mlp4 -i 32 -r 3e-3 -b 1024 -p 0.1
python src/mlp.py mlp4 -i 32 -r 3e-3 -b 1024 -p 0.2
python src/mlp.py mlp4 -i 32 -r 3e-3 -b 1024 -w 1e-5
python src/mlp.py mlp4 -i 32 -r 3e-3 -b 1024 -w 1e-4
```

Final MLP:

```
python src/mlp.py mlp4 -i 32 -r 3e-3 -b 1024 -w 1e-5 --test --save-preds
```

### 4. Random forest (Tables 5-6)

Table 5, features per split (`-f`) and minimum leaf size (`-l`), 100 trees with no depth limit:

```
python src/rand_forest.py -n 100 -f sqrt -l 1
python src/rand_forest.py -n 100 -f sqrt -l 5
python src/rand_forest.py -n 100 -f sqrt -l 10
python src/rand_forest.py -n 100 -f sqrt -l 20
python src/rand_forest.py -n 100 -f sqrt -l 50
python src/rand_forest.py -n 100 -f 0.33 -l 1
python src/rand_forest.py -n 100 -f 0.33 -l 5
python src/rand_forest.py -n 100 -f 0.33 -l 10
python src/rand_forest.py -n 100 -f 0.33 -l 20
python src/rand_forest.py -n 100 -f 0.33 -l 50
python src/rand_forest.py -n 100 -f 0.5 -l 1
python src/rand_forest.py -n 100 -f 0.5 -l 5
python src/rand_forest.py -n 100 -f 0.5 -l 10
python src/rand_forest.py -n 100 -f 0.5 -l 20
python src/rand_forest.py -n 100 -f 0.5 -l 50
python src/rand_forest.py -n 100 -f 1.0 -l 1
python src/rand_forest.py -n 100 -f 1.0 -l 5
python src/rand_forest.py -n 100 -f 1.0 -l 10
python src/rand_forest.py -n 100 -f 1.0 -l 20
python src/rand_forest.py -n 100 -f 1.0 -l 50
```

(`sqrt`, `0.33`, `0.5`, and `1.0` give 6, 13, 21, and 42 of the 42 features)

Table 6, maximum depth (`-d`) and number of trees (`-n`), with 21 features per split and minimum leaf size 20 (no limit and 100 tree row is from Table 5):

```
python src/rand_forest.py -n 100 -f 0.5 -l 20 -d 10
python src/rand_forest.py -n 100 -f 0.5 -l 20 -d 20
python src/rand_forest.py -n 100 -f 0.5 -l 20 -d 30
python src/rand_forest.py -n 25 -f 0.5 -l 20
python src/rand_forest.py -n 50 -f 0.5 -l 20
python src/rand_forest.py -n 200 -f 0.5 -l 20
python src/rand_forest.py -n 300 -f 0.5 -l 20
```

Final random forest:

```
python src/rand_forest.py -n 300 -f 0.5 -l 20 --test --save-preds
```

### 5. Error analysis (Table 8 and Section 7)

Requires the three `--save-preds` runs above (their outputs are already included in `results/`):

```
jupyter nbconvert --to notebook --execute --inplace error_analysis.ipynb
```

Or run all cells in `error_analysis.ipynb`