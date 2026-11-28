import argparse
import time
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss

# Create path 
OPTS = None
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / 'data' / 'processed' / 'batted_balls.npy'
RESULTS = ROOT / 'results'
CATEGORICAL = ['stand', 'if_fielding_alignment', 'of_fielding_alignment', 'home_team']

# Parse max features
def parse_max_features(s):
    if s in ('sqrt', 'log2'):
        return s
    return float(s)

# Measure log loss and accuracy
def evaluate(model, X, y, name):
    probs = model.predict_proba(X)[:, 1]
    loss = log_loss(y, probs, labels=[0,1])
    acc = np.mean((probs >= 0.5) == y)
    print(f'    {name} Log Loss: {loss:.5f}   Accuracy: {acc:.5f}')
    return loss, acc

# Map encoding back to original feature
def feature_mapping(name):
    for cat in CATEGORICAL:
        if name.startswith(cat):
            return cat
    return name

# Print important features
def print_features(model, feature_names):
    totals = {}
    for name, importance in zip(feature_names, model.feature_importances_):
        mapped_name = feature_mapping(name)
        totals[mapped_name] = totals.get(mapped_name, 0) + importance
    print('\nFeature Importances:')
    for name, importance in sorted(totals.items(), key=lambda x: x[1], reverse=True):
        print(f'   {name:<25} {importance:.4f}')

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-trees', '-n', type=int, default=100)
    parser.add_argument('--max-depth', '-d', type=int, default=None)
    parser.add_argument('--min-samples-leaf', '-l', type=int, default=1)
    parser.add_argument('--max-features', '-f', type=parse_max_features, default='sqrt')
    parser.add_argument('--jobs', '-j', type=int, default=-1)
    parser.add_argument('--data-path', default=str(DATA_PATH))
    parser.add_argument('--save-preds', action='store_true')
    parser.add_argument('--test', action='store_true')
    return parser.parse_args()

def main():
    # Read the data
    all_data = np.load(OPTS.data_path, allow_pickle=True).item()
    X_train = all_data['X_train']
    y_train = all_data['y_train']
    X_dev = all_data['X_dev']
    y_dev = all_data['y_dev']
    X_test = all_data['X_test']
    y_test = all_data['y_test']

    # Create model
    model = RandomForestClassifier(n_estimators=OPTS.num_trees, criterion='gini', max_depth=OPTS.max_depth,
                                   min_samples_leaf=OPTS.min_samples_leaf, max_features=OPTS.max_features, bootstrap=True,
                                   n_jobs=OPTS.jobs, random_state=0)

    # Train model
    start_time = time.time()
    model.fit(X_train, y_train)
    end_time = time.time()
    print(f'Training took {end_time - start_time:.2f} seconds')
    num_leaves = np.mean([tree.get_n_leaves() for tree in model.estimators_])
    print(f'Average number of leaves per tree: {num_leaves:.2f}')

    # Evaluate Model
    print('\nEvaluating final model:')
    train_loss, train_acc = evaluate(model, X_train, y_train, 'Train')
    dev_loss, dev_acc = evaluate(model, X_dev, y_dev, 'Dev')
    if OPTS.test:
        test_loss, test_acc = evaluate(model, X_test, y_test, 'Test')

    print_features(model, all_data['feature_names'])

    if OPTS.save_preds:
        RESULTS.mkdir(parents=True, exist_ok=True)
        dev_probs = model.predict_proba(X_dev)[:, 1]
        name = (f'rf_n{OPTS.num_trees}_d{OPTS.max_depth}_l{OPTS.min_samples_leaf}_f{OPTS.max_features}')
        np.save(RESULTS / f'{name}_dev_preds.npy', dev_probs)

if __name__ == '__main__':
    OPTS = parse_args()
    main()
    