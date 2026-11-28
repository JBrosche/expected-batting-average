import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

# Create path
OPTS = None
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "batted_balls.npy"
RESULTS = ROOT / "results"
BASELINE_COLS = 3

# Create sigmoid function
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Pick baseline columns and add column of 1s for bias
def featurize(X, all_features=False):
    if not all_features:
        X = X[:, :BASELINE_COLS]
    ones = np.ones((X.shape[0], 1), dtype=X.dtype)
    return np.hstack([ones, X])

# Predicted value
def predict(w, X):
    return sigmoid(X @ w)

# Train logistic regression using gradient descent
def train_gradient_descent(X_train, y_train, lr=1.0, num_iters=2000, l2_reg=0.0):
    N, D = X_train.shape
    w = np.zeros(D)
    for i in tqdm(range(num_iters)):
        grad = X_train.T @ (predict(w, X_train) - y_train) / N
        reg = l2_reg * w
        reg[0] = 0.0
        w-= lr * (grad + reg)
    return w

# Measure and print log loss of a predictor on a dataset
def evaluate(w, X, y, name):
    s = X @ w
    loss = np.mean(np.logaddexp(0, s) - y * s)
    acc = np.mean((predict(w, X) >= 0.5) == y)
    print(f"    {name} Log loss: {loss:.5f}  Accuracy: {acc:.5f}")
    return loss, acc

def plot_sweep(l2s, train_losses, dev_losses, filename):
    plt.clf()
    plt.plot(l2s, train_losses, color='r', marker='*', linestyle='-', label='train')
    plt.plot(l2s, dev_losses, color='b', marker='*', linestyle='-', label='dev')
    plt.xscale('symlog', linthresh=1e-5)
    plt.xlabel('L2 regularization $\\lambda$')
    plt.ylabel('Log loss')
    plt.title('Train/Dev Log Loss vs. $\\lambda$ (Logistic Regression)')
    plt.legend()
    plt.savefig(filename)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--learning-rate', '-r', type=float, default=1.0)
    parser.add_argument('--num-iters', '-T', type=int, default=2000)
    parser.add_argument('--l2', type=lambda s: [float(x) for x in s.split(',')], default=[0.0])
    parser.add_argument('--all-features', action='store_true')
    parser.add_argument('--data-path', default=str(DATA_PATH))
    parser.add_argument('--save-preds', action='store_true')
    parser.add_argument('--test', action='store_true')
    return parser.parse_args()

def main():
    # Read in the data
    all_data = np.load(OPTS.data_path, allow_pickle=True).item()
    X_train = featurize(all_data['X_train'], OPTS.all_features).astype(np.float64)
    y_train = all_data['y_train'].astype(np.float64)
    X_dev = featurize(all_data['X_dev'], OPTS.all_features).astype(np.float64)
    y_dev = all_data['y_dev'].astype(np.float64)
    X_test = featurize(all_data['X_test'], OPTS.all_features).astype(np.float64)
    y_test = all_data['y_test'].astype(np.float64)
    tag = 'logreg_all' if OPTS.all_features else 'logreg'

    train_losses, dev_losses = [], []
    for l2 in OPTS.l2:
        print(f'lambda = {l2}:')

        # Train with gradient descent
        w = train_gradient_descent(X_train, y_train, lr=OPTS.learning_rate, num_iters=OPTS.num_iters, l2_reg=l2)

        # Evaluate on train, dev, an dtest sets if test flag
        train_loss, _ = evaluate(w, X_train, y_train, 'Train')
        dev_loss, _ = evaluate(w, X_dev, y_dev, 'Dev')
        train_losses.append(train_loss)
        dev_losses.append(dev_loss)
        if OPTS.test:
            evaluate(w, X_test, y_test, 'Test')
        if not OPTS.all_features:
            print(f'    Weights [bias, EV, LA, LA^2]: {np.round(w, 4)}')

        if OPTS.save_preds:
            RESULTS.mkdir(exist_ok=True)
            np.save(RESULTS / f'{tag}_l2_{l2}_dev_preds.npy', predict(w, X_dev))

    # Plot train and dev log loss
    if len(OPTS.l2) > 1:
        RESULTS.mkdir(exist_ok=True)
        plot_sweep(OPTS.l2, train_losses, dev_losses, RESULTS / f'{tag}_l2_sweep.png')

if __name__ == '__main__':
    OPTS = parse_args()
    main()

