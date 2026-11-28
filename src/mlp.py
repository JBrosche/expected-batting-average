import argparse
import copy
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

torch.use_deterministic_algorithms(True)

# Create path and input dimensions
OPTS = None
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "batted_balls.npy"
RESULTS = ROOT / "results"
INPUT_DIM = 42 # 5 continuous, 37 one hot encoding

# Log reg class basically exactly from hw 2
class LogisticRegression(nn.Module):
    def __init__(self):
        super(LogisticRegression, self).__init__()
        self.linear = nn.Linear(INPUT_DIM, 1)

    def forward(self, x):
        output = self.linear(x).squeeze(1) # Bring dimension down
        return output

# TwoLayer form hw2
class TwoLayerMLP(nn.Module):
    def __init__(self, hidden_dim, dropout_prob=0.0):
        super(TwoLayerMLP, self).__init__()

        self.linear1 = nn.Linear(INPUT_DIM, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout_prob)

    def forward(self, x):
        h = self.linear1(x)
        h = F.relu(h)
        h = self.dropout(h)
        output = self.linear2(h).squeeze(1)
        return output

# ThreeLayer from hw2
class ThreeLayerMLP(nn.Module):
    def __init__(self, hidden_dim, dropout_prob=0.0):
        super(ThreeLayerMLP, self).__init__()

        self.linear1 = nn.Linear(INPUT_DIM, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.linear3 = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout_prob)
    
    def forward(self, x):
        h = self.linear1(x)
        h = F.relu(h)
        h = self.dropout(h)
        h = self.linear2(h)
        h = F.relu(h)
        h = self.dropout(h)
        output = self.linear3(h).squeeze(1)
        return output

# FourLayer extended from hw2
class FourLayerMLP(nn.Module):
    def __init__(self, hidden_dim, dropout_prob=0.0):
        super(FourLayerMLP, self).__init__()

        self.linear1 = nn.Linear(INPUT_DIM, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.linear3 = nn.Linear(hidden_dim, hidden_dim)
        self.linear4 = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout_prob)
    
    def forward(self, x):
        h = self.linear1(x)
        h = F.relu(h)
        h = self.dropout(h)
        h = self.linear2(h)
        h = F.relu(h)
        h = self.dropout(h)
        h = self.linear3(h)
        h = F.relu(h)
        h = self.dropout(h)
        output = self.linear4(h).squeeze(1)
        return output

def train(model, X_train, y_train, X_dev, y_dev, lr=1e-3, batch_size=256, 
          num_epochs=100, weight_decay=0.0, patience=10):
    start_time = time.time()
    loss_func = nn.BCEWithLogitsLoss() # binary cross entropy
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay) # Adam optimizer

    # Prep train set
    train_dataset = TensorDataset(X_train, y_train)

    # Early stopping values
    best_dev_loss = float('inf')
    best_checkpoint = None
    best_epoch = -1

    for t in range(num_epochs):
        train_loss_sum = 0.0
        train_num_correct = 0

        model.train()

        # Basically the same as hw2
        for batch in DataLoader(train_dataset, batch_size=batch_size, shuffle=True):
            x_batch, y_batch = batch
            optimizer.zero_grad()
            logits = model(x_batch)
            loss = loss_func(logits, y_batch)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * len(y_batch)
            preds = (logits >= 0).float() # binary classification so just count
            train_num_correct += torch.sum(preds == y_batch).item()

        train_loss = train_loss_sum / len(y_train)
        train_acc = train_num_correct / len(y_train)
        model.eval()

        with torch.no_grad():
            dev_logits = model(X_dev)
            dev_loss = loss_func(dev_logits, y_dev).item() # Track lsos too since I want loss for my objective
            dev_preds = (dev_logits >= 0).float()
            dev_acc = torch.mean((dev_preds == y_dev).float()).item()
            # Early stopping
            if dev_loss < best_dev_loss:
                best_dev_loss = dev_loss
                best_checkpoint = copy.deepcopy(model.state_dict())
                best_epoch = t

        print(f'Epoch {t: <2}: train_loss={train_loss:.5f}, train_acc={train_acc:.5f}, '
              f'dev_loss={dev_loss:.5f}, dev_acc={dev_acc:.5f}')

        if t - best_epoch >= patience:
            print(f'No dev improvement for {patience} epochs, stopping early')
            break

    # Update model parameters
    model.load_state_dict(best_checkpoint)
    end_time = time.time()
    print(f'Training took {end_time - start_time:.2f} seconds')
    print(f'\nBest epoch was {best_epoch}, dev_loss={best_dev_loss:.5f}')

# Basically just copied from hw2 again
def evaluate(model, X, y, name):
    model.eval() 
    with torch.no_grad():
        logits = model(X)
        loss = F.binary_cross_entropy_with_logits(logits, y).item()
        y_preds = (logits >= 0).float()
        acc = torch.mean((y_preds == y).float()).item()
    print(f'    {name} Log loss: {loss:.5f}  Accuracy: {acc:.5f}')
    return loss, acc

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=['linear', 'mlp2', 'mlp3', 'mlp4'])
    parser.add_argument('--learning-rate', '-r', type=float, default=1e-3)
    parser.add_argument('--batch-size', '-b', type=int, default=256)
    parser.add_argument('--num-epochs', '-T', type=int, default=100)
    parser.add_argument('--hidden-dim', '-i', type=int, default=64)
    parser.add_argument('--dropout-prob', '-p', type=float, default=0.0)
    parser.add_argument('--weight-decay', '-w', type=float, default=0.0)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--data-path', default=str(DATA_PATH))
    parser.add_argument('--save-preds', action='store_true')
    parser.add_argument('--test', action='store_true')
    return parser.parse_args()

def main():
    # Set random seed
    torch.manual_seed(0)

    # Read the data
    all_data = np.load(OPTS.data_path, allow_pickle=True).item()
    X_train = torch.tensor(all_data['X_train'], dtype=torch.float)
    y_train = torch.tensor(all_data['y_train'], dtype=torch.float)
    X_dev = torch.tensor(all_data['X_dev'], dtype=torch.float)
    y_dev = torch.tensor(all_data['y_dev'], dtype=torch.float)
    X_test = torch.tensor(all_data['X_test'], dtype=torch.float)
    y_test = torch.tensor(all_data['y_test'], dtype=torch.float)

    # Train model
    if OPTS.model == 'linear':
        model = LogisticRegression()
    elif OPTS.model == 'mlp2':
        model = TwoLayerMLP(hidden_dim=OPTS.hidden_dim, dropout_prob=OPTS.dropout_prob)
    elif OPTS.model == 'mlp3':
        model = ThreeLayerMLP(hidden_dim=OPTS.hidden_dim, dropout_prob=OPTS.dropout_prob)
    elif OPTS.model == 'mlp4':
        model = FourLayerMLP(hidden_dim=OPTS.hidden_dim, dropout_prob=OPTS.dropout_prob)

    print(f'{OPTS.model}: {sum(p.numel() for p in model.parameters()):,} parameters')
    train(model, X_train, y_train, X_dev, y_dev, lr=OPTS.learning_rate, batch_size=OPTS.batch_size, 
          num_epochs=OPTS.num_epochs, weight_decay=OPTS.weight_decay, patience=OPTS.patience)

    # Evaluate Model
    print('\nEvaluating final model:')
    train_loss, train_acc = evaluate(model, X_train, y_train, 'Train')
    dev_loss, dev_acc = evaluate(model, X_dev, y_dev, 'Dev')
    if OPTS.test:
        test_loss, test_acc = evaluate(model, X_test, y_test, 'Test')

    if OPTS.save_preds:
        RESULTS.mkdir(exist_ok=True)
        with torch.no_grad():
            dev_probs = torch.sigmoid(model(X_dev)).numpy()
        name = (f'{OPTS.model}_h{OPTS.hidden_dim}_lr{OPTS.learning_rate}_b{OPTS.batch_size}'
                f'_p{OPTS.dropout_prob}_wd{OPTS.weight_decay}')
        np.save(RESULTS / f'{name}_dev_preds.npy', dev_probs)

if __name__ == '__main__':
    OPTS = parse_args()
    main()

