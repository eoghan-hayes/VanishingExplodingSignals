import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets
from src.neural_network import NeuralNetwork
import numpy as np
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=4)
args = parser.parse_args()
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]    
RESULTS = ROOT / "results" / "result.json"

# Hardware configuration
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

# Activation functions of interest
ACTS = {"tanh": torch.tanh, "relu": torch.relu}

# Load the MNIST dataset
def load(train):
    ds = datasets.MNIST("./data", train=train, download=True)
    x = (ds.data.float() / 255 - 0.1307) / 0.3081
    return x.to(device), ds.targets.to(device)

# Seperate the test and train data
x_train, y_train = load(True)
x_test, y_test = load(False)

# Function for finding prediction accuracy within each run
@torch.no_grad()
def test_acc(net, chunk=1000):
    correct = sum((net(x_test[i:i + chunk]).argmax(1) == y_test[i:i + chunk]).sum().item()
                  for i in range(0, len(x_test), chunk))
    return correct / len(x_test)

# Main training loop
def train(act, c, depth, width, lr, epochs, bs, seed=0):
    """Train one network. Returns the accuracy of each epoch"""
    torch.manual_seed(seed)

    # Use the NeuralNetwork class from neural_network
    net = NeuralNetwork(depth=depth, width=width, activation=ACTS[act],
                    weight_init=NeuralNetwork.gaussian_init(c),
                    bias_init=torch.nn.init.zeros_,
                    d_in=784, d_out=10).to(device)

    # Optimiser = Stochastic Gradient Descent
    opt = torch.optim.SGD(net.parameters(), lr=lr)

    # List of accuracies 
    accs = []

    # Run a full epoch
    for epoch in range(epochs):
        perm = torch.randperm(len(x_train), device=device)

        # Loop over each minibatch
        for i in range(0, len(x_train), bs):
            idx = perm[i:i + bs]
            loss = F.cross_entropy(net(x_train[idx]), y_train[idx])

            # Parameter update
            opt.zero_grad()
            loss.backward()
            opt.step()

        # Add test accuracy of current epoch to the list
        accs.append(test_acc(net))
        print(f"  epoch {epoch + 1}: test acc {accs[-1]:.3f}")
    return accs

# Experiment configurations
defaults = dict(act="tanh", c=1.0, depth=100, width=256, lr=0.001, epochs=5, bs=128, seed=args.seed)

# Test more values closer to c*
def c_grid(lo, hi, c_star, coarse=0.2, fine=0.05, fine_width=0.4):
    """Coarse steps on [lo, hi], fine steps on [c* - fine_width, c* + fine_width]."""
    pts = np.concatenate([np.arange(lo, hi + 1e-9, coarse),
                          np.arange(c_star - fine_width, c_star + fine_width + 1e-9, fine)])
    return np.unique(np.round(pts, 2)).tolist() # np.unique sorts the list and removes repeated values

gains = {"tanh": c_grid(0.2, 4.8, c_star=1.0),
         "relu": c_grid(0.2, 3.8, c_star=2.0)}
depths = [1,2,4,8,16,32,64,128,256]

configs = [dict(act=a, c=c, depth=L) for a, cs in gains.items() for c in cs for L in depths]

# Run the training loop on the configurations and store the results in a JSON file
import os
results = json.load(open(RESULTS)) if RESULTS.exists() else []
done = [{k: r[k] for k in defaults} for r in results] # search the results already computed

for k, cfg in enumerate(configs, 1):
    cfg = {**defaults, **cfg}
    if cfg in done:
        continue
    print(f"[{k}/{len(configs)}] {cfg}")
    results.append({**cfg, "test_acc": train(**cfg)})
    with open(RESULTS, "w") as f:                          
        json.dump(results, f, indent=1)