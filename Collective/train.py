import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from common.engine import train
import argparse

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data", default="../../../ENHANCE_SAMPLING/TRPCAGE/10_DATA_TRPCAGE.npy")
    p.add_argument("--save-dir", default="runs")
    p.add_argument("--epochs", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    a=p.parse_args()
    train("collective", a.data, a.save_dir, a.epochs, a.batch_size, a.lr)
