import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from common.engine import sample
import argparse

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="runs/model.pt")
    p.add_argument("--output", default="generated_samples.npy")
    p.add_argument("--n-samples", type=int, default=10000)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=256)
    a=p.parse_args()
    sample("multiscale", a.checkpoint, a.output, a.n_samples, a.steps, a.batch_size)
