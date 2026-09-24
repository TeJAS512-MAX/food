"""Compare checkpoint performance on the normal test set and a second dataset."""

import argparse
import json
from pathlib import Path

import torch

from metrics import test_generalization_across_methods
from model import load_checkpoint


parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, default=Path("models/best_model.pt"))
parser.add_argument("--primary-test", type=Path, default=Path("data/processed/test"))
parser.add_argument("--second-test", type=Path, required=True,
                    help="Another ImageFolder test directory with real/fake folders")
args = parser.parse_args()
model = load_checkpoint(args.checkpoint, torch.device("cpu"))
results = test_generalization_across_methods(
    model, {"in_domain": args.primary_test, "second_dataset": args.second_test}, torch.device("cpu")
)
print(json.dumps(results, indent=2))
Path("results").mkdir(exist_ok=True)
Path("results/generalization.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
