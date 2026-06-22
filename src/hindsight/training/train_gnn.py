"""Train the GNN attributor on a corpus (GPU tier).

    python -m hindsight.training.train_gnn --corpus data/corpus/corpus.jsonl \
        --epochs 60 --hidden 96 --out data/results/gnn

Trains in seconds on a single 3090; the 3-GPU box is overkill for the GNN but
ideal for scaling the corpus to tens of thousands of runs.
"""

from __future__ import annotations

import argparse
import os
import pickle

from ..attribution.gnn import GNNAttributor
from ..eval.harness import stratified_split
from ..eval.metrics import score
from .dataset import load_corpus


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--train-frac", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/results/gnn")
    args = ap.parse_args()

    runs = load_corpus(args.corpus)
    train, test = stratified_split(runs, train_frac=args.train_frac, seed=args.seed)

    gnn = GNNAttributor(hidden=args.hidden, layers=args.layers, epochs=args.epochs, lr=args.lr,
                        seed=args.seed)
    gnn.fit(train)
    s = score("gnn", gnn.attribute_many(test), test)
    print(f"GNN  agent_acc={s.agent_acc:.3f}  step_acc={s.step_acc:.3f}  "
          f"(train={len(train)} test={len(test)})")

    os.makedirs(args.out, exist_ok=True)
    import torch

    torch.save(gnn.model.state_dict(), os.path.join(args.out, "gnn.pt"))
    with open(os.path.join(args.out, "vectorizer.pkl"), "wb") as f:
        pickle.dump(gnn.vec, f)
    print(f"Saved checkpoint -> {args.out}")


if __name__ == "__main__":
    main()
