"""Build SFT data for the LM tracer from a labeled corpus.

Uses the SAME stratified split as the eval harness (train_frac=0.6, seed=0) so the
tracer trains on the train split and is evaluated apples-to-apples on the held-out
test split (the same split every other attributor is scored on).

    python -m hindsight.training.build_tracer_data --corpus data/corpus/corpus_5k.jsonl
"""

from __future__ import annotations

import argparse

from ..eval.harness import stratified_split
from ..eval.splits import fault_type_holdout
from .dataset import build_tracer_jsonl, load_corpus


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--train-frac", dest="train_frac", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holdout-faults", default=None,
                    help="comma-list of fault types to HOLD OUT of training "
                         "(generalization split); train=rest, test=held-out")
    ap.add_argument("--train-out", default="data/corpus/tracer_train.jsonl")
    ap.add_argument("--test-out", default="data/corpus/tracer_test.jsonl")
    args = ap.parse_args()

    runs = load_corpus(args.corpus)
    if args.holdout_faults:
        hold = [s.strip() for s in args.holdout_faults.split(",") if s.strip()]
        train, test = fault_type_holdout(runs, hold)
        print(f"FAULT-TYPE HOLDOUT: held out {hold}")
    else:
        train, test = stratified_split(runs, train_frac=args.train_frac, seed=args.seed)
    n_tr = build_tracer_jsonl(train, args.train_out)
    n_te = build_tracer_jsonl(test, args.test_out)
    print(f"tracer SFT: train={n_tr} -> {args.train_out} | test={n_te} -> {args.test_out}")


if __name__ == "__main__":
    main()
