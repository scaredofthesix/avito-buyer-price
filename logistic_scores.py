"""Export group-compatible logistic candidate probabilities for ensembling."""

import argparse
from pathlib import Path

import numpy as np

from solution import (
    PriceModel, candidate_items, make_predictions, print_metric, read_chats, tune_fold,
    write_predictions,
)
from tabular import calibrate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--validation-output", type=Path)
    parser.add_argument("--probability-dir", type=Path, required=True)
    args = parser.parse_args()
    train = list(dict.fromkeys(read_chats(args.data_dir / "train.csv", labeled=True)))
    chats = {
        "tune": [chat for chat in train if tune_fold(chat.chat_id)],
        "val": read_chats(args.data_dir / "val.csv", labeled=True),
        "test": read_chats(args.data_dir / "test.csv", labeled=False),
    }
    fitting = [chat for chat in train if not tune_fold(chat.chat_id)]
    fit_groups = [candidate_items(chat) for chat in fitting]
    groups = {name: [candidate_items(chat) for chat in split] for name, split in chats.items()}
    model = PriceModel()
    model.fit(fitting, fit_groups)
    scores = {name: model.scores(groups[name]) for name in chats}
    score, thresholds, prefer_maximum = calibrate(
        chats["tune"], groups["tune"], scores["tune"],
    )
    print(f"Tuning macro-F1={score:.4f}, thresholds={thresholds}, prefer_maximum={prefer_maximum}")
    args.probability_dir.mkdir(parents=True, exist_ok=True)
    for name in chats:
        flat = np.concatenate(scores[name])
        np.save(args.probability_dir / f"{name}.npy", flat)
        predictions = make_predictions(
            groups[name], scores[name], chats[name], thresholds, prefer_maximum,
        )
        if name != "test":
            print_metric(f"Logistic model on {name}", chats[name], predictions)
        if name == "val" and args.validation_output:
            write_predictions(args.validation_output, chats[name], predictions)
        if name == "test":
            write_predictions(args.output, chats[name], predictions)


if __name__ == "__main__":
    main()
