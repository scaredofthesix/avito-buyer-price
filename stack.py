"""Use dialogue-level offer detection to rerank the price candidates."""

import argparse
import hashlib
import math
import re
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from solution import (
    NONE, VERTICALS, candidate_items, make_predictions, print_metric, read_chats, tune_fold,
    unpack_scores, write_predictions,
)
from tabular import calibrate


NUMBERS = re.compile(r"\d+")
STRUCTURE = (
    "value", "distance_from_max", "is_max", "left_chars", "right_chars", "is_full",
    "candidate_currency", "buyer_reply_position", "range_low", "range_high", "intent",
    "negative", "negated", "preposition", "standalone", "ignored_unit", "question", "price_count",
)


def role_text(chat, seller):
    messages = [NUMBERS.sub("0", text.lower()[:230]) for role, text in chat.messages if role is seller]
    return " || ".join(messages)[:2200]


def dialogue_features(chat, group):
    features = {
        "vertical": chat.vertical,
        "candidate_count": math.log1p(len(group)),
        "message_count": math.log1p(len(chat.messages)),
        "buyer_message_count": math.log1p(sum(side is False for side, _ in chat.messages)),
    }
    for key in STRUCTURE:
        values = [item.features[key] for item in group]
        features[f"{key}_max"] = max(values, default=0.0)
        features[f"{key}_mean"] = sum(values) / len(values) if values else 0.0
    return features


class Presence:
    def __init__(self):
        self.buyer = TfidfVectorizer(
            analyzer="char", ngram_range=(2, 5), min_df=4, max_features=55_000, dtype=np.float32,
        )
        self.seller = TfidfVectorizer(
            analyzer="char", ngram_range=(2, 4), min_df=5, max_features=25_000, dtype=np.float32,
        )
        self.structured = DictVectorizer(dtype=np.float32)
        self.classifier = LogisticRegression(C=1.5, max_iter=160, solver="liblinear", random_state=17)

    def matrix(self, chats, groups, fit=False):
        streams = (
            (role_text(chat, False) for chat in chats),
            (role_text(chat, True) for chat in chats),
            (dialogue_features(chat, items) for chat, items in zip(chats, groups, strict=True)),
        )
        vectorizers = (self.buyer, self.seller, self.structured)
        return hstack([
            vectorizer.fit_transform(data) if fit else vectorizer.transform(data)
            for vectorizer, data in zip(vectorizers, streams, strict=True)
        ], format="csr")

    def fit(self, chats, groups):
        labels = [chat.target != NONE for chat in chats]
        weights = [1.8 if chat.vertical == "Services" else 1.0 for chat in chats]
        self.classifier.fit(self.matrix(chats, groups, fit=True), labels, sample_weight=weights)

    def scores(self, chats, groups):
        return self.classifier.predict_proba(self.matrix(chats, groups))[:, 1]


def meta_features(chats, groups, raw_scores, presence):
    flat = np.asarray(raw_scores, dtype=np.float32).T
    cursor = 0
    features, targets, owners = [], [], []
    for index, (chat, items) in enumerate(zip(chats, groups, strict=True)):
        scores = flat[cursor:cursor + len(items)]
        cursor += len(items)
        if not len(items):
            continue
        vertical = [float(chat.vertical == candidate) for candidate in VERTICALS]
        maximum = scores.max(axis=0)
        mean = scores.mean(axis=0)
        order = np.argsort(-scores, axis=0).argsort(axis=0)
        average = scores.mean(axis=1)
        for i, item in enumerate(items):
            row = [
                *scores[i], *maximum, *mean, *order[i], *(maximum - scores[i]), *vertical,
                presence[index], len(items), len(chat.messages), float(average[i]),
                *(item.features[name] for name in STRUCTURE),
            ]
            features.append(row)
            targets.append(chat.target != NONE and chat.target == item.raw)
            owners.append(index)
    if cursor != len(flat):
        raise ValueError("Meta-model scores do not match the candidate list")
    return np.asarray(features, dtype=np.float32), np.asarray(targets, dtype=np.int8), np.asarray(owners)


def group_fold(chat_id):
    return hashlib.blake2b(chat_id.encode("utf-8"), digest_size=2, person=b"meta").digest()[0] % 4


def train_meta(train, labels, weights):
    model = CatBoostClassifier(
        iterations=400, depth=4, learning_rate=0.045, l2_leaf_reg=12, thread_count=5,
        random_seed=17, allow_writing_files=False, verbose=False,
    )
    model.fit(train, labels, sample_weight=weights)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--scores", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--validation-output", type=Path)
    parser.add_argument("--probability-dir", type=Path)
    parser.add_argument("--include-val-in-final", action="store_true")
    args = parser.parse_args()

    train = list(dict.fromkeys(read_chats(args.data_dir / "train.csv", labeled=True)))
    fitting = [chat for chat in train if not tune_fold(chat.chat_id)]
    chats = {
        "tune": [chat for chat in train if tune_fold(chat.chat_id)],
        "val": read_chats(args.data_dir / "val.csv", labeled=True),
        "test": read_chats(args.data_dir / "test.csv", labeled=False),
    }
    groups = {name: [candidate_items(chat) for chat in split] for name, split in chats.items()}
    raw_scores = {name: [
        np.load(directory / (name + ".npy"), allow_pickle=False) for directory in args.scores
    ] for name in chats}

    print("Training the dialogue-level classifier", flush=True)
    presence = Presence()
    presence.fit(fitting, [candidate_items(chat) for chat in fitting])
    meta = {
        name: meta_features(split, groups[name], raw_scores[name], presence.scores(split, groups[name]))
        for name, split in chats.items()
    }
    tuning, targets, owners = meta["tune"]
    by_chat = np.asarray([group_fold(chat.chat_id) for chat in chats["tune"]])
    folds = by_chat[owners]
    chat_weights = np.asarray([1.8 if chat.vertical == "Services" else 1.0 for chat in chats["tune"]])
    weights = chat_weights[owners] / np.sqrt(np.bincount(owners)[owners])
    out_of_fold = np.empty(len(tuning), dtype=np.float32)
    for fold in range(4):
        keep = folds != fold
        model = train_meta(tuning[keep], targets[keep], weights[keep])
        out_of_fold[~keep] = model.predict_proba(tuning[~keep])[:, 1]
    best = None
    raw_tune = np.mean(raw_scores["tune"], axis=0)
    for mixer in (0, 0.25, 0.5, 0.75, 1):
        combined = mixer * out_of_fold + (1 - mixer) * raw_tune
        score, thresholds, prefer_maximum = calibrate(chats["tune"], groups["tune"], unpack_scores(combined, groups["tune"]))
        if best is None or score > best[0]:
            best = (score, thresholds, prefer_maximum, mixer)
    score, thresholds, prefer_maximum, mixer = best
    print(f"Stacked internal macro-F1={score:.4f}, stacked weight={mixer:.2f}, "
          f"thresholds={thresholds}, prefer_maximum={prefer_maximum}", flush=True)

    tune_combined = mixer * out_of_fold + (1 - mixer) * raw_tune
    tune_predictions = make_predictions(
        groups["tune"], unpack_scores(tune_combined, groups["tune"]),
        chats["tune"], thresholds, prefer_maximum,
    )
    print_metric("Stacked model on tune", chats["tune"], tune_predictions)
    if args.probability_dir:
        args.probability_dir.mkdir(parents=True, exist_ok=True)
        np.save(args.probability_dir / "tune.npy", tune_combined)
    model = train_meta(tuning, targets, weights)
    val_stacked = model.predict_proba(meta["val"][0])[:, 1]
    test_stacked = model.predict_proba(meta["test"][0])[:, 1]
    val_combined = mixer * val_stacked + (1 - mixer) * np.mean(raw_scores["val"], axis=0)
    val_predictions = make_predictions(
        groups["val"], unpack_scores(val_combined, groups["val"]),
        chats["val"], thresholds, prefer_maximum,
    )
    print_metric("Stacked model on val", chats["val"], val_predictions)
    if args.validation_output:
        write_predictions(args.validation_output, chats["val"], val_predictions)

    if args.include_val_in_final:
        val_features, val_targets, val_owners = meta["val"]
        val_chat_weights = np.asarray([1.8 if chat.vertical == "Services" else 1.0 for chat in chats["val"]])
        val_weights = val_chat_weights[val_owners] / np.sqrt(np.bincount(val_owners)[val_owners])
        final_model = train_meta(
            np.concatenate((tuning, val_features)),
            np.concatenate((targets, val_targets)),
            np.concatenate((weights, val_weights)),
        )
        test_stacked = final_model.predict_proba(meta["test"][0])[:, 1]
        combined_chats = chats["tune"] + chats["val"]
        combined_groups = groups["tune"] + groups["val"]
        combined_flat = np.concatenate((tune_combined, val_combined))
        _, thresholds, prefer_maximum = calibrate(
            combined_chats, combined_groups, unpack_scores(combined_flat, combined_groups),
        )
        print(f"Final calibration on train+val: thresholds={thresholds}, "
              f"prefer_maximum={prefer_maximum}", flush=True)

    test_combined = mixer * test_stacked + (1 - mixer) * np.mean(raw_scores["test"], axis=0)
    test_predictions = make_predictions(
        groups["test"], unpack_scores(test_combined, groups["test"]),
        chats["test"], thresholds, prefer_maximum,
    )
    write_predictions(args.output, chats["test"], test_predictions)
    if args.probability_dir:
        np.save(args.probability_dir / "val.npy", val_combined)
        np.save(args.probability_dir / "test.npy", test_combined)


if __name__ == "__main__":
    main()
