"""Blend model scores, tune on out-of-sample val and export answer.csv.

Every neural model is trained twice: on train + val half 0 and on train + val half 1
(see `--val-fold` in llm_scorer.py and dialogue_ranker.py). Each val dialogue is scored by
the run that did not see it, so the whole val is out of sample, and test scores are the
average of both runs. The stacked scores come from models fitted on train only.

Weights and per-vertical thresholds are tuned on val, which matches the test distribution
better than a holdout of train. The honest estimate tunes on one half of val and scores the
other half, then swaps the halves; this is repeated for 10 random stratified halves.
"""

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import softmax

from solution import (
    NONE, VERTICALS, candidate_items, read_chats, unpack_scores, val_fold, write_predictions,
)

GRID = np.round(np.arange(0.10, 0.91, 0.025), 3)


def dialogue_probabilities(groups, logits):
    """Per-item probabilities from logits relative to the NONE alternative."""
    return [softmax(np.r_[np.asarray(row, dtype=np.float64), 0.0])[:-1] if len(row) else np.empty(0)
            for row in unpack_scores(logits, groups)]


def load_run(groups, run, name):
    """A run is a directory or several directories joined by '+', averaged as one model."""
    members = [dialogue_probabilities(groups, np.load(Path(part) / f"{name}.npy")) for part in run.split("+")]
    return [np.mean(rows, axis=0) for rows in zip(*members)]


def load_model(groups, spec, name):
    """`spec` is one run, or two runs `fold0,fold1` trained with --val-fold 0 and 1."""
    runs = spec.split(",")
    per_run = [load_run(groups, run, name) for run in runs]
    if len(runs) == 1:
        return per_run[0], None
    if len(runs) != 2:
        raise ValueError(f"expected one run or two fold runs: {spec}")
    return per_run, runs


def model_scores(chats, groups, spec, name):
    probabilities, runs = load_model(groups, spec, name)
    if runs is None:
        return probabilities
    if name == "test":
        return [np.mean(rows, axis=0) for rows in zip(*probabilities)]
    # On val, take each dialogue from the run that did not train on its half.
    return [probabilities[1 - val_fold(chat.chat_id)][i] for i, chat in enumerate(chats)]


def pooled_mentions(items, stacked, contextual, weight):
    """Pool support for an exact fragment before deciding whether to return it."""
    if not items:
        return contextual
    by_fragment = {}
    by_position = {}
    for index, item in enumerate(items):
        by_fragment.setdefault(item.raw, []).append(index)
        by_position.setdefault((item.reply, item.offset), set()).add(item.raw)

    occurrence_scores = (1 - weight) * stacked + weight * contextual
    scores = {}
    for raw, indices in by_fragment.items():
        evidence = contextual[indices]
        # A partial sum gives repeated mentions support without treating them as independent votes.
        scores[raw] = (1 - weight) * stacked[indices].max() + weight * (evidence.max() + evidence.sum()) / 2
    best = max(scores, key=scores.get)
    index = max(by_fragment[best], key=lambda i: occurrence_scores[i])
    item = items[index]
    alternatives = by_position[item.reply, item.offset] - {best}
    out = np.zeros(len(items))
    out[index] = scores[best] + 0.3 * sum(scores[raw] for raw in sorted(alternatives))
    return out


def blend(groups, stacked, neural, weights, pool):
    """weights[0] is the stacked share; the rest are shares of the neural models."""
    out = []
    share = sum(weights[1:])
    for index, items in enumerate(groups):
        if not items:
            out.append(np.empty(0))
            continue
        if share > 0:
            contextual = sum(w * model[index] for w, model in zip(weights[1:], neural)) / share
        else:
            contextual = stacked[index]  # stacked scores only, e.g. without neural models
        if pool:
            out.append(pooled_mentions(items, stacked[index], contextual, share))
        else:
            out.append(weights[0] * stacked[index] + share * contextual)
    return out


def counts(chats, predictions):
    tally = {vertical: Counter() for vertical in VERTICALS}
    for chat, prediction in zip(chats, predictions):
        tally[chat.vertical]["P"] += prediction != NONE
        tally[chat.vertical]["T"] += chat.target != NONE
        tally[chat.vertical]["C"] += prediction != NONE and prediction == chat.target
    return tally


def f1(tally):
    return 2 * tally["C"] / max(1, tally["P"] + tally["T"])


def macro(tally):
    return float(np.mean([f1(tally[vertical]) for vertical in VERTICALS]))


def best_from_scores(chats, groups, scores):
    """Return the best answer and its score for every dialogue (before thresholds)."""
    out = []
    for items, row in zip(groups, scores):
        if not items or not len(row):
            out.append((NONE, 0.0))
            continue
        i = int(np.argmax(row))
        out.append((items[i].raw, float(row[i])))
    return out


def tune_thresholds(chats, best, indices, smooth=True):
    thresholds = {}
    for vertical in VERTICALS:
        sample = [i for i in indices if chats[i].vertical == vertical]
        total = sum(chats[i].target != NONE for i in sample)
        curve = []
        for threshold in GRID:
            predicted = correct = 0
            for i in sample:
                raw, p = best[i]
                if raw != NONE and p >= threshold:
                    predicted += 1
                    correct += raw == chats[i].target
            curve.append(2 * correct / max(1, predicted + total))
        curve = np.asarray(curve)
        if smooth:
            # Prefer the middle of a plateau over a lucky single point.
            curve = np.convolve(np.r_[curve[0], curve[0], curve, curve[-1], curve[-1]], np.ones(5) / 5, "valid")
        thresholds[vertical] = float(GRID[curve.argmax()])
    return thresholds


def apply(chats, best, thresholds):
    return [raw if raw != NONE and p >= thresholds[chat.vertical] else NONE
            for chat, (raw, p) in zip(chats, best)]


def random_halves(chats, repeats, seed=0):
    """Random halves of val, stratified by vertical and by having a price."""
    rng = np.random.default_rng(seed)
    strata = {}
    for i, chat in enumerate(chats):
        strata.setdefault((chat.vertical, chat.target != NONE), []).append(i)
    for _ in range(repeats):
        first = set()
        for members in strata.values():
            order = rng.permutation(members)
            first.update(order[:len(order) // 2].tolist())
        yield sorted(first), [i for i in range(len(chats)) if i not in first]


def half_split_estimate(chats, best, post=None, repeats=10):
    """Tune thresholds on one half of val, score the other half, swap; repeated random halves.

    Returns counts summed over all repeats, so F1 is computed on pooled counts.
    """
    total = {vertical: Counter() for vertical in VERTICALS}
    for half_a, half_b in random_halves(chats, repeats):
        for tune, held in ((half_a, half_b), (half_b, half_a)):
            thresholds = tune_thresholds(chats, best, tune)
            predictions = apply([chats[i] for i in held], [best[i] for i in held], thresholds)
            if post:
                predictions = post(held, predictions)
            for vertical, tally in counts([chats[i] for i in held], predictions).items():
                total[vertical].update(tally)
    return total


def spelling_fix(spelling, chats, groups, original, selected):
    """Re-pick the exact spelling among variants at the chosen position (spelling.py)."""
    def post(indices, predictions):
        return spelling.predict(
            [chats[i] for i in indices], [groups[i] for i in indices], predictions,
            [original[i] for i in indices], [selected[i] for i in indices],
        )
    return post


def report(label, tally):
    print(f"{label}: macro-F1={macro(tally):.4f} " + " ".join(
        f"{vertical}={f1(tally[vertical]):.4f}" for vertical in VERTICALS), flush=True)


def weight_grid(models, step):
    """Weight vectors (stack, model1, ...) on a simplex with the given step."""
    count = len(models) + 1
    values = np.round(np.arange(0, 1 + 1e-9, step), 3)
    return [tuple(map(float, combo)) for combo in itertools.product(values, repeat=count) if abs(sum(combo) - 1) < 1e-6]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--stack-scores", type=Path, required=True)
    parser.add_argument("--model", action="append", default=[],
                        help="name=dir or name=dir0,dir1 (runs trained with --val-fold 0 and 1)")
    parser.add_argument("--weights", help="fixed weights, e.g. 0.3,0.35,0.35 (stack first)")
    parser.add_argument("--weight-step", type=float, default=0.1)
    parser.add_argument("--pool-mentions", action="store_true")
    parser.add_argument("--correct-spelling", action="store_true",
                        help="choose the exact spelling with a classifier fitted on train.csv")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report", type=Path, help="JSON with the chosen weights, thresholds and scores")
    parser.add_argument("--errors", type=Path, help="CSV with every val dialogue the final blend gets wrong")
    args = parser.parse_args()

    val = read_chats(args.data_dir / "val.csv", True)
    val_groups = [candidate_items(chat) for chat in val]
    names = [spec.split("=", 1)[0] for spec in args.model]
    specs = [spec.split("=", 1)[1] for spec in args.model]
    stacked = unpack_scores(np.load(args.stack_scores / "val.npy"), val_groups)
    neural = [model_scores(val, val_groups, spec, "val") for spec in specs]

    every = list(range(len(val)))
    for name, model in zip(["stack", *names], [stacked, *neural]):
        best = best_from_scores(val, val_groups, model)
        report(f"{name:>12} | tuned on all val", counts(val, apply(val, best, tune_thresholds(val, best, every))))
        report(f"{name:>12} | half-split", half_split_estimate(val, best))

    candidates = ([tuple(map(float, args.weights.split(",")))] if args.weights
                  else weight_grid(names, args.weight_step) if names else [(1.0,)])
    results = []
    for weights in candidates:
        if len(weights) != len(names) + 1:
            parser.error("--weights needs one value for the stack and one per model")
        scores = blend(val_groups, stacked, neural, weights, args.pool_mentions)
        best = best_from_scores(val, val_groups, scores)
        results.append((macro(half_split_estimate(val, best)), weights, best))
    results.sort(key=lambda row: row[0], reverse=True)
    for score, weights, _ in results[:5]:
        print(f"weights={weights} half-split macro-F1={score:.4f}")
    score, weights, best = results[0]
    thresholds = tune_thresholds(val, best, every)
    final = apply(val, best, thresholds)
    report("Chosen blend | tuned on all val (optimistic)", counts(val, final))
    report("Chosen blend | half-split (honest)", half_split_estimate(val, best))
    spelling = None
    if args.correct_spelling:
        from spelling import SpellingModel
        spelling = SpellingModel()
        spelling.fit(list(dict.fromkeys(read_chats(args.data_dir / "train.csv", True))))
        post = spelling_fix(spelling, val, val_groups,
                            blend(val_groups, stacked, neural, weights, False),
                            blend(val_groups, stacked, neural, weights, args.pool_mentions))
        honest = half_split_estimate(val, best, post)
        report("  + spelling | half-split (honest)", honest)
        score = macro(honest)
        final = post(every, final)
    print(f"weights={weights} thresholds={thresholds}", flush=True)

    if args.errors:
        import csv
        args.errors.parent.mkdir(parents=True, exist_ok=True)
        with args.errors.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("chat_id", "vertical", "target", "prediction", "score", "kind"))
            for chat, prediction, (_, p) in zip(val, final, best):
                if prediction == chat.target:
                    continue
                kind = ("extra" if chat.target == NONE else "missed" if prediction == NONE else "wrong")
                writer.writerow((chat.chat_id, chat.vertical, chat.target, prediction, f"{p:.3f}", kind))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({
            "models": dict(zip(names, specs)), "weights": weights, "thresholds": thresholds,
            "pool_mentions": args.pool_mentions, "correct_spelling": args.correct_spelling, "half_split_macro_f1": score,
        }, ensure_ascii=False, indent=1), encoding="utf-8")
    if args.output:
        test = read_chats(args.data_dir / "test.csv", False)
        test_groups = [candidate_items(chat) for chat in test]
        test_stacked = unpack_scores(np.load(args.stack_scores / "test.npy"), test_groups)
        test_neural = [model_scores(test, test_groups, spec, "test") for spec in specs]
        selected = blend(test_groups, test_stacked, test_neural, weights, args.pool_mentions)
        predictions = apply(test, best_from_scores(test, test_groups, selected), thresholds)
        if spelling is not None:
            original = blend(test_groups, test_stacked, test_neural, weights, False)
            predictions = spelling_fix(spelling, test, test_groups, original, selected)(list(range(len(test))), predictions)
        write_predictions(args.output, test, predictions)
        print(f"Wrote {args.output}: {sum(p != NONE for p in predictions)} prices out of {len(test)}")


if __name__ == "__main__":
    main()
