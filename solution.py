"""Train, evaluate and export buyer-price predictions."""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from candidates import find_spans


NONE = "NONE"
VERTICALS = ("Goods", "Transport", "Realty", "Services")
INTENT = re.compile(
    r"\b(?:забер\w*|возьм\w*|беру|купл\w*|купить|готов\w*|предлага\w*|бюджет\w*|"
    r"макс(?:имум)?|могу|могли|устро\w*|соглас\w*|реально|отдад\w*|отда\w*|"
    r"уступ\w*|рассмотр\w*|плачу|заплачу|подойд\w*|сдела\w*|договор\w*|"
    r"потян\w*|смож\w*|улож\w*|выйдет|сниж\w*)\b", re.IGNORECASE,
)
NEGATIVE = re.compile(
    r"\b(?:доставк\w*|пересыл\w*|самовывоз\w*|комисси\w*|скидк\w*|"
    r"доплат\w*|обмен\w*|первоначальн\w*|аванс\w*|задат\w*|залог\w*|"
    r"дорого|торг\w*|процент\w*|вес\w*|дюйм\w*|пробег\w*)\b", re.IGNORECASE,
)
NEGATED = re.compile(r"\b(?:не\s+(?:готов\w*|устро\w*|устра\w*|могу|подойд\w*|купл\w*|возьм\w*)|дороговато|дороже)\b", re.IGNORECASE)
PREPOSITION = re.compile(r"\b(?:за|до|по|макс(?:имум)?|давай(?:те)?|только)\s*$", re.IGNORECASE)
WORD_TOKENS = re.compile(r"[а-яёa-z]+|\d+|[?!%₽]", re.IGNORECASE)
CLAUSE_BOUNDARY = re.compile(r"[!?\n;]|[.,](?!\d)")
MORE_AFTER = re.compile(r"^\s*(?:%|лет\b|(?:год|года|году)\b|шт\b|км\b|мм\b|см\b|кг\b|минут\w*\b)", re.IGNORECASE)
ONLY_PUNCTUATION = ".,!?:;…()—−–- \t\r\n"


@dataclass(frozen=True)
class Chat:
    chat_id: str
    vertical: str
    messages: tuple
    target: str = NONE


@dataclass
class Item:
    raw: str
    amount: float
    reply: int
    offset: int
    rule_score: float
    window: str
    features: dict


def read_chats(path, labeled):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = {"chat_id", "vertical", "payload"} | ({"target"} if labeled else set())
        if not columns.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: expected columns {sorted(columns)}")
        chats = [
            Chat(row["chat_id"], row["vertical"], tuple(
                (message["side"], message["text"] or "") for message in json.loads(row["payload"])
            ), row["target"] if labeled else NONE)
            for row in reader
        ]
    if any(not chat.chat_id or chat.vertical not in VERTICALS or not chat.target for chat in chats):
        raise ValueError(f"{path}: missing chat_id, invalid vertical or missing target")
    return chats


def near_words(text):
    return [re.sub(r"\d+", "0", match[0].lower()) for match in WORD_TOKENS.finditer(text)]


def add_tokens(features, name, tokens):
    for token in tokens:
        features[f"{name}.{token}"] = 1
    for left, right in zip(tokens, tokens[1:]):
        features[f"{name}.{left}_{right}"] = 1


def log_value(value):
    return min(math.log1p(value), 24) / 4


def local_clause(left, right):
    last_boundary = list(CLAUSE_BOUNDARY.finditer(left))
    right_boundary = CLAUSE_BOUNDARY.search(right)
    return (
        left[last_boundary[-1].end():] if last_boundary else left,
        right[:right_boundary.start()] if right_boundary else right,
    )


def candidate_items(chat):
    messages = chat.messages
    buyers = [(index, text, find_spans(text)) for index, (side, text) in enumerate(messages) if side is False]
    extracted = []
    current_seller = ""
    seller_history = {}
    for index, (side, text) in enumerate(messages):
        if side is True:
            current_seller = text
        else:
            seller_history[index] = current_seller
    values = [
        span.value for _, text, spans in buyers for span in spans
        if span.end == span.full_end and span.value > 0
        and not MORE_AFTER.match(text[span.full_end:])
    ]
    maximum = max(values, default=0)
    for buyer_index, (reply, text, spans) in enumerate(buyers):
        previous = messages[reply - 1][1] if reply else ""
        following = messages[reply + 1][1] if reply + 1 < len(messages) else ""
        seller = seller_history[reply]
        for span in spans:
            left = text[:span.start]
            right = text[span.end:]
            full_right = text[span.full_end:]
            before, after = local_clause(left, full_right)
            neighborhood = before[-70:] + " " + after[:70]
            raw = text[span.start:span.end]
            intent = bool(INTENT.search(neighborhood))
            negative = bool(NEGATIVE.search(neighborhood))
            negated = bool(NEGATED.search(neighborhood))
            prep = bool(PREPOSITION.search(before))
            standalone = not left.strip(ONLY_PUNCTUATION) and not full_right.strip(ONLY_PUNCTUATION)
            punctuation = raw.endswith(".")
            has_suffix = span.full_end > span.base_end
            ignored_unit = bool(MORE_AFTER.match(full_right))
            number_text = text[span.start:span.base_end]
            value = span.value
            if chat.vertical in ("Transport", "Realty") and not has_suffix and not span.words and 0 < value < 1_000:
                # Short figures are often thousands or millions when the unit is implicit.
                value *= 1_000_000 if value < 30 and maximum >= 1_000_000 else 1_000
            rule_score = (
                2 * prep + 2.2 * intent + 2.2 * standalone + 0.6 * (span.end == span.full_end)
                + bool(span.scale or span.currency) + 0.35 * span.range_high - 3.4 * span.range_low
                - 2.8 * negative - 4.0 * negated - 3.5 * ignored_unit
                - 0.8 * punctuation - 1.5 * (span.end < span.base_end)
                - 0.7 * span.words
            )
            window = re.sub(r"\d+", "0", left[-60:].lower() + " <price> " + right[:62].lower())
            form = re.sub(r"\d+", "0", raw.lower().replace("\u00a0", " ").replace("\u202f", " "))
            features = {
                "vertical": chat.vertical,
                "form": form if len(form) <= 32 else form[:32],
                "value": log_value(value),
                "value_bucket": str(int(log_value(max(value, 0)) * 3)),
                "original_value": log_value(span.value),
                "distance_from_max": log_value(maximum) - log_value(span.value),
                "is_max": float(span.value > 0 and span.value >= maximum),
                "left_chars": math.log1p(len(left)) / 3,
                "right_chars": math.log1p(len(right)) / 3,
                "length": len(raw) / 12,
                "num_digits": sum(char.isdigit() for char in number_text) / 5,
                "round_amount": float(span.value > 0 and span.value % 100 == 0),
                "candidate_scale": span.scale,
                "candidate_currency": float(span.currency),
                "suffix_present": float(has_suffix),
                "is_base": float(span.end == span.base_end),
                "is_full": float(span.end == span.full_end),
                "is_prefix": float(span.end < span.base_end),
                "is_words": float(span.words),
                "ends_in_period": float(punctuation),
                "followed_by_period": float(right.startswith(".")),
                "range_low": float(span.range_low),
                "range_high": float(span.range_high),
                "intent": float(intent),
                "negative": float(negative),
                "negated": float(negated),
                "preposition": float(prep),
                "standalone": float(standalone),
                "ignored_unit": float(ignored_unit),
                "question": float("?" in text),
                "seller_context": float(bool(seller)),
                "previous_is_seller": float(bool(reply and messages[reply - 1][0])),
                "following_is_seller": float(bool(reply + 1 < len(messages) and messages[reply + 1][0])),
                "previous_mentions_price": float(bool(re.search(r"\d", previous))),
                "seller_mentions_torg": float("торг" in seller.lower()),
                "final_buyer_reply": float(buyer_index == len(buyers) - 1),
                "buyer_reply_position": buyer_index / max(1, len(buyers) - 1),
                "reply_count": math.log1p(len(messages)),
                "price_count": math.log1p(len(values)),
                "rule_score": rule_score / 4,
            }
            add_tokens(features, "left", near_words(left[-90:])[-6:])
            add_tokens(features, "right", near_words(right[:90])[:6])
            add_tokens(features, "previous", near_words(previous[:90])[:7])
            add_tokens(features, "following", near_words(following[:90])[:7])
            extracted.append(Item(raw, value, reply, span.start, rule_score, window, features))
    return extracted


class PriceModel:
    def __init__(self):
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char", ngram_range=(2, 5), min_df=4, max_features=65_000, dtype=np.float32,
        )
        self.feature_vectorizer = DictVectorizer(dtype=np.float32)
        self.classifier = LogisticRegression(C=2.0, solver="liblinear", max_iter=160, random_state=17)

    def _matrix(self, items, fit=False):
        text = (item.window for item in items)
        features = (item.features for item in items)
        if fit:
            ngrams = self.char_vectorizer.fit_transform(text)
            structured = self.feature_vectorizer.fit_transform(features)
        else:
            ngrams = self.char_vectorizer.transform(text)
            structured = self.feature_vectorizer.transform(features)
        return hstack((ngrams, structured), format="csr")

    def fit(self, examples, groups):
        labels = [int(item.raw == chat.target and chat.target != NONE)
                  for chat, items in zip(examples, groups) for item in items]
        flat = [item for items in groups for item in items]
        self.classifier.fit(self._matrix(flat, fit=True), labels)

    def scores(self, groups):
        flat = [item for items in groups for item in items]
        if not flat:
            return [[] for _ in groups]
        scores = self.classifier.predict_proba(self._matrix(flat))[:, 1]
        result = []
        cursor = 0
        for items in groups:
            result.append(scores[cursor:cursor + len(items)])
            cursor += len(items)
        return result


def make_predictions(groups, scores, chats, thresholds, prefer_maximum):
    predictions = []
    for items, probabilities, chat in zip(groups, scores, chats):
        threshold = thresholds[chat.vertical]
        accepted = [(item, float(p)) for item, p in zip(items, probabilities) if p >= threshold]
        if not accepted:
            predictions.append(NONE)
            continue
        best, best_score = max(accepted, key=lambda pair: pair[1])
        if prefer_maximum:
            # Compare amounts only after keeping the best spelling of each occurrence.
            by_offset = {}
            for item, score in sorted(accepted, key=lambda pair: pair[1], reverse=True):
                by_offset.setdefault((item.reply, item.offset), (item, score))
            confident = [pair for pair in by_offset.values() if pair[1] >= 0.70 * best_score]
            best, _ = max(confident, key=lambda pair: (pair[0].amount, pair[1]))
        predictions.append(best.raw)
    return predictions


def rule_predictions(groups):
    predictions = []
    for items in groups:
        eligible = [item for item in items if item.rule_score >= 2.4]
        best_by_offset = {}
        for item in sorted(eligible, key=lambda item: item.rule_score, reverse=True):
            best_by_offset.setdefault((item.reply, item.offset), item)
        best = max(best_by_offset.values(), key=lambda item: (item.amount, item.rule_score), default=None)
        predictions.append(best.raw if best else NONE)
    return predictions


def metric(chats, predictions):
    if len(chats) != len(predictions):
        raise ValueError("Prediction count differs from chat count")
    counts = {vertical: Counter() for vertical in VERTICALS}
    for chat, prediction in zip(chats, predictions):
        tally = counts[chat.vertical]
        tally["P"] += prediction != NONE
        tally["T"] += chat.target != NONE
        tally["C"] += prediction == chat.target and prediction != NONE
    results = {}
    for vertical, tally in counts.items():
        denominator = tally["P"] + tally["T"]
        results[vertical] = 2 * tally["C"] / denominator if denominator else 0.0
    return results, sum(results.values()) / len(results)


def tune_decoder(chats, groups, scores):
    best = None
    for prefer_maximum in (False, True):
        for threshold in np.arange(0.20, 0.71, 0.05):
            thresholds = dict.fromkeys(VERTICALS, float(threshold))
            predictions = make_predictions(groups, scores, chats, thresholds, prefer_maximum)
            _, macro = metric(chats, predictions)
            if best is None or macro > best[0]:
                best = (macro, thresholds, prefer_maximum)
    return best


def candidate_recall(chats, groups):
    counts = Counter(chat.vertical for chat in chats if chat.target != NONE)
    found = Counter(chat.vertical for chat, items in zip(chats, groups)
                    if chat.target != NONE and any(item.raw == chat.target for item in items))
    return {vertical: (found[vertical], counts[vertical]) for vertical in VERTICALS}


def tune_fold(chat_id):
    return hashlib.blake2b(chat_id.encode("utf-8"), digest_size=2).digest()[0] % 5 == 0


def val_fold(chat_id):
    """Split val.csv into two halves; a model trained on half k predicts half 1 - k."""
    return hashlib.blake2b(chat_id.encode("utf-8"), digest_size=4).digest()[2] % 2


def unpack_scores(flat, groups):
    sizes = [len(items) for items in groups]
    offsets = np.cumsum([0, *sizes])
    if flat.shape != (offsets[-1],) or not np.isfinite(flat).all():
        raise ValueError("The score array does not match the extracted candidates")
    return [flat[left:right] for left, right in zip(offsets, offsets[1:])]


def print_metric(name, chats, predictions):
    scores, macro = metric(chats, predictions)
    print(f"{name}: macro-F1={macro:.4f} " + " ".join(
        f"{vertical}={score:.4f}" for vertical, score in scores.items()
    ), flush=True)


def write_predictions(path, chats, predictions):
    ids = [chat.chat_id for chat in chats]
    if len(ids) != len(set(ids)) or len(ids) != len(predictions) or not all(predictions):
        raise ValueError(f"{path}: missing values, duplicate chat IDs or invalid row count")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("chat_id", "target_price"))
            writer.writerows(zip(ids, predictions))
        with temporary.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            if next(reader) != ["chat_id", "target_price"] or list(map(tuple, reader)) != list(zip(ids, predictions)):
                raise ValueError(f"{path}: written CSV differs from predictions")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--validation-output", type=Path)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()

    train = list(dict.fromkeys(read_chats(args.data_dir / "train.csv", labeled=True)))
    val = read_chats(args.data_dir / "val.csv", labeled=True)
    train_ids = {chat.chat_id for chat in train}
    if train_ids.intersection(chat.chat_id for chat in val):
        raise ValueError("Training and validation chat IDs overlap")

    print("Extracting candidates", flush=True)
    train_groups = [candidate_items(chat) for chat in train]
    val_groups = [candidate_items(chat) for chat in val]
    print(f"Candidates with an exact validation match: {candidate_recall(val, val_groups)}", flush=True)
    rules = rule_predictions(val_groups)
    print_metric("Rules on val", val, rules)

    fit = [(chat, items) for chat, items in zip(train, train_groups) if not tune_fold(chat.chat_id)]
    tune = [(chat, items) for chat, items in zip(train, train_groups) if tune_fold(chat.chat_id)]
    fit_chats, fit_groups = zip(*fit)
    tune_chats, tune_groups = zip(*tune)
    model = PriceModel()
    print("Fitting model for decoder selection", flush=True)
    model.fit(fit_chats, fit_groups)
    result, thresholds, prefer_maximum = tune_decoder(tune_chats, tune_groups, model.scores(tune_groups))
    print(f"Decoder selection: macro-F1={result:.4f}, threshold={thresholds['Goods']:.2f}, "
          f"prefer_maximum={prefer_maximum}", flush=True)

    print("Fitting final model", flush=True)
    model = PriceModel()
    model.fit(train, train_groups)
    val_predictions = make_predictions(val_groups, model.scores(val_groups), val, thresholds, prefer_maximum)
    print_metric("Model on val", val, val_predictions)
    if args.validation_output:
        write_predictions(args.validation_output, val, val_predictions)
        write_predictions(args.validation_output.with_name("rules.csv"), val, rules)
    if args.evaluate_only:
        return

    test = read_chats(args.data_dir / "test.csv", labeled=False)
    if (train_ids | {chat.chat_id for chat in val}).intersection(chat.chat_id for chat in test):
        raise ValueError("Test chat IDs overlap with the labeled splits")
    test_groups = [candidate_items(chat) for chat in test]
    predictions = make_predictions(test_groups, model.scores(test_groups), test, thresholds, prefer_maximum)
    write_predictions(args.output, test, predictions)
    print(f"Wrote {len(test)} rows to {args.output}", flush=True)


if __name__ == "__main__":
    main()
