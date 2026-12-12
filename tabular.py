"""Fit a gradient-boosted model with separate features for the neighboring turns."""

import argparse
import re
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier

from solution import (
    NONE, VERTICALS, candidate_items, make_predictions, metric, print_metric,
    read_chats, tune_fold, write_predictions,
)


SIGNALS = {
    "offer": r"\b(?:забер\w*|возьм\w*|купл\w*|готов\w*|дава[йи]\w*|предлага\w*|"
             r"устро\w*|подойд\w*|смож\w*|отда[мт]\w*|могу|могли|беру|соглас\w*)\b",
    "budget": r"\b(?:бюджет\w*|максимум\w*|предел\w*|ра[сз]+читы\w*|планир\w*|"
              r"думал\w*|ближе\s+к|не\s+более|надеял\w*|хотел\w*)\b",
    "asks_price": r"\b(?:по\s+цене|какую\s+(?:цену|сумму)|какой\s+бюджет|"
                  r"сколько\s+(?:готов\w*|можете|предлага\w*|сто\w*)|на\s+какую\s+сумму)\b",
    "past_price": r"\b(?:покупал\w*|брал\w*|приобр[её]л\w*|наш[её]л\w*|был\w*\s+за|"
                  r"стоит|стоят|вид[еия]л\w*|прода[её]тся|в\s+объявлении|у\s+них)\b",
    "shipping": r"\b(?:доставк\w*|отправк\w*|пересыл\w*|комисси\w*|курьер\w*)\b",
    "trade": r"\b(?:скидк\w*|доплат\w*|обмен\w*|залог\w*|предоплат\w*|аванс\w*)\b",
    "details": r"\b(?:пробег\w*|градус\w*|размер\w*|вес\w*|квартал\w*|года?|"
               r"номера?|модел\w*|площад\w*|час(?:ов|а)?|дней|метр\w*|толщин\w*)\b",
    "rejection": r"\b(?:дорого|дороговато|дороже|нет|ниже|не\s+(?:устра\w*|подойд\w*|"
                 r"готов\w*|могу|интерес\w*|купи\w*))\b",
    "payment": r"\b(?:плачу|заплачу|оплат\w*|перевод\w*|наличк\w*|за\s+вс[её]|на\s+руки)\b",
    "approval": r"\b(?:соглас\w*|да|хорошо|договорил\w*|подходит|устра\w*|нормальн\w*)\b",
    "correction": r"\b(?:ошиб\w*|перепут\w*|неправиль\w*|точн\w*|имел\w*\s+в\s+виду|"
                  r"хотел\w*\s+сказать|не\s+так\s+написал\w*)\b",
    "sale_offer": r"\b(?:отдам|продаю|продать|выкуп\w*|сколько\s+края|моя\s+цена|"
                  r"готов\w*\s+отдать|хочу\s+получить|возьмите)\b",
    "service_budget": r"\b(?:бюджет\w*|улож\w*|располага\w*|потян\w*|могу\s+позволить|"
                      r"готов\w*\s+(?:заплатить|оплатить|потратить)|не\s+более|максимум\w*)\b",
    "option_choice": r"\b(?:вариант\w*|выбира\w*|пункт\w*|тариф\w*)\b",
    "competitor": r"\b(?:у\s+них|на\s+озон|на\s+авито|в\s+магазине|прода[её]тся|"
                  r"продают|покупал\w*|приобр[её]л\w*|отдают|предлагают|наш[её]л)\b",
}
SIGNALS = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in SIGNALS.items()}
LEFT_CUE = re.compile(r"(?:\bза|\bдо|\bпо|\bв|\bк|\bоколо|\bмакс(?:имум)?)\s*$", re.IGNORECASE)
RIGHT_CUE = re.compile(
    r"^\s*(?:%|лет\b|(?:год|года|году)\b|шт\b|км\b|мм\b|см\b|кг\b|минут\w*\b|"
    r"мес(?:яц\w*)?\b|недел\w*\b|дн(?:ей|я|ь)?\b|сутк\w*\b|"
    r"квадрат\w*\b|градус\w*\b|этаж\w*\b|куб\w*\b|час\w*\b|в\s+месяц\b)", re.IGNORECASE,
)
NUMBERISH = re.compile(r"\d")
DIRECT_REJECTION = re.compile(
    r"\b(?:не\s+(?:готов\w*|устра\w*|подход\w*|могу|хочу|интерес\w*)|дорого|дороговато)\b",
    re.IGNORECASE,
)
ENUMERATION = re.compile(r"(?:^|\n)\s*\d+[).:]|вариант\w*|тариф\w*", re.IGNORECASE)
CATEGORIES = ("vertical", "value_bucket", "form", "candidate_scale", "preposition_word")


def local_features(chat, item):
    message_index = item.reply
    _, text = chat.messages[message_index]
    left = text[:item.offset]
    right = text[item.offset + len(item.raw):]
    before = chat.messages[message_index - 1][1] if message_index else ""
    after = chat.messages[message_index + 1][1] if message_index + 1 < len(chat.messages) else ""
    earlier = chat.messages[max(0, message_index - 3):message_index]
    later = chat.messages[message_index + 1:message_index + 4]
    seller_before = " ".join(reply[-130:] for seller, reply in earlier if seller)
    seller_after = " ".join(reply[:130] for seller, reply in later if seller)
    regions = {
        "left": left[-80:], "right": right[:80], "message": text,
        "previous": before[-180:], "next": after[:180],
        "s_before": seller_before, "s_after": seller_after,
    }
    features = {key: value for key, value in item.features.items() if "." not in key}
    for region, content in regions.items():
        for name, regex in SIGNALS.items():
            features[f"{region}_{name}"] = int(bool(regex.search(content)))
    preposition = LEFT_CUE.search(left)
    features["preposition_word"] = preposition[0].strip().lower() if preposition else ""
    features["right_unit"] = int(bool(RIGHT_CUE.match(right)))
    features["prior_has_question"] = int("?" in before)
    features["next_has_question"] = int("?" in after)
    features["prior_number_count"] = len(NUMBERISH.findall(before))
    features["next_number_count"] = len(NUMBERISH.findall(after))
    features["last_reply"] = int(message_index == len(chat.messages) - 1)
    features["is_plausible_year"] = int(1900 <= item.amount <= 2035 and len(item.raw.strip()) == 4)
    features["is_annotation_placeholder"] = int(left.endswith("-#") and right.startswith(">"))
    features["occurrences_buyer"] = sum(
        candidate.count(item.raw) for seller, candidate in chat.messages if seller is False
    )
    features["occurrences_seller"] = sum(
        candidate.count(item.raw) for seller, candidate in chat.messages if seller is True
    )
    next_correction = bool(SIGNALS["correction"].search(after))
    features["superseded_by_correction"] = int(next_correction and item.raw not in after)
    features["confirmed_by_correction"] = int(next_correction and item.raw in after)
    features["direct_rejection"] = int(bool(DIRECT_REJECTION.search(right[:65])))
    features["rejected_before"] = int(bool(DIRECT_REJECTION.search(left[-35:])))
    features["seller_same_fragment"] = int(bool(item.raw and item.raw in seller_before))
    features["option_choice"] = int(
        item.features["standalone"] and item.amount < 100 and bool(ENUMERATION.search(before))
    )
    features["standalone_small_number"] = int(item.features["standalone"] and item.amount < 100)
    features["buyer_sale_context"] = int(
        chat.vertical == "Services" and bool(SIGNALS["sale_offer"].search(text))
    )
    features["next_buyer_message"] = int(
        message_index + 1 < len(chat.messages) and not chat.messages[message_index + 1][0]
    )
    return features


def records(chats, groups):
    return [local_features(chat, item)
            for chat, group in zip(chats, groups, strict=True) for item in group]


class BoostedPrices:
    def __init__(self, record_builder=records):
        self.record_builder = record_builder
        self.model = CatBoostClassifier(
            iterations=850, depth=6, learning_rate=0.075, l2_leaf_reg=6, thread_count=5,
            random_seed=17, allow_writing_files=False, verbose=200,
        )

    def fit(self, chats, groups):
        train = self.record_builder(chats, groups)
        self.columns = sorted(train[0])
        self.categorical = [self.columns.index(name) for name in CATEGORIES]
        labels, weights = [], []
        for chat, items in zip(chats, groups, strict=True):
            weight = 1.8 if chat.vertical == "Services" else 1.0
            labels.extend(int(chat.target != NONE and item.raw == chat.target) for item in items)
            weights.extend([weight / max(1, len(items)) ** 0.5] * len(items))
        self.model.fit(self.matrix(train), labels, cat_features=self.categorical, sample_weight=weights)

    def matrix(self, rows):
        return [[row[column] for column in self.columns] for row in rows]

    def scores(self, chats, groups):
        rows = self.record_builder(chats, groups)
        scores = self.model.predict_proba(self.matrix(rows))[:, 1]
        boundaries = np.cumsum([0, *(len(group) for group in groups)])
        return [scores[left:right] for left, right in zip(boundaries, boundaries[1:])]


def calibrate(chats, groups, scores):
    best = None
    for prefer_maximum in (False, True):
        candidates = []
        for threshold in np.linspace(0.10, 0.85, 31):
            universal = dict.fromkeys(VERTICALS, float(threshold))
            predictions = make_predictions(groups, scores, chats, universal, prefer_maximum)
            by_vertical, macro = metric(chats, predictions)
            candidates.append((threshold, by_vertical, macro))
        center = max(candidates, key=lambda row: row[2])[0]
        thresholds = {
            vertical: float(max(
                candidates, key=lambda row: row[1][vertical] - 0.12 * abs(row[0] - center),
            )[0])
            for vertical in VERTICALS
        }
        _, score = metric(chats, make_predictions(groups, scores, chats, thresholds, prefer_maximum))
        if best is None or score > best[0]:
            best = (score, thresholds, prefer_maximum)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--validation-output", type=Path)
    parser.add_argument("--probability-dir", type=Path)
    args = parser.parse_args()
    train = list(dict.fromkeys(read_chats(args.data_dir / "train.csv", labeled=True)))
    val = read_chats(args.data_dir / "val.csv", labeled=True)
    test = read_chats(args.data_dir / "test.csv", labeled=False)
    fit = [chat for chat in train if not tune_fold(chat.chat_id)]
    tune = [chat for chat in train if tune_fold(chat.chat_id)]
    fit_groups = [candidate_items(chat) for chat in fit]
    tune_groups = [candidate_items(chat) for chat in tune]
    val_groups = [candidate_items(chat) for chat in val]
    test_groups = [candidate_items(chat) for chat in test]

    print("Fitting gradient-boosted price classifier", flush=True)
    model = BoostedPrices()
    model.fit(fit, fit_groups)
    tune_scores = model.scores(tune, tune_groups)
    score, thresholds, prefer_maximum = calibrate(tune, tune_groups, tune_scores)
    print(f"Tuning macro-F1={score:.4f}, thresholds={thresholds}, prefer_maximum={prefer_maximum}", flush=True)
    for name, chats, groups, output in (
        ("tune", tune, tune_groups, None),
        ("val", val, val_groups, args.validation_output),
        ("test", test, test_groups, args.output),
    ):
        scores = tune_scores if name == "tune" else model.scores(chats, groups)
        predictions = make_predictions(groups, scores, chats, thresholds, prefer_maximum)
        if name != "test":
            print_metric(f"Boosted model on {name}", chats, predictions)
        if output:
            write_predictions(output, chats, predictions)
        if args.probability_dir:
            args.probability_dir.mkdir(exist_ok=True, parents=True)
            np.save(args.probability_dir / (name + ".npy"), np.concatenate(scores))


if __name__ == "__main__":
    main()
