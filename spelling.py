"""Choose the exact spelling after an offer has been accepted."""

import re
from collections import defaultdict

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from solution import NONE, candidate_items, near_words


NUMBER = re.compile(r"\d+")
FORM_FEATURES = (
    "is_base", "is_full", "is_prefix", "suffix_present", "ends_in_period", "is_words",
    "candidate_currency", "range_low", "range_high", "followed_by_period", "standalone",
    "preposition", "num_digits", "length", "value", "original_value",
)


def locations(items):
    indices = defaultdict(list)
    for i, item in enumerate(items):
        indices[item.reply, item.offset].append(i)
    return indices


def spelling_features(chat, group):
    longest = max(len(item.raw) for item in group)
    forms = " ".join(
        NUMBER.sub("0", item.raw.lower()) for item in sorted(group, key=lambda x: len(x.raw))
    )
    for item in group:
        _, message = chat.messages[item.reply]
        left = message[:item.offset]
        right = message[item.offset + len(item.raw):]
        form = NUMBER.sub("0", item.raw.lower())
        features = {key: item.features[key] for key in FORM_FEATURES}
        features.update({
            "vertical": chat.vertical,
            "is_longest": len(item.raw) == longest,
            "delta_length": longest - len(item.raw),
            "form": form,
            "possible_forms": forms + " => " + form,
            "vertical_form": chat.vertical + " " + form,
            "right_char": right[:1],
            "leading_char": left[-1:],
            "near_start": len(left.strip()) < 4,
            "near_end": len(right.strip()) < 4,
        })
        for side, tokens in (("l", near_words(left[-50:])[-4:]), ("r", near_words(right[:50])[:4])):
            for token in tokens:
                features[f"{side}:{token}"] = 1
                features[f"{side}:{token} {form}"] = 1
        yield features


class SpellingModel:
    def __init__(self):
        self.vectorizer = DictVectorizer(dtype=np.float32)
        self.classifier = LogisticRegression(C=0.8, max_iter=250)

    def fit(self, chats):
        samples, labels, weights = [], [], []
        for chat in chats:
            if chat.target == NONE:
                continue
            items = candidate_items(chat)
            for indices in locations(items).values():
                if len(indices) < 2:
                    continue
                variants = [items[i] for i in indices]
                matches = [item.raw == chat.target for item in variants]
                if not any(matches):
                    continue
                samples.extend(spelling_features(chat, variants))
                labels.extend(matches)
                weights.extend([1 / np.sqrt(len(indices))] * len(indices))
        if not samples:
            return False
        features = self.vectorizer.fit_transform(samples)
        self.classifier.fit(features, labels, sample_weight=weights)
        return True

    def predict(self, chats, groups, decisions, original_scores, selected_scores):
        samples, accepted = [], []
        for i, (chat, items, decision, scores, selection) in enumerate(
            zip(chats, groups, decisions, original_scores, selected_scores, strict=True)
        ):
            if decision == NONE:
                continue
            item = items[int(selection.argmax())]
            indices = locations(items)[item.reply, item.offset]
            if len(indices) < 2:
                continue
            variants = [items[j] for j in indices]
            start = len(samples)
            samples.extend(spelling_features(chat, variants))
            prior = scores[indices] / scores[indices].sum()
            accepted.append((i, variants, prior, slice(start, len(samples))))
        if not samples:
            return decisions
        likelihoods = self.classifier.predict_proba(self.vectorizer.transform(samples))[:, 1]
        output = list(decisions)
        for i, variants, prior, rows in accepted:
            ratings = likelihoods[rows]
            blended = 0.75 * prior + 0.25 * ratings / ratings.sum()
            output[i] = variants[int(blended.argmax())].raw
        return output
