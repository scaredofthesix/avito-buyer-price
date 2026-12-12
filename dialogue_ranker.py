"""Rank buyer price spans jointly, with one no-offer alternative per dialogue."""

import argparse
import bisect
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from solution import (
    NONE, VERTICALS, candidate_items, print_metric, read_chats, tune_fold, val_fold, write_predictions,
)


MODEL_ID = "sberbank-ai/ruElectra-medium"
NAMES = {"Goods": "товары", "Transport": "транспорт", "Realty": "недвижимость", "Services": "услуги"}
FEATURES = (
    "value", "original_value", "is_max", "distance_from_max", "num_digits", "length",
    "is_full", "is_base", "is_prefix", "ends_in_period", "is_words", "candidate_currency",
    "range_low", "range_high", "intent", "negative", "standalone", "buyer_reply_position",
    "ignored_unit", "suffix_present", "final_buyer_reply", "preposition", "negated",
)


@dataclass
class Example:
    windows: list
    positions: list
    features: list
    labels: list
    offers: list
    weight: float
    positive: bool


def dialogue_text(chat):
    parts = [NAMES[chat.vertical] + ".\n"]
    cursor = len(parts[0])
    offsets = []
    for seller, text in chat.messages:
        prefix = "Продавец: " if seller else "Покупатель: "
        offsets.append(cursor + len(prefix))
        line = prefix + text + "\n"
        parts.append(line)
        cursor += len(line)
    return "".join(parts), offsets


def encode(chat, tokenizer, limit):
    items = candidate_items(chat)
    weight = 2.5 if chat.vertical == "Services" else 1.0
    example = Example([], [], [], [], [], weight, chat.target != NONE)
    if not items:
        return example
    text, offsets = dialogue_text(chat)
    doc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False, verbose=False)
    starts = [left for left, _ in doc["offset_mapping"]]
    ends = [right for _, right in doc["offset_mapping"]]
    ids = doc["input_ids"]
    spans = []
    for index, item in enumerate(items):
        begin = offsets[item.reply] + item.offset
        left = min(bisect.bisect_right(ends, begin), len(ids) - 1)
        right = max(left, bisect.bisect_left(starts, begin + len(item.raw)) - 1)
        spans.append((left, right, index))
    # Nearby offers share the same context. Each candidate belongs to exactly one window.
    width = limit - 2
    sorted_spans = sorted(spans)
    cursor = 0
    positions = [None] * len(items)
    while cursor < len(sorted_spans):
        first = sorted_spans[cursor][0]
        end = cursor + 1
        covered = sorted_spans[cursor][1]
        while end < len(sorted_spans) and sorted_spans[end][1] - first < width - 60:
            covered = max(covered, sorted_spans[end][1])
            end += 1
        start = max(0, min((first + covered - width) // 2, len(ids) - width))
        start = min(start, first)
        chunk = ids[start:start + width]
        window_id = len(example.windows)
        example.windows.append([tokenizer.cls_token_id, *chunk, tokenizer.sep_token_id])
        for left, right, index in sorted_spans[cursor:end]:
            positions[index] = (window_id, left - start + 1, min(right - start, len(chunk) - 1) + 1)
        cursor = end
    example.positions = positions
    for item in items:
        example.offers.append(item.raw)
        example.labels.append(item.raw == chat.target and chat.target != NONE)
        example.features.append([item.features[k] for k in FEATURES] + [float(chat.vertical == v) for v in VERTICALS])
    return example


def pack(examples, pad, device):
    windows, positions, features, labels, owners = [], [], [], [], []
    for i, example in enumerate(examples):
        base = len(windows)
        windows.extend(example.windows)
        positions.extend((base + w, l, r) for w, l, r in example.positions)
        features.extend(example.features)
        labels.extend(example.labels)
        owners.extend([i] * len(example.labels))
    width = math.ceil(max(map(len, windows)) / 8) * 8
    tokens = np.full((len(windows), width), pad, dtype=np.int64)
    mask = np.zeros_like(tokens)
    for i, window in enumerate(windows):
        tokens[i, :len(window)] = window
        mask[i, :len(window)] = 1
    return tuple(torch.as_tensor(array, device=device) for array in (
        tokens, mask, np.array(positions, dtype=np.int64), np.array(features, dtype=np.float32),
        np.array(labels, dtype=bool), np.array(owners, dtype=np.int64),
    ))


def batches(data, token_budget, rng=None):
    indices = [i for i, example in enumerate(data) if example.windows]
    if rng:
        rng.shuffle(indices)
    all_batches = []
    for start in range(0, len(indices), 384):
        block = sorted(indices[start:start + 384], key=lambda i: max(map(len, data[i].windows)))
        batch, windows = [], 0
        for i in block:
            count = len(data[i].windows)
            longest = math.ceil(max(map(len, data[i].windows)) / 8) * 8
            if batch and ((windows + count) * longest > token_budget or len(batch) >= 48):
                all_batches.append(batch)
                batch, windows = [], 0
            batch.append(i)
            windows += count
        if batch:
            all_batches.append(batch)
    if rng:
        rng.shuffle(all_batches)
    return all_batches


class DialogueRanker(nn.Module):
    def __init__(self, encoder_name, trainable_layers=None):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_name, local_files_only=True)
        self.encoder.embeddings.requires_grad_(False)
        if trainable_layers is not None:
            for layer in self.encoder.encoder.layer[:-trainable_layers]:
                layer.requires_grad_(False)
        hidden = self.encoder.config.hidden_size
        self.scorer = nn.Sequential(
            nn.Linear(3 * hidden + len(FEATURES) + len(VERTICALS), 192),
            nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.1), nn.Linear(192, 1),
        )

    def forward(self, tokens, mask, positions, features):
        with torch.autocast(device_type=tokens.device.type, dtype=torch.bfloat16, enabled=tokens.is_cuda):
            hidden = self.encoder(input_ids=tokens, attention_mask=mask).last_hidden_state
            w, l, r = positions.unbind(dim=1)
            row = torch.cat((hidden[w, l], hidden[w, r], hidden[w, 0], features), dim=1)
            return self.scorer(row).squeeze(1).float()


def objective(logits, owners, labels, weights):
    # A repeated gold spelling may be grounded in any of its occurrences.
    floor = torch.zeros_like(weights)
    maximum = floor.scatter_reduce(0, owners, logits.detach(), reduce="amax")
    exp_logits = (logits - maximum[owners]).exp()
    null = (-maximum).exp()
    denom = null.scatter_add(0, owners, exp_logits)
    true_mass = floor.scatter_add(0, owners, exp_logits * labels)
    numerator = torch.where(true_mass > 0, true_mass, null)
    return ((denom.log() - numerator.clamp_min(1e-20).log()) * weights).sum() / weights.sum()


@torch.inference_mode()
def predict(model, data, tokenizer, device, budget):
    model.eval()
    out = [np.empty(0, dtype=np.float32) for _ in data]
    for indices in batches(data, budget):
        examples = [data[i] for i in indices]
        tokens, mask, positions, features, _, _ = pack(examples, tokenizer.pad_token_id, device)
        logits = model(tokens, mask, positions, features).cpu().numpy()
        cursor = 0
        for i, example in zip(indices, examples, strict=True):
            count = len(example.offers)
            out[i] = logits[cursor:cursor + count]
            cursor += count
    return out


def choices(data, logits):
    selected = []
    for example, scores in zip(data, logits, strict=True):
        masses = {}
        for raw, score in zip(example.offers, scores, strict=True):
            masses[raw] = masses.get(raw, 0.0) + math.exp(min(32.0, float(score)))
        if masses:
            raw = max(masses, key=masses.get)
            selected.append((raw, masses[raw] / (1.0 + sum(masses.values()))))
        else:
            selected.append((NONE, 0.0))
    return selected


def tune_thresholds(chats, selected):
    grid = np.arange(0.12, 0.81, 0.025)
    curves = {}
    for vertical in VERTICALS:
        sample = [(chat.target, guess, p) for chat, (guess, p) in zip(chats, selected, strict=True)
                  if chat.vertical == vertical]
        total = sum(gold != NONE for gold, _, _ in sample)
        curves[vertical] = np.asarray([
            2 * sum(gold == guess and gold != NONE and p >= t for gold, guess, p in sample)
            / max(1, total + sum(p >= t for _, _, p in sample)) for t in grid
        ])
    center = grid[np.mean(list(curves.values()), axis=0).argmax()]
    indices = {v: (curve - 0.08 * abs(grid - center)).argmax() for v, curve in curves.items()}
    return np.mean([curves[v][i] for v, i in indices.items()]), {v: float(grid[i]) for v, i in indices.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--encoder", default=MODEL_ID)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--export-epoch", type=int)
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--trainable-layers", type=int)
    parser.add_argument("--token-budget", type=int, default=3800)
    parser.add_argument("--include-val", action="store_true",
                        help="also fit on val.csv; validation scores become in-sample")
    parser.add_argument("--val-fold", type=int, choices=(0, 1),
                        help="fit on all of train.csv plus this half of val.csv (see cv.py)")
    args = parser.parse_args()
    if args.export_epoch is not None and not 1 <= args.export_epoch <= args.epochs:
        parser.error("--export-epoch must be between 1 and --epochs")
    if args.trainable_layers is not None and args.trainable_layers < 1:
        parser.error("--trainable-layers must be positive")
    if args.val_fold is not None and (args.include_val or args.export_epoch is None):
        parser.error("--val-fold needs --export-epoch and excludes --include-val")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.encoder, local_files_only=True, use_fast=True)
    train = list(dict.fromkeys(read_chats(args.data_dir / "train.csv", True)))
    chats = {
        "fit": [chat for chat in train if not tune_fold(chat.chat_id)],
        "tune": [chat for chat in train if tune_fold(chat.chat_id)],
        "val": read_chats(args.data_dir / "val.csv", True),
        "test": read_chats(args.data_dir / "test.csv", False),
    }
    data = {}
    for name, split in chats.items():
        data[name] = [encode(chat, tokenizer, args.length) for chat in split]
        print(f"{name}: {len(split)} dialogues, {sum(len(e.windows) for e in data[name])} windows", flush=True)
    usable = lambda e: e.windows and (not e.positive or any(e.labels))
    fit = [e for e in data["fit"] if usable(e)]
    if args.val_fold is not None:
        fit += [e for e in data["tune"] if usable(e)]
        fit += [e for chat, e in zip(chats["val"], data["val"]) if usable(e) and val_fold(chat.chat_id) == args.val_fold]
        print(f"fit with all train + val half {args.val_fold}: {len(fit)} dialogues", flush=True)
    if args.include_val:
        fit += [e for e in data["tune"] if e.windows and (not e.positive or any(e.labels))]
        fit += [e for e in data["val"] if e.windows and (not e.positive or any(e.labels))]
        print(f"fit with tune+val: {len(fit)} dialogues", flush=True)
    model = DialogueRanker(args.encoder, args.trainable_layers).to(device)
    opt = torch.optim.AdamW([
        {"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": 2.5e-5},
        {"params": model.scorer.parameters(), "lr": 3e-4},
    ], weight_decay=0.01)
    # Decay the learning rate over the epochs that are actually trained and exported.
    total_steps = len(batches(fit, args.token_budget)) * (args.export_epoch or args.epochs)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / 40) * max(0.10, 1 - i / total_steps),
    )
    best = -1.0
    for epoch in range(args.epochs):
        model.train()
        epoch_batches = batches(fit, args.token_budget, rng)
        for step, indices in enumerate(epoch_batches, 1):
            examples = [fit[i] for i in indices]
            tokens, mask, pos, features, labels, owners = pack(examples, tokenizer.pad_token_id, device)
            weights = torch.tensor([e.weight for e in examples], device=device)
            opt.zero_grad(set_to_none=True)
            loss = objective(model(tokens, mask, pos, features), owners, labels, weights)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            schedule.step()
            if step % 150 == 0:
                print(f"epoch {epoch + 1}: batch {step}/{len(epoch_batches)}", flush=True)
        evaluation_budget = min(6000, 2 * args.token_budget)
        if args.val_fold is not None:
            if epoch + 1 < args.export_epoch:
                continue
            # The tune part was trained on; save val and test and report the held-out half of val.
            held = [i for i, chat in enumerate(chats["val"]) if val_fold(chat.chat_id) != args.val_fold]
            for name in ("val", "test"):
                logits = predict(model, data[name], tokenizer, device, evaluation_budget)
                np.save(args.run_dir / f"{name}.npy", np.concatenate(logits))
                if name == "val":
                    selected = choices([data[name][i] for i in held], [logits[i] for i in held])
                    score, _ = tune_thresholds([chats[name][i] for i in held], selected)
                    print(f"held-out val half: macro-F1={score:.5f} (thresholds tuned on it)", flush=True)
            break
        raw = predict(model, data["tune"], tokenizer, device, evaluation_budget)
        score, thresholds = tune_thresholds(chats["tune"], choices(data["tune"], raw))
        print(f"epoch {epoch + 1}: internal macro-F1={score:.5f}", flush=True)
        if args.export_epoch is not None and epoch + 1 != args.export_epoch:
            continue
        if args.export_epoch is None and score <= best:
            continue
        best = score
        for name in ("tune", "val", "test"):
            logits = raw if name == "tune" else predict(model, data[name], tokenizer, device, evaluation_budget)
            np.save(args.run_dir / f"{name}.npy", np.concatenate(logits))
            selected = choices(data[name], logits)
            predictions = [guess if p >= thresholds[chat.vertical] else NONE
                           for chat, (guess, p) in zip(chats[name], selected, strict=True)]
            if name == "val":
                print_metric("Dialogue ranker on val", chats[name], predictions)
            if name != "tune":
                write_predictions(args.run_dir / ("answer.csv" if name == "test" else "val.csv"), chats[name], predictions)
        if args.export_epoch is not None:
            break


if __name__ == "__main__":
    main()
