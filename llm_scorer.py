"""Fine-tune a causal LLM with LoRA to answer with the exact price, then score every candidate.

The model is trained to write the target fragment (or NONE) after the dialogue. At inference
we do not sample: for each distinct candidate string and for NONE we compute
log P(answer + end-of-turn | prompt). The result is a per-dialogue distribution over the same
candidates as the other models, saved as per-item logits relative to NONE (NONE = 0).
"""

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from solution import NONE, VERTICALS, candidate_items, metric, print_metric, read_chats, val_fold, write_predictions


NAMES = {"Goods": "товары", "Transport": "транспорт", "Realty": "недвижимость", "Services": "услуги"}
SYSTEM = (
    "Ты читаешь переписку покупателя и продавца на Авито. Найди максимальную цену, за которую "
    "покупатель готов купить: его прямое предложение, бюджет или сумму, которую он назвал "
    "приемлемой. Для диапазона бери верхнюю границу. Цены продавца, скидку, доставку и доплату "
    "при обмене не учитывай. Ответь фрагментом из реплики покупателя ровно так, как он написан, "
    "или NONE, если такой цены нет."
)
LONG_MESSAGE = 600
AROUND = 200


def clip_message(text, offsets):
    """Shorten a long message, keeping every candidate with some context around it."""
    if len(text) <= LONG_MESSAGE:
        return text
    if not offsets:
        return text[:250].rstrip() + " …"
    windows = []
    for start, end in sorted(offsets):
        left, right = max(0, start - AROUND), min(len(text), end + AROUND)
        if windows and left <= windows[-1][1]:
            windows[-1][1] = max(windows[-1][1], right)
        else:
            windows.append([left, right])
    parts = [text[left:right] for left, right in windows]
    prefix = "… " if windows[0][0] > 0 else ""
    suffix = " …" if windows[-1][1] < len(text) else ""
    return prefix + " … ".join(parts) + suffix


def dialogue_lines(chat, items):
    """One rendered line per message, collapsing runs of identical attachments."""
    offsets = {}
    for item in items:
        offsets.setdefault(item.reply, []).append((item.offset, item.offset + len(item.raw)))
    lines, important = [], []
    previous = None
    for index, (seller, text) in enumerate(chat.messages):
        text = text.strip()
        if previous and previous[0] == seller and previous[1] == text and index not in offsets:
            lines[-1][1] += 1
            continue
        lines.append([("Продавец: " if seller else "Покупатель: ") + clip_message(text, offsets.get(index, [])), 1])
        important.append(index in offsets)
        previous = (seller, text)
    rendered = [line if count == 1 else f"{line} (×{count})" for line, count in lines]
    return rendered, important


def fit_lines(lines, important, lengths, budget):
    """Drop the messages farthest from any candidate until the dialogue fits the budget."""
    if sum(lengths) <= budget:
        return lines
    keys = [i for i, flag in enumerate(important) if flag]
    distance = [min((abs(i - k) for k in keys), default=len(lines) - i) for i in range(len(lines))]
    keep = set(range(len(lines)))
    total = sum(lengths)
    for i in sorted(range(len(lines)), key=lambda i: (-distance[i], i)):
        if total <= budget or distance[i] == 0:
            break
        keep.discard(i)
        total -= lengths[i]
    out = []
    for i, line in enumerate(lines):
        if i in keep:
            out.append(line)
        elif not out or out[-1] != "…":
            out.append("…")
    return out


class Prompter:
    def __init__(self, tokenizer, max_length):
        self.tokenizer = tokenizer
        self.max_length = max_length
        probe = tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "<<DIALOGUE>>"}],
            tokenize=False, add_generation_prompt=True, **self._template_options(tokenizer),
        )
        self.head, self.tail = probe.split("<<DIALOGUE>>")
        end = "<|im_end|>"
        self.end_ids = tokenizer(end, add_special_tokens=False)["input_ids"] if end in tokenizer.get_vocab() else [tokenizer.eos_token_id]
        self.overhead = len(tokenizer(self.head + self.tail, add_special_tokens=False)["input_ids"]) + 32

    @staticmethod
    def _template_options(tokenizer):
        template = getattr(tokenizer, "chat_template", "") or ""
        return {"enable_thinking": False} if "enable_thinking" in template else {}

    def prompt_ids(self, chat, items):
        lines, important = dialogue_lines(chat, items)
        header = f"Категория: {NAMES[chat.vertical]}"
        lengths = [len(ids) + 1 for ids in self.tokenizer(lines, add_special_tokens=False)["input_ids"]]
        budget = self.max_length - self.overhead
        lines = fit_lines(lines, important, lengths, budget)
        text = self.head + header + "\n\n" + "\n".join(lines) + self.tail
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) > self.max_length - 24:
            # Still too long: keep the system prompt and the end of the dialogue.
            head = self.tokenizer(self.head + header + "\n\n…", add_special_tokens=False)["input_ids"]
            ids = head + ids[len(ids) - (self.max_length - 24 - len(head)):]
        return ids

    def answer_ids(self, answer):
        return self.tokenizer(answer, add_special_tokens=False)["input_ids"] + self.end_ids


def load_model(args, train):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else (torch.float16 if cuda else torch.float32)
    # Hub kernels (liger) need triton, which is not available on Windows; plain PyTorch is enough here.
    options = {"dtype": dtype, "use_kernels": False}
    if args.load_4bit:
        from transformers import BitsAndBytesConfig
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        options["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(args.model, **options)
    if not args.load_4bit and cuda:
        model.to("cuda")
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=train)
    elif train:
        if args.load_4bit:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        model = get_peft_model(model, LoraConfig(
            r=args.lora_rank, lora_alpha=2 * args.lora_rank, lora_dropout=0.05, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ))
    if train:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        model.config.use_cache = False
    return model, tokenizer


def training_examples(chats, prompter, rng):
    examples = []
    for chat in chats:
        items = candidate_items(chat)
        buyer = [text for seller, text in chat.messages if seller is False]
        if chat.target != NONE and not any(chat.target in text for text in buyer):
            continue  # the label cannot be copied from the buyer's messages
        if not items and chat.target == NONE:
            continue  # nothing to choose from: such dialogues are answered NONE without the model
        prompt = prompter.prompt_ids(chat, items)
        answer = prompter.answer_ids(chat.target)
        examples.append((prompt + answer, len(prompt), chat.vertical))
    rng.shuffle(examples)
    return examples


def micro_batches(examples, token_budget, rng):
    order = sorted(range(len(examples)), key=lambda i: len(examples[i][0]))
    batches, batch, longest = [], [], 0
    for i in order:
        length = len(examples[i][0])
        if batch and max(longest, length) * (len(batch) + 1) > token_budget:
            batches.append(batch)
            batch, longest = [], 0
        batch.append(i)
        longest = max(longest, length)
    if batch:
        batches.append(batch)
    rng.shuffle(batches)
    return batches


def train(model, tokenizer, examples, args, checkpoint):
    device = next(model.parameters()).device
    rng = random.Random(args.seed)
    batches = micro_batches(examples, args.token_budget, rng)
    accumulate = max(1, round(args.batch_examples / (len(examples) / len(batches))))
    steps = math.ceil(len(batches) * args.epochs / accumulate)
    if args.max_steps:
        steps = min(steps, args.max_steps)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    warmup = max(1, int(0.03 * steps))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))),
    )
    print(f"{len(examples)} examples, {len(batches)} micro-batches, accumulate {accumulate}, {steps} steps", flush=True)
    model.train()
    step, running, started, skipped = 0, [], time.time(), 0
    resume = load_checkpoint(model, optimizer, schedule, checkpoint)
    if resume:
        step = resume["step"]
        print(f"resuming from step {step}/{steps} saved in {checkpoint}", flush=True)
    first_step = step
    for epoch in range(math.ceil(args.epochs)):
        if epoch:
            # Recreated every epoch from the same generator, so a resumed run sees the same order.
            batches = micro_batches(examples, args.token_budget, rng)
        limit = len(batches) if epoch + 1 <= args.epochs else int(len(batches) * (args.epochs - epoch))
        for index, batch in enumerate(batches[:limit]):
            if resume and (epoch, index) <= (resume["epoch"], resume["index"]):
                continue
            width = max(len(examples[i][0]) for i in batch)
            tokens = torch.full((len(batch), width), tokenizer.pad_token_id, dtype=torch.long)
            labels = torch.full((len(batch), width), -100, dtype=torch.long)
            mask = torch.zeros((len(batch), width), dtype=torch.long)
            for row, i in enumerate(batch):
                ids, prompt_length, _ = examples[i]
                tokens[row, :len(ids)] = torch.tensor(ids)
                labels[row, prompt_length:len(ids)] = torch.tensor(ids[prompt_length:])
                mask[row, :len(ids)] = 1
            try:
                loss = answer_loss(model, tokens.to(device), mask.to(device), labels.to(device))
                (loss / accumulate).backward()
                running.append(loss.item())
            except torch.cuda.OutOfMemoryError:
                # A rare very long batch should not end a run of several hours.
                loss = None
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                skipped += 1
                print(f"out of memory on a batch of {len(batch)}x{width} tokens, skipped ({skipped} so far); "
                      "lower --token-budget if this repeats", flush=True)
                if skipped > 50:
                    raise
            if (index + 1) % accumulate == 0 or index + 1 == limit:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                schedule.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 25 == 0 or step == steps:
                    elapsed = time.time() - started
                    done = max(1, step - first_step)
                    loss_text = f"{np.mean(running[-200:]):.4f}" if running else "n/a"
                    print(f"step {step}/{steps} loss={loss_text} "
                          f"elapsed={elapsed / 60:.1f}m eta={elapsed / done * (steps - step) / 60:.1f}m", flush=True)
                if step % args.save_every == 0 and step < steps:
                    save_checkpoint(model, optimizer, schedule, checkpoint,
                                    {"step": step, "epoch": epoch, "index": index})
                if step >= steps:
                    return


def save_checkpoint(model, optimizer, schedule, directory, position):
    """Adapter, optimizer and position in the data, written so that a crash mid-save loses nothing."""
    temporary = directory.with_name(directory.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    model.save_pretrained(temporary)
    torch.save({"optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(), **position},
               temporary / "state.pt")
    if directory.exists():
        shutil.rmtree(directory)
    temporary.rename(directory)


def load_checkpoint(model, optimizer, schedule, directory):
    if not (directory / "state.pt").exists():
        return None
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    set_peft_model_state_dict(model, load_file(directory / "adapter_model.safetensors"))
    state = torch.load(directory / "state.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    schedule.load_state_dict(state["schedule"])
    return state


def answer_loss(model, tokens, mask, labels):
    """Cross-entropy on the answer tokens only, without full-vocabulary logits for the prompt."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = base.model(input_ids=tokens, attention_mask=mask).last_hidden_state
    rows, columns = (labels[:, 1:] != -100).nonzero(as_tuple=True)
    logits = base.lm_head(hidden[rows, columns]).float()
    return torch.nn.functional.cross_entropy(logits, labels[rows, columns + 1])


def _out_of_memory(error):
    return isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower()


@torch.inference_mode()
def score_chat(model, prompter, chat, items, chunk):
    """Return log P(option) for each distinct candidate string and for NONE."""
    options = [NONE, *dict.fromkeys(item.raw for item in items)]
    device = next(model.parameters()).device
    prompt = torch.tensor([prompter.prompt_ids(chat, items)], device=device)
    head = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
    first = head.logits[0, -1].float().log_softmax(-1)
    scores = {}
    pending = [options[start:start + chunk] for start in range(0, len(options), chunk)]
    while pending:
        part = pending.pop()
        try:
            scores.update(_score_options(model, prompter, head.past_key_values, first, prompt.shape[1], part, device))
        except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
            # Long dialogues with many candidates: retry in smaller groups instead of failing the run.
            if not _out_of_memory(error) or len(part) == 1:
                raise
            torch.cuda.empty_cache()
            middle = len(part) // 2
            pending += [part[:middle], part[middle:]]
    return scores


def _score_options(model, prompter, past, first, prompt_length, part, device):
    answers = [prompter.answer_ids(option) for option in part]
    width = max(map(len, answers))
    tokens = torch.full((len(part), width), prompter.tokenizer.pad_token_id, dtype=torch.long, device=device)
    for row, ids in enumerate(answers):
        tokens[row, :len(ids)] = torch.tensor(ids, device=device)
    cache = _copy_cache(past, len(part))
    # Right padding never affects earlier positions under causal attention.
    mask = torch.ones((len(part), prompt_length + width), dtype=torch.long, device=device)
    out = model(input_ids=tokens, attention_mask=mask, past_key_values=cache, use_cache=True)
    logprobs = out.logits.float().log_softmax(-1)
    scores = {}
    for row, (option, ids) in enumerate(zip(part, answers)):
        total = first[ids[0]].item()
        for position in range(1, len(ids)):
            total += logprobs[row, position - 1, ids[position]].item()
        scores[option] = total
    return scores


def _copy_cache(cache, copies):
    import copy

    clone = copy.deepcopy(cache)
    if copies > 1:
        clone.batch_repeat_interleave(copies)
    return clone


def item_logits(items, scores):
    """Spread each string's probability over its mentions; logits are relative to NONE."""
    counts = {}
    for item in items:
        counts[item.raw] = counts.get(item.raw, 0) + 1
    return np.array([scores[item.raw] - scores[NONE] - math.log(counts[item.raw]) for item in items], dtype=np.float32)


def decode(chats, groups, logits, thresholds):
    predictions = []
    for chat, items, values in zip(chats, groups, logits):
        if not items:
            predictions.append(NONE)
            continue
        masses = {}
        for item, value in zip(items, values):
            masses[item.raw] = masses.get(item.raw, 0.0) + math.exp(min(30.0, float(value)))
        raw = max(masses, key=masses.get)
        probability = masses[raw] / (1.0 + sum(masses.values()))
        predictions.append(raw if probability >= thresholds[chat.vertical] else NONE)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--adapter", help="existing LoRA adapter (local path or Hugging Face id)")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--val-fold", type=int, choices=(0, 1),
                        help="also train on this half of val.csv; the other half stays out of sample")
    parser.add_argument("--all-val", action="store_true", help="train on the whole val.csv (final model)")
    parser.add_argument("--skip-train", action="store_true", help="only score with --adapter")
    parser.add_argument("--predict", nargs="+", default=["val", "test"], choices=("tune", "val", "test"))
    parser.add_argument("--load-4bit", action="store_true")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--token-budget", type=int, default=2048, help="tokens per micro-batch")
    parser.add_argument("--batch-examples", type=int, default=16, help="examples per optimizer step")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--save-every", type=int, default=50, help="optimizer steps between checkpoints")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--chunk", type=int, default=8, help="candidate strings scored in one batch")
    parser.add_argument("--limit", type=int, help="use only the first N dialogues of every split (smoke test)")
    args = parser.parse_args()
    if args.skip_train and not args.adapter:
        parser.error("--skip-train needs --adapter")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    (args.run_dir / "args.json").write_text(json.dumps(vars(args), default=str, indent=1), encoding="utf-8")
    torch.manual_seed(args.seed)

    train_chats = list(dict.fromkeys(read_chats(args.data_dir / "train.csv", True)))
    val_chats = read_chats(args.data_dir / "val.csv", True)
    test_chats = read_chats(args.data_dir / "test.csv", False)
    if args.limit:
        train_chats, val_chats, test_chats = train_chats[:args.limit], val_chats[:args.limit], test_chats[:args.limit]
    fitting = list(train_chats)
    if args.all_val:
        fitting += val_chats
    elif args.val_fold is not None:
        fitting += [chat for chat in val_chats if val_fold(chat.chat_id) == args.val_fold]

    saved = args.run_dir / "adapter"
    if not args.skip_train and not args.adapter and (saved / "adapter_config.json").exists():
        print(f"{saved} exists: scoring with it instead of training again", flush=True)
        args.adapter, args.skip_train = str(saved), True
    model, tokenizer = load_model(args, train=not args.skip_train)
    prompter = Prompter(tokenizer, args.max_length)
    if not args.skip_train:
        examples = training_examples(fitting, prompter, random.Random(args.seed))
        checkpoint = args.run_dir / "checkpoint"
        train(model, tokenizer, examples, args, checkpoint)
        model.save_pretrained(saved)
        tokenizer.save_pretrained(saved)
        if checkpoint.exists():
            shutil.rmtree(checkpoint)
        # Training leaves fragmented GPU memory; release it before scoring.
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    model.eval()
    model.config.use_cache = True

    from solution import tune_fold

    splits = {"tune": [chat for chat in train_chats if tune_fold(chat.chat_id)], "val": val_chats, "test": test_chats}
    for name in args.predict:
        chats = splits[name]
        groups = [candidate_items(chat) for chat in chats]
        logits, started = [], time.time()
        for index, (chat, items) in enumerate(zip(chats, groups)):
            if items:
                logits.append(item_logits(items, score_chat(model, prompter, chat, items, args.chunk)))
            else:
                logits.append(np.empty(0, dtype=np.float32))
            if (index + 1) % 250 == 0:
                print(f"{name}: {index + 1}/{len(chats)} scored, {(time.time() - started) / 60:.1f}m", flush=True)
        np.save(args.run_dir / f"{name}.npy", np.concatenate(logits) if logits else np.empty(0, dtype=np.float32))
        predictions = decode(chats, groups, logits, dict.fromkeys(VERTICALS, 0.5))
        if name == "val":
            held_out = [i for i, chat in enumerate(chats)
                        if args.all_val is False and (args.val_fold is None or val_fold(chat.chat_id) != args.val_fold)]
            if held_out:
                print_metric("LLM on held-out val, threshold 0.5",
                             [chats[i] for i in held_out], [predictions[i] for i in held_out])
        write_predictions(args.run_dir / f"{name}.csv", chats, predictions)


if __name__ == "__main__":
    main()
