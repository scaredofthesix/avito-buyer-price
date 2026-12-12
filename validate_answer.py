import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", type=Path, default=Path("data/test.csv"))
    parser.add_argument("--answer", type=Path, default=Path("answer.csv"))
    args = parser.parse_args()
    with args.test.open(encoding="utf-8-sig", newline="") as stream:
        buyer_messages = {}
        for row in csv.DictReader(stream):
            chat_id = row["chat_id"]
            if chat_id in buyer_messages:
                raise ValueError(f"Duplicate chat_id in test data: {chat_id}")
            buyer_messages[chat_id] = [
                message["text"] or ""
                for message in json.loads(row["payload"])
                if message["side"] is False
            ]
    with args.answer.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, None)
        if header != ["chat_id", "target_price"]:
            raise ValueError(f"Invalid header: {header}")
        seen = set()
        prices = 0
        for line, row in enumerate(reader, 2):
            if len(row) != 2:
                raise ValueError(f"Row {line} must have exactly two fields")
            chat_id, value = row
            if chat_id not in buyer_messages or chat_id in seen:
                raise ValueError(f"Unknown or duplicate chat_id on row {line}: {chat_id}")
            seen.add(chat_id)
            if value == "NONE":
                continue
            if not value or value != value.strip() or value.endswith("?"):
                raise ValueError(f"Invalid target_price on row {line}")
            if not any(value in text for text in buyer_messages[chat_id]):
                raise ValueError(f"Price on row {line} is absent from the buyer's messages")
            prices += 1
    if len(seen) != len(buyer_messages):
        raise ValueError(f"Expected {len(buyer_messages)} rows, found {len(seen)}")
    print(f"OK: {len(seen)} rows, all test IDs present once, all prices found in buyer messages")
    print(f"Price: {prices}; NONE: {len(seen) - prices}")


if __name__ == "__main__":
    main()
