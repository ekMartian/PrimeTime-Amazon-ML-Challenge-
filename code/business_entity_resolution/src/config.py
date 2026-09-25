"""Shared streaming TSV input and reproducible baseline settings."""
import csv
from pathlib import Path

SEED = 2026
MAX_CANDIDATES = 60
MAX_POSTINGS = 200


def records(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        required = {"entity_id", "business_name", "business_address", "country"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing source columns in {path}")
        for row in reader:
            if any(row.get(key) is None for key in required):
                raise ValueError(f"Malformed source row in {path}")
            yield row


def truth_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != ["source1_entity_id", "matched_entity_ids"]:
            raise ValueError(f"Invalid ground truth header in {path}")
        for row in reader:
            yield row["source1_entity_id"], set(filter(None, row["matched_entity_ids"].split(",")))
