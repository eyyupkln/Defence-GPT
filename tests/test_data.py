"""The data pipeline: generator, cleaning, split and random layouts."""

import random

from src.add_noise import add_noise, expected_action
from src.augment import restyle
from src.baseline import full_rules
from src.checks import log_numbers
from src.clean_data import clean_dataset
from src.evaluate import references
from src.events import validate_events
from src.generate_data import generate_dataset
from src.measure_cleaning import is_correct
from src.split_data import leakage, split_records

RECORDS = generate_dataset(3000, seed=1)
COLLECTED, TRUTH = add_noise(RECORDS, seed=1)
KEPT, DECISIONS = clean_dataset(COLLECTED)


def test_event_table_has_no_contradictions():
    validate_events()  # raises ValueError


def test_same_seed_gives_the_same_data():
    assert generate_dataset(200, seed=7) == generate_dataset(200, seed=7)


def test_rules_explain_every_generated_line():
    for record in RECORDS:
        assert full_rules(record["log"]) in references(record)


def test_cleaning_repairs_or_drops_the_noise():
    kept, decisions = {r["id"]: r for r in KEPT}, {d["id"]: d for d in DECISIONS}
    right = 0
    for item in TRUTH:
        original, result = RECORDS[item["source_id"]], kept.get(item["id"])
        right += is_correct(expected_action(item["noise"]), decisions[item["id"]], result, original)
        if result:
            assert result["target"] == original["target"]  # never a wrong explanation
    assert right / len(TRUTH) > 0.99


def test_splits_share_no_log_and_no_explanation():
    for shared in leakage(split_records(KEPT, seed=1)).values():
        assert set(shared.values()) == {0}


def test_random_layouts_keep_every_value():
    rng = random.Random(0)
    for record in RECORDS:
        values = {*record["values"].values(), *record["context"].values()}
        assert values <= log_numbers(restyle(record, rng))
