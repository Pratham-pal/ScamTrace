import pandas as pd

from src.data.prepare import group_split, remove_duplicates, stratified_split
from src.data.templates import BODIES, LABELS, generate_synthetic
from src.entities.extract import extract_entities


def _synthetic_df():
    df = pd.DataFrame(generate_synthetic(per_template=10, seed=5))
    return df


def test_generation_is_deterministic():
    assert generate_synthetic(per_template=5, seed=1) == generate_synthetic(per_template=5, seed=1)
    assert generate_synthetic(per_template=5, seed=1) != generate_synthetic(per_template=5, seed=2)


def test_every_label_and_template_present():
    df = _synthetic_df()
    assert set(df["label"]) == set(LABELS)
    assert df["template_id"].nunique() == sum(len(v) for v in BODIES.values())


def test_no_unfilled_slots():
    df = _synthetic_df()
    assert not df["text"].str.contains(r"\{|\}", regex=True).any()


def test_group_split_never_shares_a_template():
    df = _synthetic_df()
    train, val, test = group_split(df)
    ids = [set(p["template_id"]) for p in (train, val, test)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert len(train) + len(val) + len(test) == len(df)
    # every class is represented in every split
    for part in (train, val, test):
        assert set(part["label"]) == set(LABELS)


def test_group_split_is_roughly_70_15_15():
    df = _synthetic_df()
    train, val, test = group_split(df)
    n = len(df)
    assert 0.6 < len(train) / n < 0.8
    assert 0.1 < len(val) / n < 0.2
    assert 0.1 < len(test) / n < 0.2


def test_stratified_split_keeps_class_ratio():
    df = pd.DataFrame({"text": [f"m{i}" for i in range(1000)], "label": [1] * 100 + [0] * 900})
    train, val, test = stratified_split(df)
    for part in (train, val, test):
        assert abs(part["label"].mean() - 0.1) < 0.02


def test_remove_duplicates_exact_and_near():
    df = pd.DataFrame(
        {
            "text": [
                "Win a free prize now, call 9876543210 today",
                "win a free prize now, call 9876543210 today",   # exact (case)
                "Win a free prize now, call 9123456789 today",   # near (different phone)
                "Lunch at one tomorrow?",
            ],
            "label": [1, 1, 1, 0],
        }
    )
    out, stats = remove_duplicates(df)
    assert list(out["text"]) == ["Win a free prize now, call 9876543210 today", "Lunch at one tomorrow?"]
    assert stats["exact_duplicates_removed"] == 1 and stats["near_duplicates_removed"] == 1


def test_synthetic_messages_carry_extractable_entities():
    df = _synthetic_df()
    with_entities = df["text"].map(lambda t: not extract_entities(t).is_empty())
    assert with_entities.mean() > 0.8
