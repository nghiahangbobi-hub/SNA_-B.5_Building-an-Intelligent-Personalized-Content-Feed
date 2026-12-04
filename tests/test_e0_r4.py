"""A multi-click impression must interrupt E0's consecutive-click relation."""

import csv
import json

import pandas as pd
import pytest

from scripts.run_e0_eda import NEWS_COLS, build_relations_and_graphs, read_behaviors


def test_e0_r4_breaks_at_multi_click_impressions(tmp_path):
    train_path = tmp_path / "train.tsv"
    train_path.write_text(
        "1\tU1\t11/13/2019 12:00:00 PM\tA B\tC-1 D-0\n"
        "2\tU1\t11/13/2019 12:10:00 PM\tA B\tD-1 E-1\n"
        "3\tU1\t11/13/2019 12:20:00 PM\tA B\tF-1 A-0\n",
        encoding="utf-8",
    )
    dev_path = tmp_path / "dev.tsv"
    dev_path.write_text("4\tU2\t11/15/2019 12:00:00 PM\t\tA-1 B-0\n", encoding="utf-8")
    news = pd.DataFrame(
        [[name, "news", "world", name, "", "", "[]", "[]"] for name in "ABCDEF"], columns=NEWS_COLS,
    )
    output = tmp_path / "output"
    output.mkdir()
    build_relations_and_graphs(read_behaviors(train_path, "train"), read_behaviors(dev_path, "dev"),
                               news, output)
    for cutoff in ("0913", "0914"):
        with (output / "relations" / f"R4_co_click_Ghist_click_{cutoff}.csv").open(
            encoding="utf-8-sig", newline="",
        ) as handle:
            pairs = {(row["src_id"], row["dst_id"]) for row in csv.DictReader(handle)}
        assert pairs == {("A", "B"), ("B", "C")}


@pytest.mark.parametrize("policy, expected", [
    ("impression_id", {("A", "B"), ("B", "D"), ("D", "C"), ("C", "E")}),
    ("timestamp_group", {("A", "B")}),
])
def test_e0_same_timestamp_policy_is_explicit(tmp_path, policy, expected):
    train_path = tmp_path / "train.tsv"
    train_path.write_text(
        "2\tU1\t11/13/2019 12:00:00 PM\tA B\tC-1 D-0\n"
        "10\tU1\t11/13/2019 12:00:00 PM\tA B\tD-1 C-0\n"
        "3\tU1\t11/13/2019 12:20:00 PM\tA B\tE-1 A-0\n", encoding="utf-8",
    )
    dev_path = tmp_path / "dev.tsv"
    dev_path.write_text("4\tU2\t11/15/2019 12:00:00 PM\t\tA-1 B-0\n", encoding="utf-8")
    news = pd.DataFrame([[name, "news", "world", name, "", "", "[]", "[]"] for name in "ABCDE"],
                        columns=NEWS_COLS)
    output = tmp_path / "output"
    output.mkdir()
    build_relations_and_graphs(read_behaviors(train_path, "train"), read_behaviors(dev_path, "dev"),
                               news, output, r4_tie_policy=policy)
    for cutoff in ("0913", "0914"):
        with (output / "relations" / f"R4_co_click_Ghist_click_{cutoff}.csv").open(
            encoding="utf-8-sig", newline="",
        ) as handle:
            pairs = {(row["src_id"], row["dst_id"]) for row in csv.DictReader(handle)}
        assert pairs == expected
    assert json.loads((output / "graph_policy.json").read_text())["r4_tie_policy"] == policy

