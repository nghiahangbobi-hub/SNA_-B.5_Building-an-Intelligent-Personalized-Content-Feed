"""Count candidates and B5 coverage independently on MIND-small (stdlib)."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(source, split, signatures):
    name = split + "/behaviors.tsv"
    with (source / name).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != signatures[name]:
            raise ValueError(f"Wrong MIND-small file: {name}")
    seen = set()
    with (source / name).open(encoding="utf-8-sig") as stream:
        for line in stream:
            imp, user, when, history, candidates = line.rstrip("\n").split("\t")
            if imp in seen:
                raise ValueError("Repeated impression " + imp)
            seen.add(imp)
            pairs = [s.rsplit("-", 1) for s in candidates.split()]
            items = [s[0] for s in pairs]
            clicks = [n for n, y in pairs if y == "1"]
            if not 0 < len(clicks) < len(items) or any(y not in {"0", "1"} for n, y in pairs):
                raise ValueError("Invalid impression " + imp)
            yield user, datetime.strptime(when, "%m/%d/%Y %I:%M:%S %p"), history.split(), items, clicks


def audit(source):
    signatures = json.loads((ROOT / "configs/research_inputs.json").read_text(encoding="utf8"))
    users, news, earliest = set(), set(), {}
    split = datetime(2019, 11, 15)
    for u, t, h, _, clicks in read(source, "train", signatures):
        if t >= split:
            raise ValueError("Unexpected training timestamp")
        if u not in earliest or t < earliest[u][0]:
            earliest[u] = (t, h)
        users.add(u)
        news.update(clicks)
    for _, h in earliest.values():
        news.update(h)
    counts = Counter()
    for u, t, h, items, clicks in read(source, "dev", signatures):
        if t.date() != split.date():
            raise ValueError("Unexpected dev date")
        counts.update(impressions=1, candidates=len(items), clicks=len(clicks),
                      multiple=int(len(clicks) > 1), empty_history=int(not h),
                      all_fallback_b5=int(u not in users or news.isdisjoint(items)))
    expected = dict(impressions=73152, candidates=2740998, clicks=111383, multiple=21085,
                    empty_history=2214, all_fallback_b5=64426)
    if dict(counts) != expected:
        raise ValueError(dict(counts))
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    print(json.dumps(audit(parser.parse_args().data), indent=2))
