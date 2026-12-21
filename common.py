import random, json
import pyarrow.parquet as pq
from pathlib import Path


def sample(split, n):
    rows = pq.read_table("cache/" + split + ".parquet").to_pylist()
    ids = random.Random(42).sample(
        [i for i, r in enumerate(rows) if r["label"] >= 0], n
    )
    return [dict(rows[i], row=i) for i in ids]


def save(name, data):
    Path("results/" + name + ".json").write_text(json.dumps(data, indent=2) + "\n")
