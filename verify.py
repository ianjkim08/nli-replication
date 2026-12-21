import json, statistics, math
from pathlib import Path


def read(name):
    return json.loads(Path("results/" + name + ".json").read_text())


u = read("units")
assert len(set(r["unit"] for r in u)) == 30
assert len(set(read("dev_rows"))) == 3000
assert len(read("questions")) == 9
print("Median held-out IoU", statistics.median(r["heldout_iou"] for r in u))
print("Beat always-on", sum(r["heldout_iou"] > r["always_on_iou"] for r in u))
print(max(u, key=lambda r: r["heldout_iou"] - r["always_on_iou"]))
for name in ["bowman", "prompted", "tuned"]:
    d = read(name)
    assert len(set(r[0] for r in d)) == 192
    assert [r[:2] for r in d] == [r[:2] for r in read("bowman")]
    assert all(y in range(3) and p in range(3) for _, y, p in d)
    print(
        name,
        sum(y == p for _, y, p in d),
        [sum(p == i for _, y, p in d) for i in range(3)],
    )
a, b = read("prompted"), read("tuned")
print(
    "gained/lost",
    sum(y != p and y == q for (_, y, p), (_, _, q) in zip(a, b)),
    sum(y == p and y != q for (_, y, p), (_, _, q) in zip(a, b)),
)
t = read("training")
assert (
    len(set(t["rows"])) == 512
    and len(t["loss"]) == 64
    and all(map(math.isfinite, t["loss"]))
)

# With --data, cross-check the saved evaluation labels against the downloaded split.
import sys

if "--data" in sys.argv:
    from common import sample

    assert [[r["row"], r["label"]] for r in sample("test", 192)] == [r[:2] for r in a]
    assert read("dev_rows") == [r["row"] for r in sample("validation", 3000)]
    assert t["rows"] == [r["row"] for r in sample("train", 512)]
    print("SNLI indices and labels verified")
