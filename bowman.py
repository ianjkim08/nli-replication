from common import sample, save
import re, torch, numpy as np
from torch import nn
from collections import Counter

torch.manual_seed(42)
d = torch.load("cache/6.pth", map_location="cpu", weights_only=True)
m = nn.Module()
m.encoder = nn.Module()
m.encoder.emb = nn.Embedding(len(d["stoi"]), 300)
m.encoder.rnn = nn.LSTM(300, 512)
m.bn = nn.BatchNorm1d(2048)
m.mlp = nn.Sequential(
    nn.Linear(2048, 1024), nn.ReLU(), nn.Dropout(), nn.Linear(1024, 3)
)
m.load_state_dict(d["state_dict"])
m.eval()


def words(s):
    return re.findall(r"\w+|[^\w\s]", s.lower())


def encode(rows, k):
    seq = [torch.tensor([d["stoi"].get(t, 0) for t in words(r[k])]) for r in rows]
    x = m.encoder.emb(nn.utils.rnn.pad_sequence(seq, padding_value=1))
    return m.encoder.rnn(x)[0][[len(s) - 1 for s in seq], range(len(seq))]


@torch.no_grad()
def run(rows):
    acts = []
    for i in range(0, len(rows), 64):
        a, b = [encode(rows[i : i + 64], k) for k in ("premise", "hypothesis")]
        acts.append(m.mlp[:2](m.bn(torch.cat([a, b, a - b, a * b], 1))))
    h = torch.cat(acts)
    return h.numpy(), m.mlp[3](h).argmax(1).tolist()


test = sample("test", 192)
_, p = run(test)
save("bowman", [[r["row"], r["label"], v] for r, v in zip(test, p)])
dev = sample("validation", 3000)
h, _ = run(dev)
features = []
for r in dev:
    a, b = [set(words(r[k])) for k in ("premise", "hypothesis")]
    features.append(
        {
            prefix + w
            for prefix, s in [("premise:", a), ("hypothesis:", b), ("shared:", a & b)]
            for w in s
            if w.isalpha()
        }
    )
terms = [
    w
    for w, _ in Counter(w for s in features[:2000] for w in sorted(s)).most_common(150)
]
x = np.array([[w in s for s in features] for w in terms])


def iou(x, y):
    return (x & y).sum(-1) / np.maximum(1, (x | y).sum(-1))


out = []
for j in range(h.shape[1]):
    y = h[:, j] > 0
    if not 0.05 <= y[:2000].mean() <= 0.8:
        continue
    scores = iou(x[:, :2000], y[:2000])
    best = scores.argmax()
    name, mask, score = terms[best], x[best], scores[best]
    for i in scores.argsort()[-5:]:
        for op, c in [
            (" AND ", x[i] & x),
            (" OR ", x[i] | x),
            (" AND NOT ", x[i] & ~x),
        ]:
            z = iou(c[:, :2000], y[:2000])
            k = z.argmax()
            if z[k] > score:
                name, mask, score = terms[i] + op + terms[k], c[k], z[k]
    out.append(
        dict(
            unit=j,
            rule=name,
            fit_iou=float(score),
            heldout_iou=float(iou(mask[2000:], y[2000:])),
            always_on_iou=float(y[2000:].mean()),
        )
    )
    if len(out) == 30:
        break
assert len(out) == 30
save("units", out)
save("dev_rows", [r["row"] for r in dev])
