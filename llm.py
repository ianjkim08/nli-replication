from common import sample, save
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.manual_seed(42)
tok = AutoTokenizer.from_pretrained("cache/model", padding_side="left")
model = AutoModelForCausalLM.from_pretrained("cache/model").eval()


def chat(s):
    return tok.apply_chat_template(
        [dict(role="user", content=s)], tokenize=False, add_generation_prompt=True
    )


questions = [
    "Explain why leaves change color.",
    "Summarize the Apollo 11 landing.",
    "Describe how a bicycle works.",
    "All glims are red. A is a glim. Explain its color.",
    "Sam is older than Jo. Jo is older than Lee. Explain who is youngest.",
    "Every square is a rectangle. Explain whether the converse holds.",
    "All birds have wings. A crow is a bird. Does it have wings? Answer yes or no.",
    "If A exceeds B and B exceeds C, does C exceed A? Answer yes or no.",
    "Is the sum of two odd integers even? Answer yes or no.",
]
with torch.no_grad():
    x = tok([chat(q) for q in questions], padding=True, return_tensors="pt")
    y = model.generate(**x, max_new_tokens=48, do_sample=False)
    save(
        "questions",
        dict(
            zip(
                questions,
                tok.batch_decode(
                    y[:, x.input_ids.shape[1] :], skip_special_tokens=True
                ),
            )
        ),
    )


def batch(rows):
    prompts = [
        chat(
            f"Premise: {r['premise']}\nHypothesis: {r['hypothesis']}\nClassify the hypothesis given the premise. A: entailment, B: neutral, C: contradiction. Answer A, B or C only."
        )
        for r in rows
    ]
    return tok(prompts, padding=True, return_tensors="pt"), torch.tensor(
        [r["label"] for r in rows]
    )


ids = [tok.encode(s, add_special_tokens=False) for s in "ABC"]
assert all(len(x) == 1 for x in ids)


def scores(x):
    h = model.model(**x).last_hidden_state[:, -1]
    return h @ model.lm_head.weight[[i[0] for i in ids]].T


test = sample("test", 192)


@torch.no_grad()
def evaluate(name):
    pred = []
    for i in range(0, len(test), 8):
        pred += scores(batch(test[i : i + 8])[0]).argmax(1).tolist()
    save(name, [[r["row"], r["label"], p] for r, p in zip(test, pred)])
    print(name, sum(r["label"] == p for r, p in zip(test, pred)))


evaluate("prompted")
model.requires_grad_(False)
layer = model.model.layers[-1]
layer.requires_grad_(True)
opt = torch.optim.AdamW(layer.parameters(), lr=0.0001)
model.train()
losses = []
train = sample("train", 512)
for i in range(0, len(train), 8):
    x, y = batch(train[i : i + 8])
    opt.zero_grad()
    loss = torch.nn.functional.cross_entropy(scores(x), y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(layer.parameters(), 1.0)
    opt.step()
    losses.append(loss.item())
    if i % 64 == 0:
        print(i, loss.item())
save("training", dict(rows=[r["row"] for r in train], loss=losses))
model.eval()
evaluate("tuned")
