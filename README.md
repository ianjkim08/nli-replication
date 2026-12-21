# Do simple rules explain SNLI decisions?

Independent, AI-assisted pilot, December 21, 2026. This is a fresh implementation inspired by [AIEA's NLP exercises](https://github.com/aiea-lab/CMPM118/tree/701961980a5d48212cde2d66b7a043419218ceff/onboarding/topic_nlp). It documents a local CPU run. It cannot establish which experiments, models or hardware were used during a previous internship.

## What was measured

Given a premise and hypothesis, the task is to predict entailment, neutrality or contradiction. All systems see the same 192 labeled [SNLI](https://huggingface.co/datasets/stanfordnlp/snli) test pairs sampled without replacement, seed 42. Unlabeled pairs are excluded. See [results](results) for row IDs, gold labels and predictions, in that order (0, 1 and 2 respectively).

| Configuration | Correct | Accuracy | 95% Wilson interval | Predicted E / N / C |
|---|---:|---:|---:|---:|
| Bowman LSTM | 153/192 | 79.7% | 73.4%–84.8% | 60 / 70 / 62 |
| SmolLM2 prompted | 65/192 | 33.9% | 27.5%–40.8% | 157 / 35 / 0 |
| SmolLM2 final block tuned | 62/192 | 32.3% | 26.1%–39.2% | 189 / 3 / 0 |

Gold E / N / C counts were 63 / 68 / 61. Intervals are approximate and treat pairs as independent. They do not capture variation across training seeds or prompts.

The tuned model gained eight correct answers and lost eleven relative to prompting. Both versions missed all 61 contradictions. Tuning pushed the model toward predicting entailment on 189 of 192 pairs. This run fell short of the LSTM baseline. A three-answer difference provides little evidence about fine-tuning in general.

### What activates the classifier?

[Mu and Andreas (2020)](https://arxiv.org/abs/2006.14032) search for logical combinations of input features that predict neuron activity. A good description can identify an association without establishing that intervening on a feature causes a prediction. The [reference implementation](https://github.com/jayelm/compexp/tree/master/nli) provides the pretrained Bowman checkpoint used here.

I/O details for this smaller adaptation:

* Load epoch 6 weights strictly and encode each sentence with the shared LSTM. Concatenate both final states, their signed difference and elementwise product. Use lowercased regex tokens instead of the original spaCy preprocessing. This can change predictions.
* Measure positive post-ReLU activity in the 1,024-unit classifier layer after the LSTM. These are **classifier units**, distinct from the recurrent cells. Take the first 30 by index active on 5–80% of the search examples. The first 10 are a nested subset.
* Use the first 2,000 sampled validation pairs to select 150 common word features and fit rules. Each feature tests word presence in the premise, hypothesis or both. Try single features and extend each of the five strongest with AND, OR or AND NOT. This reduced search omits the original paper's richer feature inventory.
* Score each fixed rule on 1,000 other validation pairs. Intersection over union (IoU) is the fraction of pairs flagged by either rule or unit that both flag. An always-on rule scores the activation frequency.

**19 of 30** rules beat the always-on comparison on held-out pairs. Median rule IoU was **0.178**. For example, unit 8's best rule was that the hypothesis contained “for” or “to”. Its held-out IoU was 0.277 versus 0.110 for always-on. This example was selected after inspection. A weak baseline and low absolute overlap limit the interpretation. [All rules and scores](results/units.json)

### Small language model

[SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) was chosen for CPU feasibility. Nine [greedy generations](results/questions.json) cover explanation, reasoning and short answers with a 48-token cap. The model reversed the age ordering in one question and denied that a crow is a bird. These prompts are qualitative checks only.

For classification, compare the next-token scores of A, B and C with a fixed chat prompt. Update only the final transformer block for one pass over 512 sampled training pairs (64 batches of eight, AdamW, learning rate 0.0001). No new classification head is used. See [losses and training indices](results/training.json). Accuracy depends on label order and prompt format. The checkpoint and adaptation budgets differ considerably, so this experiment cannot isolate the effect of architecture. A useful follow-up would rotate the three output labels and repeat with multiple seeds.

## Reproduce

Tested on Linux with Python 3.12, CPU PyTorch and four OpenMP threads. Run from this directory. The downloads include external model and dataset files. Review upstream terms before reuse. The checksum manifest pins input bytes and will flag changes to upstream files.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
sh download.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python bowman.py
python llm.py
python verify.py --data
python report.py
```

Run `python verify.py` alone with standard Python to check saved artifacts without downloading weights. Rerunning the experiments overwrites the local JSON files. Numerical results can vary by platform. Model weights, raw datasets, credentials and cluster artifacts are excluded. There was no Nautilus job or video for this pilot. Code and analysis were produced with Codex assistance.
