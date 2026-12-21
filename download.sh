#!/bin/sh
set -eu
mkdir -p cache/model
curl -fsSL https://downloads.cs.stanford.edu/nlp/data/muj/bowman_snli/6.pth -o cache/6.pth
for f in config.json tokenizer.json tokenizer_config.json model.safetensors; do
  curl -fsSL https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/$f -o cache/model/$f
done
for f in train validation test; do
  curl -fsSL https://huggingface.co/datasets/stanfordnlp/snli/resolve/main/plain_text/$f-00000-of-00001.parquet -o cache/$f.parquet
done
sha256sum -c inputs.sha256
