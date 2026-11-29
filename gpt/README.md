# Azad GPT — a language model from scratch

**Live demo (GitHub Pages):** https://krazad0.github.io/AI-FROM-SCRATCH/gpt/

A dependency-free, decoder-only, one-block causal transformer, implemented in JavaScript. It is an educational experiment, not an OpenAI model or general-purpose chatbot. No API, external ML framework or pretrained weights.

## Architecture

| Component | Value |
|---|---|
| Tokenizer | lowercase word/punctuation vocabulary, unknown token |
| Vocabulary | 108 |
| Context | 16 tokens (sliding suffix, positions restart) |
| Width | 24 |
| Attention | one head, scaled dot-product, prefix only |
| Feed-forward | 48 units, ReLU |
| Parameters | 10,176 |
| Optimization | manually differentiated cross entropy, Adam |
| Training data | 20 original educational question/answer pairs, 330 next-token examples |

For a single decoder block only the last query is required to predict the next token; keys and values are computed from the whole visible prefix. Causality is enforced by passing only the prefix. Layer normalization has no learned affine parameters. All parameter arrays are initialized from a seeded PRNG. We use residual connections and final normalization. Training uses one target per example, not batched sequence training.

## Reproduce

Node.js 18+; no npm install needed.

```sh
cd gpt
npm test
npm run train
npm test
python3 -m http.server 8000
```

Open http://localhost:8000/. The published checkpoint was generated from 5,000 uniform sampled updates followed by 22,000 answer-weighted updates with optimizer reset and checkpoint rounding between phases. Training uses seeds 42 and 91.

## Evaluation

Initial mean training cross-entropy: 4.935586. Final: 0.241724. Greedy decoding: 20/20 exact **training** prompt completions. This is a memorization check, not an independent generalization benchmark. Unseen prompts and high sampling temperatures can produce wrong or nonsensical text. There is no retrieval, internet search, external knowledge base, long-term chat memory, or large-scale instruction training.

## Files

- model.js — tokenizer, corpus, explicit forward/backward passes, Adam and sampling.
- checkpoint.json — learned weights.
- train.mjs — reproducible training from random initialization.
- test.mjs — numerical smoke tests and in-sample evaluation.
- index.html — browser chat, token streaming, local training and checkpoint reset.

GitHub Pages serves static files; computation occurs on the client CPU. Prompts are not transmitted to a model server. Local training changes are temporary unless you implement checkpoint export. The reported token rate includes UI scheduling overhead.
