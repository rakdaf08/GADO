---
license: apache-2.0
language: [ind, jav, sun, min]
tags: [translation, low-resource, indonesian, indobart]
datasets: [indonlp/nusawrites]
base_model: indobenchmark/indobart-v2
pipeline_tag: translation
library_name: transformers
---

# GADO — Translation into Indonesian

GADO — **G**uess language, tr**A**nslate, **D**etect **O**pinion — is a three-stage
pipeline for Indonesian regional languages. The name is also a pun on *gado-gado*,
an Indonesian mixed salad, for the code-mixed sentences it is built to read.

Stage 2 of [GADO](https://github.com/rakdaf08/GADO): translate Javanese,
Sundanese, or Minangkabau into Indonesian. A single multilingual IndoBART-v2
model fine-tuned on all three directions at once.

These are the weights only. Code, evaluation, and the full pipeline live in the
[GitHub repository](https://github.com/rakdaf08/GADO).

## Contents

`indobart-multi/best/` — the shipped checkpoint, selected on validation chrF++.

## Results

NusaWrites held-out test set, beam size 5:

| Direction | BLEU | chrF++ |
| --- | --- | --- |
| Javanese → Indonesian | 30.6 | 53.0 |
| Sundanese → Indonesian | 33.3 | 55.9 |
| Minangkabau → Indonesian | 38.9 | 61.0 |
| **mean** | **34.3** | **56.6** |

Baselines on the same test set:

| System | mean BLEU |
| --- | --- |
| copy input unchanged | 25.5 |
| lexicon substitution | below copy |
| NLLB-200-600M zero-shot | below copy |
| **IndoBART-v2 fine-tuned** | **34.3** |

Copying the source sentence through already scores BLEU 25.5, because these
languages share a great deal of vocabulary with Indonesian. That is the baseline
any translation model here has to beat, and it is the reason zero-shot NLLB is
not competitive.

One multilingual model beats three per-language models: training on all three
directions together outperforms separate Javanese, Sundanese, and Minangkabau
models, which is the usual low-resource transfer effect.

## Known weaknesses

Within the GADO pipeline, translation is the bottleneck. End-to-end sentiment
scores macro-F1 0.86 with this model versus 0.90 given human translations —
nearly the entire gap is translation error, not language ID error.

Trained and evaluated on single sentences. Long paragraphs are untested.

## Usage

```bash
hf download rakdaf08/gado-mt-indobart --local-dir models/task2
```

Then, from the GADO repository:

```python
from src.task2_mt.predict import translate
print(translate(["tapi ujunge ngilang yo podo wae min"]))
```

## License

Apache-2.0, matching the IndoBART-v2 base model and the NusaWrites training
data.

## Citation

Final project for IF5153 Advanced Natural Language Processing, Institut
Teknologi Bandung, Group 10. Translation by Muhammad Timur Kanigara.
