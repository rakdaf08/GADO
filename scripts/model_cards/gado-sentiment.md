---
license: apache-2.0
language: [ind, jav, sun, min, mad, bbc]
tags: [sentiment-analysis, low-resource, indonesian, indobert, nusabert, calibration]
datasets: [indonlp/nusawrites, indonlp/NusaX-senti]
pipeline_tag: text-classification
library_name: transformers
---

# GADO — Sentiment

GADO — **G**uess language, tr**A**nslate, **D**etect **O**pinion — is a three-stage
pipeline for Indonesian regional languages. The name is also a pun on *gado-gado*,
an Indonesian mixed salad, for the code-mixed sentences it is built to read.

Stage 3 of [GADO](https://github.com/rakdaf08/GADO): score a sentence as
negative, neutral, or positive. IndoBERT and NusaBERT models fine-tuned on
NusaWrites and NusaX.

These are the weights only. Code, evaluation, and the full pipeline live in the
[GitHub repository](https://github.com/rakdaf08/GADO).

## Which model is used when

`src/task3_sentiment/predict.py` selects a model by role, taking the highest
validation macro-F1 among the candidates for that role:

| Role | When | Shipped winner | Valid macro-F1 |
| --- | --- | --- | --- |
| `3class` | Indonesian text, 3 labels | `nx-nusabert-ind-ep20-lr5e-05` | 0.944 |
| `C-ind` | Indonesian text, 2 labels | `cind-indobert` | 0.921 |
| `C-local` | regional language, 2 labels | `multi5-nusabert` | 0.819 |

The remaining directories are the hyperparameter and architecture sweeps behind
those choices, kept so the selection is reproducible rather than asserted.

`multi5-nusabert` is trained jointly on Javanese, Sundanese, Minangkabau,
Madurese, and Toba Batak, and is what lets GADO score Madurese and Toba Batak
directly when no translation model exists for them.

## Calibration

Confidence scores for the two-label models are temperature-scaled on a
validation split, with the fitted temperature applied only where it lowers
validation ECE (`results/task3_temperatures.json`). For those models the
reported confidence approximates a true probability.

The three-label model used by the demo is **not** calibrated — its tuning split
was too small to fit a temperature safely — so its scores rank confidence
rather than measure it. Treat them as ordering, not probability.

## Results

Three-label sentiment on Indonesian reaches macro-F1 0.91 on held-out test data.
Inside the full GADO pipeline, over 1,200 sentences each of Javanese,
Sundanese, Minangkabau, Madurese, and Toba Batak:

| Setting | macro-F1 |
| --- | --- |
| gold Indonesian text (ceiling) | 0.904 |
| machine translation → sentiment | 0.857 |
| score the regional text directly | 0.841 |

Routing through translation beats scoring regional text directly by 1.5 points
on average, and by 4.1 points for Sundanese. For Madurese and Toba Batak it
changes nothing, since neither has a translation model and both fall back to
direct scoring.

## Known weaknesses

- Short single sentences only; paragraphs untested.
- Negation and neutral-class confusion are the dominant error modes
  (`results/task3_error_negation.csv`, `results/task3_error_neutral.csv`).
- Six of the twelve languages GADO recognises have no sentiment model at all.
  The pipeline reports that rather than guessing.
- Coursework research, not a production tool for consequential decisions.

## Usage

```bash
hf download rakdaf08/gado-sentiment --local-dir models/task3
```

Then, from the GADO repository:

```python
from src.task3_sentiment.predict import classify
print(classify("tapi ujungnya hilang ya sama saja min", lang="ind", classes=3))
```

## License

Apache-2.0. NusaX, used for the three-label models, is CC BY-SA 4.0 — see the
[dataset table](https://github.com/rakdaf08/GADO#data-and-references).

## Citation

Final project for IF5153 Advanced Natural Language Processing, Institut
Teknologi Bandung, Group 10. Sentiment analysis and pipeline integration by
Raka Daffa Iftikhaar.
