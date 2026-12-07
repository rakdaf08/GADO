---
license: apache-2.0
language: [ind, jav, sun, min, mad, bbc, bew, mak, abs, bhp, mui, rej]
tags: [language-identification, low-resource, indonesian, code-switching, token-classification]
datasets: [indonlp/nusawrites, indonlp/NusaX-senti]
pipeline_tag: text-classification
library_name: scikit-learn
---

# GADO — Language Identification

GADO — **G**uess language, tr**A**nslate, **D**etect **O**pinion — is a three-stage
pipeline for Indonesian regional languages. The name is also a pun on *gado-gado*,
an Indonesian mixed salad, for the code-mixed sentences it is built to read.

Stage 1 of [GADO](https://github.com/rakdaf08/GADO): identify which Indonesian
regional language a sentence is written in, and tag code-mixed sentences
word by word.

These are the weights only. Code, evaluation, and the full pipeline live in the
[GitHub repository](https://github.com/rakdaf08/GADO).

## Contents

| Directory | Model | Role |
| --- | --- | --- |
| `sentence/char-tfidf-linearsvc` | character TF-IDF + LinearSVC | **default** sentence-level classifier |
| `sentence/char-tfidf-nb` | character TF-IDF + Naive Bayes | baseline |
| `token/lexicon-nusax+corpus` | lexicon lookup | **default** token-level tagger |
| `token/lexicon-nusax` | lexicon lookup | ablation, NusaX lexicon only |
| `token/crf-real` | CRF | trained on 150 hand-annotated sentences |
| `token/crf-synthetic` | CRF | trained on synthetic code-mixed data |
| `token/crf-both` | CRF | trained on both |

## Languages

Indonesian, Javanese, Sundanese, Minangkabau, Madurese, Toba Batak, Betawi,
Makassarese, Ambonese Malay, Bima, Musi, Rejang.

## Results

Held-out NusaWrites test set, 12-way classification:

| Model | Accuracy | Macro-F1 |
| --- | --- | --- |
| majority baseline | 0.106 | 0.016 |
| character TF-IDF + Naive Bayes | 0.952 | 0.931 |
| fastText | 0.955 | 0.948 |
| **character TF-IDF + LinearSVC** (shipped) | **0.973** | **0.964** |
| NusaBERT-base fine-tuned | 0.974 | 0.968 |

NusaBERT scores marginally higher but costs a transformer forward pass per
sentence; the linear model is shipped as the default because the accuracy
difference does not change the end-to-end pipeline result.

Accuracy depends strongly on sentence length — 0.90 under 5 tokens, 0.99 above
15. Accuracy also drops considerably on text from a different source than the
training corpus.

## Usage

```bash
hf download rakdaf08/gado-lid --local-dir models/task1
```

Then, from the GADO repository:

```python
from src.task1_lid.predict import predict_sentence
print(predict_sentence("tapi ujunge ngilang yo podo wae min"))
```

## License

Apache-2.0. Training data keeps its own licenses — see the
[dataset table](https://github.com/rakdaf08/GADO#data-and-references).

## Citation

Final project for IF5153 Advanced Natural Language Processing, Institut
Teknologi Bandung, Group 10. Language identification by Kefas Kurnia Jonathan.
