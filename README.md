# GADO

**G**uess language, tr**A**nslate, **D**etect **O**pinion.

*English · [Bahasa Indonesia](README.id.md)*

GADO reads a single sentence written in an Indonesian regional language — or a
code-mixed "bahasa gado-gado" sentence — then guesses the language, translates
it into Indonesian when needed, and decides whether it reads negative, neutral,
or positive.

```text
"tapi ujunge ngilang yo podo wae min"
        |
        v
  [1] which language?    -> Javanese (97% confident)
  [2] translate          -> "tapi ujungnya hilang ya sama saja min"
  [3] sentiment          -> negative (91% confident)
```

## The problem

Indonesia has more than 700 regional languages, but almost every text analysis
tool only works on standard Indonesian. Opinions written in Javanese, Sundanese,
Minangkabau, or a mix of those with Indonesian are invisible to all of them.

GADO takes one simple approach to that: rather than training a new sentiment
model for every regional language — which needs a large labelled corpus per
language — translate into Indonesian first, then use the much stronger
Indonesian sentiment models that already exist.

## What it does

| Capability | Coverage |
| --- | --- |
| Sentence-level language ID | 12 Indonesian regional languages |
| Token-level language ID | flags code-mixed sentences, e.g. Javanese–Indonesian |
| Translation into Indonesian | Javanese, Sundanese, Minangkabau |
| Sentiment | 6 languages: Indonesian, Javanese, Sundanese, Minangkabau, Madurese, Toba Batak |

Coverage comes in three tiers, and GADO states which one applies to every
sentence rather than guessing past its limits:

| Language | What you get |
| --- | --- |
| Indonesian, Javanese, Sundanese, Minangkabau | **negative, neutral, or positive** |
| Madurese, Toba Batak | **negative or positive** only, with a warning that neutral is unavailable |
| Betawi, Makassarese, Ambonese Malay, Bima, Musi, Rejang | language is recognised, but **sentiment is not scored** |

Those last six are recognised reliably, but no sentiment model has been trained
for them. Rather than answering confidently with a model that has never seen the
language, GADO says the answer is not available.

## Results

Every number below is measured on held-out test data never seen during training.

| Stage | Metric | Result |
| --- | --- | --- |
| Language ID | accuracy | 97% |
| Translation | BLEU / chrF++ | 34.3 / 56.6 |
| Sentiment (3-class) | macro-F1 | 0.91 |
| **Full pipeline, five languages** | macro-F1 | **0.86** |

Translation figures are the mean over Javanese, Sundanese, and Minangkabau; for
comparison, copying the source sentence through untranslated scores BLEU 25.5.
The last row is measured on 1,200 sentences for each of Javanese, Sundanese,
Minangkabau, Madurese, and Toba Batak.

Three findings from that evaluation:

**Guessing the language costs almost nothing.** Telling GADO the language up
front is no better than letting it infer one — the difference is zero. The
language ID stage is already accurate enough not to be the bottleneck.

**Translating first does help, but only for supported languages.** For
Sundanese, routing through translation gains 4 points over scoring the original
text directly. Javanese and Minangkabau also improve. Madurese and Toba Batak
are unchanged, because neither has a translation model and both are scored
directly.

**Translation is the weak link.** From a ceiling of 0.90 — what the pipeline
scores given human translations — the system drops to 0.86. Almost all of that
gap comes from translation errors rather than language ID errors. That is where
the next improvement would pay off most.

## Try it

Needs Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

Model weights are not stored in this repository because of their size. Download
them from the Hugging Face Hub into `models/`:

```bash
pip install -U huggingface_hub

hf download rakdaf08/gado-lid           --local-dir models/task1
hf download rakdaf08/gado-mt-indobart   --local-dir models/task2
hf download rakdaf08/gado-sentiment     --local-dir models/task3
```

That produces the layout the code expects:

```text
models/
  task1/sentence/              sentence-level language ID
  task1/token/                 token-level language ID
  task2/indobart-multi/best/   translator into Indonesian
  task3/                       sentiment models
```

Once the weights are in place GADO runs entirely on your own machine, with no
network access and without sending text anywhere.

### From the terminal

```bash
python demo.py
```

Type a sentence at the `Teks>` prompt and press Enter, then continue with the
next one. Type `:q` to finish. Each sentence returns the language guess, the
translation when available, the sentiment, the score for each label, and the
processing time. Models load on the first sentence, so the first result is the
slowest.

A single sentence, without entering interactive mode:

```bash
python demo.py --text "tapi ujunge ngilang yo podo wae min"
```

A batch of sentences from a file, saved as CSV:

```bash
python demo.py --file demo_examples.txt --out hasil.csv
```

In both the terminal and the browser, sentiment can be scored with **three
labels** (negative, neutral, positive) or **two** (negative, positive). In the
terminal use `--classes 2`; in the browser pick the mode above the text box.
The two modes use different models, and the output names which one was used.

`demo_examples.txt` holds ten built-in examples: neutral, positive, and negative
sentences, several regional languages, one code-mixed sentence, and a short one.

### In the browser

```bash
python web_demo.py
```

Open <http://127.0.0.1:5000>, enter a sentence or pick one of the examples,
choose two- or three-label sentiment, then press **Proses teks**. The page shows
the language, the translation when needed, the sentiment, the confidence, and
any warnings. The server runs locally; press `Ctrl+C` in the terminal to stop it.

If the weights live somewhere else, point at them with the `GADO_LID_MODEL_DIR`,
`GADO_LID_TOKEN_DIR`, `GADO_MT_MODEL_DIR`, and `GADO_SENTI_MODEL_DIR`
environment variables:

```powershell
$env:GADO_MT_MODEL_DIR = "D:/weights/indobart-multi/best"
python web_demo.py
```

## How it is built

```text
src/
  data/            download, cleaning, splits, verification
  task1_lid/       language ID: baselines, sentence and token models, evaluation
  task2_mt/        translation: IndoBART fine-tuning, NLLB zero-shot baseline, ablations
  task3_sentiment/ sentiment: training, calibration, evaluation
  pipeline/        end-to-end runner and evaluation
  common/          shared training, calibration, and results helpers
notebooks/         one per pipeline stage, in order
results/           every metric, prediction dump, and ablation in this README
tests/             pytest suite over the pipeline, ablations, and demos
```

Run the tests with `pytest`. The suite skips any test whose weights are not
present locally, so it passes on a fresh clone.

## Known limitations

- Trained and tested on short single sentences. Long paragraphs are untested.
- The language ID model is accurate on text resembling its training data.
  Tested against a different text source, accuracy drops considerably.
- Sentiment confidence is temperature-calibrated for the two-label model, so the
  numbers approximate true probabilities. The three-label model used by the demo
  still reports raw scores, because its tuning split was too small to calibrate
  safely; for that model the numbers rank confidence rather than measure it.
- Only three languages can be translated, and only six can be scored for
  sentiment. The remaining six are recognised but not scored.
- Not a production tool for consequential decisions. This is coursework research.

## Data and references

Built on four open datasets:

| Dataset | Role in GADO | License |
| --- | --- | --- |
| **NusaWrites** (Cahyawijaya et al., 2023) | main training data for all three stages | Apache-2.0 |
| **NusaX** (Winata et al., 2022) | three-label sentiment, cross-source testing, lexicon | CC BY-SA 4.0 |
| **code_mixed_jv_id** | testing on Javanese–Indonesian code-mixed sentences | CC BY 3.0 |
| **identifikasi_bahasa** | out-of-domain language ID testing | Apache-2.0 |

Token-level language ID is trained on 150 sentences annotated by the team,
available in `data/annotation/`.

Translation uses IndoBART; sentiment uses IndoBERT and NusaBERT.

## License

Code in this repository is released under the [Apache License 2.0](LICENSE).
The datasets above keep their own licenses, listed in the table — note that
NusaX is CC BY-SA 4.0, which carries a share-alike condition on the data itself.

## About this project

Final project for IF5153 Advanced Natural Language Processing, Institut
Teknologi Bandung — Group 10.

| Part | Developer |
| --- | --- |
| Language identification | Kefas Kurnia Jonathan (13523113) |
| Translation | Muhammad Timur Kanigara (13523055) |
| Sentiment analysis and integration | Raka Daffa Iftikhaar (13523018) |
