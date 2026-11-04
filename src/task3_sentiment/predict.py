"""Task 3 - Sentiment Analysis. Owner: Orang C (13523018).

Contract: project-spec.md section 6.2.

STUB: returns a fixed uninformative prediction. Replace the body of
classify() once models/task3/ is trained; keep the signature and output
keys unchanged. lang="ind" uses the C-ind model, any other lang uses C-local.
"""

IS_STUB = True

LABELS = ["negative", "positive"]


def classify(text: str, lang: str = "ind") -> dict:
    probs = {"negative": 0.5, "positive": 0.5}
    label = max(probs, key=probs.get)
    return {"label": label, "confidence": probs[label], "probs": probs}
