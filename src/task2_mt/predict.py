"""Task 2 - Machine Translation (local language -> Indonesian). Owner: Orang B (13523055).

Contract: project-spec.md section 5.2.

STUB: returns the source sentence unchanged (the copy-input baseline).
Replace the body of translate() once models/task2/ is trained; keep the
signature and output keys unchanged.
"""

IS_STUB = True

SUPPORTED_LANGS = {"jav", "sun", "min"}


def translate(text: str, src_lang: str) -> dict:
    if src_lang not in SUPPORTED_LANGS:
        raise ValueError(f"src_lang '{src_lang}' not supported by MT, expected one of {sorted(SUPPORTED_LANGS)}")
    return {"translation": text, "model": "stub-copy-input"}
