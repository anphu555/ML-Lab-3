"""Prompt conditions compared in the experiment. Same model, same questions, only the prompt changes.

- baseline:     question only (zero-shot LLaVA).
- rosetta_ocr:  question + the Rosetta OCR tokens bundled with TextVQA. This is how the
                LLaVA-1.5 authors evaluated TextVQA ("Reference OCR token: ..."), so it is
                a re-implementation of THEIR trick, not our contribution.
- layout_ocr:   OUR proposal: tokens from a modern OCR engine (src/ocr.py), kept as lines
                in reading order with coarse positions (top/middle/bottom, left/center/right),
                so the model knows WHERE each piece of text is.

TODO (L3-improve): finalise the layout_ocr wording on ~50 questions from the TRAIN split
(never tune on the evaluation subset), then freeze it before running the 1,000-question eval.
"""
SHORT_ANSWER = "Answer the question using a single word or phrase."


def baseline(question: str, **_) -> str:
    return f"{question}\n{SHORT_ANSWER}"


def rosetta_ocr(question: str, ocr_tokens: list[str], **_) -> str:
    ref = ", ".join(ocr_tokens) if ocr_tokens else "none"
    return f"{question}\nReference OCR token: {ref}\n{SHORT_ANSWER}"


def layout_ocr(question: str, ocr_lines: list[dict], **_) -> str:
    if not ocr_lines:
        return baseline(question)
    lines = "\n".join(f"- [{l['position']}] {l['text']}" for l in ocr_lines)
    return f"{question}\nText detected in the image (reading order, with position):\n{lines}\n{SHORT_ANSWER}"


CONDITIONS = {"baseline": baseline, "rosetta_ocr": rosetta_ocr, "layout_ocr": layout_ocr}
