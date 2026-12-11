"""Prompt text shared by the TextVQA conditions (see textvqa/prompts.py).

- baseline:     question only.
- rosetta_ocr:  question + OCR words as a flat list, the format the LLaVA-1.5 authors used with
                TextVQA's Rosetta words. It is not our contribution.
"""
SHORT_ANSWER = "Answer the question using a single word or phrase."


def baseline(question: str, **_) -> str:
    return f"{question}\n{SHORT_ANSWER}"


def rosetta_ocr(question: str, ocr_tokens: list[str], **_) -> str:
    ref = ", ".join(ocr_tokens) if ocr_tokens else "none"
    return f"{question}\nReference OCR token: {ref}\n{SHORT_ANSWER}"


CONDITIONS = {"baseline": baseline, "rosetta_ocr": rosetta_ocr}
