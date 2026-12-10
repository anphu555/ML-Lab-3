# Design: layout OCR prompting on LLaVA v1

Status: implemented 2026-12-10. Not yet run on a GPU.

## Question and conditions

Does OCR text with its layout help LLaVA v1 answer TextVQA? Same model, questions, decoding and scoring
rule in every condition. Only the prompt changes.

| Condition | OCR source | Format | Compared with | Measures |
| --- | --- | --- | --- | --- |
| `baseline` | none | question only | | |
| `rosetta_ocr` | Rosetta (in TextVQA) | flat list | `baseline` | prior work's trick |
| `easyocr_flat` | EasyOCR | flat list | `rosetta_ocr` | OCR engine |
| `layout_ocr` (ours) | EasyOCR | lines + positions | `easyocr_flat` | **layout, our contribution** |

`easyocr_flat` and `layout_ocr` use the same words and the same header. With no words, every OCR condition
writes `none`. `easyocr_flat` keeps EasyOCR's own order, so `layout_ocr` vs `easyocr_flat` measures grouping,
reading order and position tags together.

    flat:    {question}\nReference OCR token: STOP, MAIN ST\n{short answer instruction}
    layout:  {question}\nReference OCR token:\n- [top-left] STOP\n- [bottom-right] MAIN ST\n{short answer instruction}

## Shapes considered

**A. Port the old code: OCR inside the LLaVA run.** Rejected.
- Two GPU processes would append to one `ocr_cache.jsonl`.
- The cache is keyed by image only and holds filtered lines, so a new `min_confidence` silently reuses old results.
- EasyOCR would share an environment with the pinned `transformers==4.37.2`.

**B. OCR once into a file; build prompts from the file.** Chosen. The OCR file has one writer, LLaVA runs
only read it, and thresholds apply when the prompt is built, so tuning needs no new OCR pass.

    images --ocr_precompute.py--> ocr_<split>.jsonl --ocr_layout.py + prompts.py--> prompt --run_textvqa_v1.py--> answers

## Modules (all in textvqa/)

```python
# ocr_precompute.py: the only file that imports easyocr. Resumable.
# Row: {"image_id", "width", "height", "seconds", "words": [{"text", "conf", "x0", "y0", "x1", "y1"}]}
def main(questions: Path, image_dir: Path, out: Path) -> None: ...

# ocr_layout.py: pure functions, no GPU, no I/O. Owns the frozen thresholds.
MIN_CONFIDENCE = 0.3
GAP_FACTOR = 1.5
class Word(TypedDict): text: str; conf: float; x0: float; y0: float; x1: float; y1: float
class Line(NamedTuple): text: str; position: str          # e.g. "top-left"
def keep(words: list[Word]) -> list[Word]: ...            # confidence filter
def to_lines(words: list[Word], width: int, height: int) -> list[Line]: ...

# prompts.py: the only place that knows the condition names. Imports SHORT_ANSWER from src/old/prompts.py.
# build_prompt("baseline", ...) must equal the string sent today.
CONDITIONS = ("baseline", "rosetta_ocr", "easyocr_flat", "layout_ocr")
def build_prompt(condition: str, question: dict, ocr: dict | None) -> str: ...
```

Changes to existing files:
- `run_textvqa_v1.py`: add `--condition` (default `baseline`) and `--ocr-file` (loaded once). Save the real
  condition name. Stop if a resumed file holds a different prompt for the same question.
- `run_two_gpus.py`: pass both flags through. The notebook uses `--name val_<condition>`.
- `src/old/`: unchanged, kept as the record of the LLaVA-1.5 appendix.

## Grouping fix

Keep the existing split at large horizontal gaps (commit b38c5cd).

The old row test uses only the incoming word's height, so a tall word swallows small text beside it
(`small2 HUGE`). New rule: join the nearest row if the centres differ by at most half of
`min(word height, row median height)`.

## Decisions (accepted by the user, 2026-12-10)

- All four conditions are compared on `questions_2000.jsonl`. The baseline also covers all 5,000 (separate notebook).
- OCR results are committed to `outputs/ocr/`, so nobody has to rerun OCR.

## Changes made while implementing (not yet reviewed by the team)

- EasyOCR reads the PIL-decoded RGB image, not the file path, so image rotation is handled as in LLaVA's input.
- `keep()` also caps the OCR text at 1,200 tokens, dropping the least confident words first, so a dense page
  cannot overflow v1's 2,048-token context.
- OCR runs in the same notebook, before LLaVA, as its own process.
- `score_textvqa.py` is unchanged. The new `compare_textvqa.py` scores all conditions on the same questions, with
  bootstrap intervals for each paired difference.

## Risks to check on train50, before freezing

1. **Answer style.** v1 may answer in sentences, which exact match scores 0. An OCR prompt may also change
   answer length, so report `contains` and average words beside VQA accuracy for every condition.
2. **Prompt length.** 576 image tokens + prompt + 64 new tokens must fit v1's 2048 context.
3. **50 questions cannot rank settings.** Use them to catch breakage; keep the defaults unless clearly wrong.

## Order of work

1. `ocr_layout.py` + `prompts.py`, checked locally with fake boxes.
2. `ocr_precompute.py`, run on Kaggle for train50 and val.
3. Runner, launcher and notebook changes; all four conditions on train50. Read ~10 real layouts by eye.
4. Fix the answer rule and freeze thresholds and wording.
5. Four conditions on val, then bootstrap CI and paired test.
