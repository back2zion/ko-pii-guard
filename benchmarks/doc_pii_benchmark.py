"""Document-PII recall/precision on synthetic Korean public/childcare sentences.

Data (synthetic values only, see benchmarks/data/doc_pii/README.md):
  v1   pii_eval_v1.jsonl          272 sentences (copied from an internal project)
  v1h  pii_eval_v1_holdout.jsonl  128 sentences (copied from an internal project)
  v2h  pii_eval_v2_holdout.jsonl  192 sentences (fresh holdout; measure once)

Conditions:
  solo-rules   KoreanPIIGuard alone, no model
  solo-ner     KoreanPIIGuard alone, local E5 model
  wrap-rules   internal doc_pii.detect as shipped, KIT_PII_NER=0 (no KR_NAME at all)
  wrap-rules+n doc_pii.detect with a rules-only guard that requests KR_NAME
               (the one-line wrapper change needed to use rule-based names)
  wrap-ner     doc_pii.detect as shipped, with the E5 model
  <any>+ctx    the same, with KoreanPIIGuard(contextual_names=True) (and
               KR_NAME requested, also for wrap-rules+ctx)

Standalone uses the wrapper's entity list (no KR_BRN) plus KR_NAME, and no
post-filter: organization phones/addresses/role mail it masks are counted as
keep violations. The wrapper (app/doc_pii.py under --wrapper-dir, an internal
project) is loaded read-only; nothing from it is copied here.

Scoring follows the internal project's eval script: a mask span is found when at
least half of its non-space characters are masked; a detection is correct
when it overlaps a mask span and no keep span.

Run: uv run --extra ner python benchmarks/doc_pii_benchmark.py --tag before \
        --wrapper-dir <wrapper-project>
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).parent / "data" / "doc_pii"
RESULTS = Path(__file__).parent / "results"
SETS = {"v1": "pii_eval_v1.jsonl", "v1h": "pii_eval_v1_holdout.jsonl",
        "v2h": "pii_eval_v2_holdout.jsonl"}
WRAPPER_ENTITIES = ["KR_RRN", "KR_FRN", "KR_DRIVER_LICENSE", "KR_PASSPORT", "PHONE_NUMBER",
                    "CREDIT_CARD", "KR_ACCOUNT", "EMAIL_ADDRESS", "KR_ADDRESS", "KR_NAME"]


def _chars(text, s, e):
    return {i for i in range(s, e) if not text[i].isspace()}


def evaluate(rows, detect) -> dict:
    gold_mask = defaultdict(lambda: {"n": 0, "found": 0, "full": 0})
    keep = defaultdict(lambda: {"n": 0, "masked": 0})
    pred = defaultdict(lambda: {"n": 0, "correct": 0})
    missed, wrong = [], []
    for r in rows:
        text = r["text"]
        dets = detect(text)
        covered = set()
        for s, e, _ in dets:
            covered |= _chars(text, s, e)
        for g in r["spans"]:
            ch = _chars(text, g["start"], g["end"])
            cov = len(ch & covered) / max(1, len(ch))
            if g["action"] == "mask":
                st = gold_mask[g["type"]]
                st["n"] += 1
                if cov >= 0.5:
                    st["found"] += 1
                    st["full"] += cov >= 1.0
                else:
                    missed.append({"id": r["id"], "type": g["type"], "text": g["text"],
                                   "sentence": text})
            else:
                keep[g["type"]]["n"] += 1
                keep[g["type"]]["masked"] += cov > 0
        for s, e, ent in dets:
            dc = _chars(text, s, e)
            hit_mask = [g for g in r["spans"] if g["action"] == "mask"
                        and dc & _chars(text, g["start"], g["end"])]
            hit_keep = [g for g in r["spans"] if g["action"] == "keep"
                        and dc & _chars(text, g["start"], g["end"])]
            pred[ent]["n"] += 1
            if hit_mask and not hit_keep:
                pred[ent]["correct"] += 1
            else:
                why = ", ".join(sorted({g["type"] for g in hit_keep})) or "no gold span"
                wrong.append({"id": r["id"], "entity": ent, "text": text[s:e],
                              "overlaps": why, "sentence": text})
    tm = sum(v["n"] for v in gold_mask.values())
    tf = sum(v["found"] for v in gold_mask.values())
    tp = sum(v["n"] for v in pred.values())
    tc = sum(v["correct"] for v in pred.values())
    return {
        "total": {"gold_mask": tm, "found": tf, "recall": round(tf / tm, 4) if tm else None,
                  "detections": tp, "correct": tc,
                  "precision": round(tc / tp, 4) if tp else None,
                  "keep_spans": sum(v["n"] for v in keep.values()),
                  "keep_masked": sum(v["masked"] for v in keep.values())},
        "recall_by_type": {k: dict(v) for k, v in sorted(gold_mask.items())},
        "precision_by_entity": {k: dict(v) for k, v in sorted(pred.items())},
        "keep_masked": {k: dict(v) for k, v in sorted(keep.items())},
        "missed": missed, "wrong": wrong,
    }


def load_wrapper(wrapper_dir: Path):
    spec = importlib.util.spec_from_file_location(
        "doc_pii_wrapper", wrapper_dir / "app" / "doc_pii.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sets", default="v1,v1h", help="comma list of v1,v1h,v2h")
    ap.add_argument("--conditions", default="solo-rules,solo-ner,wrap-rules,wrap-rules+n,wrap-ner")
    ap.add_argument("--wrapper-dir", type=Path)
    ap.add_argument("--output", type=Path)
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from ko_pii_guard import KoreanPIIGuard

    conditions = a.conditions.split(",")
    ner = None
    if any(c.removesuffix("+ctx").endswith("ner") for c in conditions):
        from ko_pii_guard.ner import KoreanNER
        ner = KoreanNER.from_pretrained()
    wrapper = load_wrapper(a.wrapper_dir.expanduser()) if any(
        c.startswith("wrap") for c in conditions) else None
    rules_ents = [e for e in WRAPPER_ENTITIES if e != "KR_NAME"]
    detectors = {}
    for c in conditions:
        ctx = c.endswith("+ctx")
        base = c.removesuffix("+ctx")
        if ctx:
            g = KoreanPIIGuard(entities=WRAPPER_ENTITIES, contextual_names=True,
                               ner=ner if base.endswith("ner") else None)
            if base.startswith("solo"):
                detectors[c] = lambda t, g=g: [(f.start, f.end, f.entity) for f in g.analyze(t)]
            else:
                detectors[c] = lambda t, g=g: wrapper.detect(t, g)
            continue
        if c == "solo-rules":
            g = KoreanPIIGuard(entities=WRAPPER_ENTITIES)
            detectors[c] = lambda t, g=g: [(f.start, f.end, f.entity) for f in g.analyze(t)]
        elif c == "solo-ner":
            g = KoreanPIIGuard(entities=WRAPPER_ENTITIES, ner=ner)
            detectors[c] = lambda t, g=g: [(f.start, f.end, f.entity) for f in g.analyze(t)]
        elif c == "wrap-rules":
            g = KoreanPIIGuard(entities=rules_ents)
            detectors[c] = lambda t, g=g: wrapper.detect(t, g)
        elif c == "wrap-rules+n":
            g = KoreanPIIGuard(entities=WRAPPER_ENTITIES)
            detectors[c] = lambda t, g=g: wrapper.detect(t, g)
        elif c == "wrap-ner":
            g = KoreanPIIGuard(entities=WRAPPER_ENTITIES, ner=ner)
            detectors[c] = lambda t, g=g: wrapper.detect(t, g)
        else:
            raise SystemExit(f"unknown condition {c}")
    import ko_pii_guard
    engine = Path(ko_pii_guard.__file__).resolve().parent
    root = Path(__file__).resolve().parents[1]
    report = {"tag": a.tag,
              "engine": str(engine.relative_to(root)) if engine.is_relative_to(root)
              else "external source tree (PYTHONPATH)",
              "sha256": {k: hashlib.sha256((DATA / v).read_bytes()).hexdigest()
                         for k, v in SETS.items() if k in a.sets.split(",")},
              "results": {}}
    for s in a.sets.split(","):
        rows = [json.loads(x) for x in (DATA / SETS[s]).read_text(encoding="utf-8").splitlines()
                if x.strip()]
        for c, det in detectors.items():
            t0 = time.time()
            res = evaluate(rows, det)
            res["seconds"] = round(time.time() - t0, 1)
            report["results"][f"{s}/{c}"] = res
            t = res["total"]
            print(f"{s:4} {c:13} recall {t['recall']:.1%} ({t['found']}/{t['gold_mask']})  "
                  f"precision {t['precision']:.1%} ({t['correct']}/{t['detections']})  "
                  f"keep masked {t['keep_masked']}/{t['keep_spans']}")
    out = a.output or RESULTS / f"doc-pii-{a.tag}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    sys.exit(main())
