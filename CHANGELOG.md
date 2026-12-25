# Changelog

## 0.4.0 — 2026-12-25

- Add opt-in rule-based names in prose, `KoreanPIIGuard(..., contextual_names=True)`
  with `KR_NAME` (`ko_pii_guard.name_rules`). Surname + given name after a role
  word (보호자, 신고자, 위원 …) or before an honorific/person noun (씨, 님, 어린이,
  드림, 앞 …), compound surnames, and two-syllable given-only names with a particle
  in a person context (하준이가, 친구 다은과, 예린의 하원). Works with or without
  the NER model; off by default, so existing behavior is unchanged.
- Add a document-PII benchmark (`benchmarks/doc_pii_benchmark.py`) with two copied
  synthetic sets and a fresh synthetic holdout. Rules-only recall with the
  internal wrapper: 42.2% → 100% (v1), 51.0% → 99.0% (v1 holdout),
  10.7% → 76.8% (fresh holdout, measured once); 0 organization/ordinary-word
  masks added. With E5: 98.6/92.0/95.5% → 100/99.0/96.9%. No false names on the
  name-free KDPII v1 test sentences. See `docs/doc-pii-evaluation.md`.

## 0.3.0 — 2026-12-21

- Load the optional NER model in float32. transformers 5 otherwise runs the
  BF16 E5 checkpoint in BF16, whose CPU results vary by processor and differ
  from the float32 outputs used to train the name context heads and measure
  the published accuracy.
- Order exact cross-type ties in duplicate removal by entity name, as
  Presidio 2.2.366 does, instead of hash-seed-dependent set order.
- Load the default `e5` NER model from its renamed Hugging Face repository
  `Prakani-Harness/korean-pii-e5-base` at the same pinned revision. Offline
  loading still finds snapshots cached under the previous
  `FrameByFrame/korean-pii-e5-base` ID, and name context checkpoints recorded
  with that ID remain accepted.
- Batch CSV masking across bounded groups of rows, accept cells beyond Python's
  default 128 KiB CSV limit, and clean mode-0600 staging files after catchable
  POSIX interrupts. Preserve the previous per-row output across mixed-field
  equivalence checks; record separate 10k/100k synthetic throughput results.
- Cache deterministic JSON key masking within one input and retain the
  uncached path for optional NER. Record same-input speed and nested JSON
  invariant checks separately from detection accuracy.
- Evaluate a preselected, disjoint Kiii² synthetic reserve once after fixing
  the source, and the full official KDPII v1 test split with one malformed
  annotation row excluded explicitly. Neither public dataset shows a prose
  detection improvement over the pinned baseline; real business holdout
  approval remains pending.
- Mask complete JSON documents and CSV tables from the offline CLI, including
  leading UTF-8 BOMs and multiline CSV fields. Keep output atomic and mode 0600.
- Recognize explicit Korean business and snake_case schema fields in JSON/CSV.
  Add opt-in `--strict-fields` for full-value masking when the schema is
  authoritative, with nested-field inheritance and typed-negative diagnostics.
- Separate plain-text exact-span evaluation from whole-field structured
  masking and speed measurements. Record source/corpus/scorer hashes, private
  holdout validation, synthetic finance transformations and hard negatives.
- Fuzz default and strict nested JSON masking for shape, offsets, non-mutation
  and key-collision behavior; compare optional NER models without promoting
  a lower-accuracy default.
- Reuse explicit JSON field context for domestic `82` phone numbers and
  source-backed account/card collisions; mask a complete 13–19-digit value in
  an explicit card field even when its check digit is mistyped.
- Replace repeated account-context regex scans with equivalent string searches.
  Preserve the independent exact-span scores while improving synthetic
  repeated-number throughput; record mixed-document timing separately.
- Add a privacy-preserving local corpus comparator with split-overlap checks,
  frozen mode-0600 inputs, per-type accuracy and masking coverage, timing, and
  an optional pinned local name/address NER profile.
- Limit source distributions to runtime code and Markdown documentation,
  excluding research datasets and model artifacts. Reject unexpected or
  duplicate wheel entries and links in source archives during release checks;
  compare wheel runtime modules byte-for-byte with the checkout.
- Resolve incidental Luhn/card collisions for two documented 13-digit account
  layouts when the matching bank and an explicit account label precede the value.
  On a fixed 600-case synthetic development set, exact account classification
  improves from 528/600 to 600/600; full masking remains 600/600. Add a
  reproducible card-label and 16-digit-card negative regression to CI.
- Add an offline CLI for UTF-8 text and JSONL masking, privacy-safe text reports,
  and check exit codes. Complete screening before replacing an output file or
  writing to stdout; reject malformed JSONL and duplicate/colliding keys.
- Add `mask_json`, lazy `mask_many`, and `mask_with_details` with output offsets
  and metadata that omits raw values. JSON schema labels provide bounded context.
- Fix custom NER generators being consumed during validation and silently
  dropping findings. Validate public API input types and avoid a second NER
  pass in the Guardrails validator.
- Skip torch-dependent research tests when the optional `ner` extra is absent.

- Complete the interrupted KDPII heldout evaluation for the multisource-v2 `selective:addition=1.0:removal=0.9999` checkpoint, then retract an earlier, incorrect operational decision to ship it anyway. That policy only strips existing baseline spans above a 0.9999 confidence of being a non-name (it never adds a span the baseline missed); on this heldout it is identical to the original E5 baseline on KDPII (F1 85.71%/71.28%, unchanged) and KLUE WikiTree (418/418, unchanged), and introduces one KLUE NSMC regression ("가르시아", incorrectly stripped). Net effect is zero gain plus one regression, so the automatic gate's `quality_gate_passed: false` was correct and the checkpoint is not promoted; the original "0.13→0.86" improvement claim compared this policy against a different, already-rejected candidate's numbers rather than its actual baseline. See the retraction in [name-multisource-v2.md](docs/name-multisource-v2.md#운영-배포-결정--철회-원래-승인은-틀린-비교에-근거함).
- Fix five v9 missed names and two false spans with exact masking regressions. Reject v10 after a fresh evaluation loses a correct name; adopt opt-in v11 with preserved decoders, an expanded filter and hard-example replay. All 1,391 tests pass; 3,222 historical correct spans are preserved with no new false span. New synthetic evaluation retains all 211 correct spans and reduces FP19→17; FN23/FP17 remain. Add CI per-span gates and document the rejected runs.

- Fix the six known v7 missed names and four false spans as ten named Red/Green contracts; original evaluation now TP234/FP0/FN0 and all 1,381 integration tests pass.
- Reject v8 for losing one previously correct name; preserve the original v7 rescue and add the refined decoder in opt-in v9. Freeze a new evaluation and CI per-span gates: all 228 correct spans preserved, no new false span, TP/FP/FN 228/3/6 to 229/2/5. Document the five different remaining misses and two false spans.

- Close all nine known v6 misses with named Red/Green exact-span and masking tests. Add an opt-in v7 rescue head while preserving v6 decoder/filter weights and accepted spans; all 1,366 tests pass.
- Freeze a separate v7 evaluation and enforce per-span nonregression in CI: preserve 224 correct spans with no new false span; TP/FP/FN improves 224/4/10 to 228/4/6. Retain the remaining six new misses and four existing false spans in the report.

- Add an opt-in learned non-person candidate filter with byte-identical v3 name decoder weights; preserve all 225 baseline-correct spans on a new 192-sentence evaluation while reducing false-positive spans from 8 to 0 (9 existing misses remain).
- Reject v4/v5 recall regressions; add exact-span/masking contracts, strict per-span CI gates and frozen evaluation provenance. Full optional-model integration: 1,354 tests passed.

- Fix the remaining v2 error sentences as 26 named Red/Green regression tests; train an opt-in v3 head with all inspected v2 data explicitly retired into development, and evaluate a separately frozen 280-sentence synthetic split after checkpoint selection. Preserve remaining false positives and misses in the evaluation report.
- Train and validate opt-in name context head v2 with single-character, filename, multiple-person and common-word contrast examples; close the 21 known v1 misses and seven regressions without changing their gold annotations.
- Preserve v1 and inspected data as development history; add new split-separated v2 evaluation, explicit checkpoint selection provenance and CI acceptance gates.
- Add an experimental opt-in character name decoder, reproducible local training, a split-separated synthetic evaluation and a recent Korean de-identification research review; retain the default E5 decoder because regressions remain.
- Apply the explicit non-person owner field veto consistently to contextual model predictions.
- Correct the name-field corpus's prose-name annotation, preserving v1 and historical reports.
- Preserve complete middle-dot names in explicit person fields and separate tab/multiple-space honorifics; add before/after boundary regression reports.
- Reject malformed custom NER result objects and nonnumeric/boolean confidence values explicitly.
- Add a product requirements document with quality contracts and development priorities.
- Document the KR_NAME span contract and keep small name/address diagnostics out of README accuracy claims.
- Add a frozen synthetic name-context contrast evaluation and benchmark-only lexicon score ablation before considering retraining.
- Add opt-in KR_NAME and KR_ADDRESS; keep the default nine identifier entities unchanged.
- Add explicit name fields, bounded road/lot address grammar, reference parentheses and wrapped address lines.
- Separate detection from replacement with the optional should_mask callback; preserve name detection in filenames.
- Add a business Korean boilerplate corpus and a separate optional-NER CI job.
- Add optional local contextual name/address NER with pinned safetensors, offline loading by default and overlapping windows for long documents.
- Preserve one name character and mask all address letters/digits in partial masking.
- Add independent name/address fixture annotations, per-track exact-span and actual full-masking evaluation, including common-word/name contrasts.
- Add documented four-group account candidates with mandatory local context; correct the NH synthetic layout.
- Fix Korean labels touching account numbers and Korean particles following emails/cards.
- Reject short numeric codes, ASCII token fragments, misleading bank words and cross-sentence context.
- Normalize identifier typography and interior invisible characters while preserving original offsets.
- Check RRN/FRN calendar dates without losing explicitly labeled mistyped identifiers.
- Use Presidio validators with O(n log n) deduplication/overlap handling; render masks directly.
- Fully mask spans longer than 1,000 characters and preserve separators between adjacent findings.
- Disable public-suffix network fetching; propagate regex timeouts instead of silently skipping rules.
- Add source-backed format documentation, curated regression cases, external evaluation and reproducible performance reports.
- Add benchmark failure gates to CI and derive the package version from installed metadata.

## 0.2.0 — 2026-10-09

- Add KR_ACCOUNT for hyphenated bank accounts and context-required 10–14-digit runs.
- Keep existing identifiers ahead of account candidates, including account-only queries.
- Reject date-shaped candidates, identifier fragments, and conflicting nearby labels.
- Keep three account digits visible in partial masking.
- Add representative bank-layout generators, exact-span recall, and expanded negative cases.
- Migrate development, CI, and package builds to uv; commit uv.lock.

## 0.1.0 — 2026-10-08

- First release: Korean PII detection and masking on top of Microsoft Presidio.
- Entities: KR_RRN, KR_FRN, KR_BRN, KR_DRIVER_LICENSE, KR_PASSPORT, PHONE_NUMBER, EMAIL_ADDRESS, CREDIT_CARD.
- Korean context-word booster, Korean mobile pattern, false-positive rules for bare digit runs.
- Optional Guardrails AI validator (`back2zion/korean_pii`).
