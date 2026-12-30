# ko-pii-guard

**Mask Korean personal information before it reaches an LLM, a RAG index or your logs.**
Rules catch resident/foreigner/business registration, driver's license and passport numbers,
phones, emails, cards and bank accounts — and an optional local model also catches
**Korean person names in running text** (`이상 씨가 왔습니다` vs. `이상 없습니다`).
Built on [Microsoft Presidio](https://github.com/microsoft/presidio), with its Korean recognizers,
Korean phone ranges and Korean context words already configured.

For Korean development teams that screen prompts, documents and logs in LLM and RAG pipelines.

```bash
pip install ko-pii-guard
```

```python
from ko_pii_guard import KoreanPIIGuard

guard = KoreanPIIGuard()
guard.mask("주민번호 900101-1234567, 연락처 010-0000-0000")
# '주민번호 <KR_RRN>, 연락처 <PHONE_NUMBER>'
```

Names in sentences are opt-in. The `ner` extra and pinned model download are available from
0.3.0; see [setup](#experimental-names-and-addresses-in-sentences).

```python
from ko_pii_guard import SUPPORTED_ENTITIES, KoreanPIIGuard
from ko_pii_guard.ner import KoreanNER

guard = KoreanPIIGuard(entities=SUPPORTED_ENTITIES, ner=KoreanNER.from_pretrained())
guard.mask("이상 씨가 서류를 제출했습니다.")  # '<KR_NAME> 씨가 서류를 제출했습니다.'
```

**Name detection accuracy** — public KDPII v1 conversational test set, 4,890 sentences,
176 name spans, exact span and type:

| Setting | F1 | Precision | Recall | Names fully masked | Name-free sentences flagged |
|---|---:|---:|---:|---:|---:|
| Optional local NER (E5, threshold 0.9) | **86.88%** | 89.22% | 84.66% | 159/176 | 8/4,722 |
| Rules only (default) | 0% | 0% | 0% | 1/176 | — |

Source: [`kdpii-full-test-e5-accuracy-2026-10-14.json`](https://github.com/back2zion/ko-pii-guard/blob/main/benchmarks/results/kdpii-full-test-e5-accuracy-2026-10-14.json),
[`kdpii-full-test-rules-accuracy-2026-10-14.json`](https://github.com/back2zion/ko-pii-guard/blob/main/benchmarks/results/kdpii-full-test-rules-accuracy-2026-10-14.json);
method in [evaluation](https://github.com/back2zion/ko-pii-guard/blob/main/docs/evaluation.md). This is public conversational data, not business
documents: accuracy on your own records is not verified. Identifier accuracy is under
[Accuracy](#accuracy--default-identifier-profile).

[한국어 안내](#한국어-안내) · [Product requirements](https://github.com/back2zion/ko-pii-guard/blob/main/docs/PRD.md) ·
[Account-format sources](https://github.com/back2zion/ko-pii-guard/blob/main/docs/account-format-sources.md) · [Changelog](https://github.com/back2zion/ko-pii-guard/blob/main/CHANGELOG.md)

## Why

Presidio already includes recognizers for Korean identifiers (resident registration, foreigner registration, business registration, driver's license, and passport numbers). Using them for Korean text still takes several non-obvious steps:

- The Korean recognizers are **disabled by default**.
- They are registered for language `ko`, which needs a separately configured NLP engine.
- The phone recognizer's default regions **do not include KR**. Even with KR enabled, `python-phonenumbers` rejects some `010-XXXX` ranges as invalid, so some real-format mobile numbers slip through.
- Context-word boosting needs tokens from an NLP engine. Without a Korean model, Korean context words such as `주민번호` or `여권번호` never raise confidence. The RRN and phone recognizers also have English-only context lists.

`ko-pii-guard` wires these together:

- It enables the Korean recognizers with a lightweight no-op NLP engine. No spaCy model is needed.
- It adds a Korean mobile pattern.
- It adds a Korean context-word booster.
- It checks Korean labels, sentence boundaries, identifier conflicts, and account layouts.
- It handles Korean particles after emails/cards and Unicode variations while returning original offsets.

## Install

```bash
pip install ko-pii-guard
pip install "ko-pii-guard[guardrails]"   # optional Guardrails AI validator
```

Requires Python 3.10+.
The locked `guardrails-ai` 0.11.0 dependency declares Python `<3.14`, so use
Python 3.10–3.13 for the optional Guardrails integration. The core package and
local NER extra were also verified on Python 3.14.

## Usage

```python
from ko_pii_guard import KoreanPIIGuard

guard = KoreanPIIGuard()  # score_threshold=0.4

guard.analyze("사업자등록번호 123-45-67891 입니다")
# [Finding(entity='KR_BRN', start=8, end=20, score=1.0, text='123-45-67891')]

guard.contains_pii("오늘 매출은 1,234,567원입니다")
# False

guard.mask("주민번호 900101-1234567", style="tag")  # '주민번호 <KR_RRN>'
guard.mask("주민번호 900101-1234567", style="partial")  # '주민번호 900101-*******'
guard.mask("연락처 010-0000-0000", style="partial")  # '연락처 010-****-****'
guard.mask("연락처 010-0000-0000", style="stars")  # '연락처 *************'

# Screen structured records with field context.
record = {"name": "이상", "phone": "010-1234-5678", "count": 2}
name_guard = KoreanPIIGuard(entities=["KR_NAME", "PHONE_NUMBER"])
name_guard.mask_json(record)
# {'name': '<KR_NAME>', 'phone': '<PHONE_NUMBER>', 'count': 2}

# Obtain original and masked-output offsets from a single scan.
result = guard.mask_with_details("연락처 010-1234-5678")
# result.text == '연락처 <PHONE_NUMBER>'
# result.redactions[0].output_start / output_end locate the tag.

# Reuse one guard for a lazy stream of independent documents.
list(guard.mask_many(["연락처 010-1234-5678", "개인정보 없음"]))

KoreanPIIGuard(entities=["PHONE_NUMBER", "EMAIL_ADDRESS"])  # detect only some types
```

### Local files and JSON Lines

The checkout adds an offline command-line tool. For a development checkout,
run the same commands with `uv run --frozen ko-pii-guard` after `uv sync --frozen --extra dev`.

```bash
ko-pii-guard mask input.txt -o masked.txt
ko-pii-guard mask customers.jsonl --format jsonl --entity KR_NAME --entity PHONE_NUMBER -o masked.jsonl
ko-pii-guard mask customers.csv --format csv --entity KR_NAME --entity PHONE_NUMBER -o masked.csv
ko-pii-guard mask customers.csv --format csv --entity KR_NAME --ner -o masked.csv
ko-pii-guard mask customers.json --format json --entity KR_NAME -o masked.json
ko-pii-guard mask customers.csv --format csv --entity KR_NAME --strict-fields -o masked.csv
ko-pii-guard analyze input.txt       # JSON: type, score, offsets; no raw values
ko-pii-guard check input.txt         # exit 0: no finding; 1: PII found; 2: error
```

Input/output default to stdin/stdout (`-`). Text mode scans the complete input,
including line boundaries. JSON and JSONL modes scan string keys, string values and integer
identifiers; common fields such as `name`, `address`, `rrn` and `account_number`
supply Korean label context. Explicit Korean fields including `고객명`, `휴대폰번호`,
`이메일주소` and `은행계좌번호` also supply that context. Names and addresses still
require explicit `--entity` selection. Masked integers become strings. Invalid
JSON, duplicate keys, masked key collisions, floating-point values in explicit
PII fields and screening failures
produce exit code 2. Store identifiers as strings or integers; floating-point JSON
numbers can lose digits before screening. File output is replaced
only after a full successful run, with permissions `0600`; stdout is buffered until
screening completes. Keep an original backup if you subsequently move or replace it.
Common schema keys such as `person_name`, `phone_no`, `bank_account_no`,
`card_no`, `passport_no` and `foreigner_reg_no` are also recognized as
explicit fields.
`--strict-fields` on JSON, JSONL or CSV masks every nonblank string or integer
in a selected explicit PII field even if its format is malformed or unusual. This can also
mask status values such as `"없음"` in those fields, so use it when the schema
itself is authoritative. Nested objects and lists under that field inherit its
type unless a child field has its own explicit PII type. Other fields still
use normal detection. Nulls and booleans stay unchanged; floating-point values
in explicit PII fields raise an error. The chosen `--style` still controls how
the selected value is masked, including partial masking if requested.
JSON mode accepts one complete document, including pretty-printed multiline input;
JSONL mode accepts one document per line for large collections. Both accept a UTF-8
BOM at the start of the file.
Explicit `email`/`emailAddress` fields mask their whole value when it contains
an address on an internal or unlisted domain, including display names or lists;
this does not broaden email matching in general prose.
With `KR_NAME` selected, explicit `firstName`/`lastName` and similar name-part
fields provide name context. A single Hangul syllable in an explicit name field
is fully masked, including with `partial` style.
CSV mode requires a unique, nonempty header for every column and the same field count
in each row. Column names provide the same context as JSON field names; quoted
multiline fields are supported. A UTF-8 BOM before the first header is accepted.
`analyze` and `check` currently accept text mode only. The analyzer scores are
heuristics, not calibrated probabilities.
The optional `--ner` flag loads the pinned E5 name/address model from the local
cache and requires `--entity KR_NAME` or `--entity KR_ADDRESS`. Download it once
with `python -m ko_pii_guard.ner --download` after installing the `ner` extra.
`--ner-model kcelectra` is available for local comparisons; E5 remains the default.
`--ner-threshold` defaults to 0.9. No model files are fetched during CLI masking.
For an annotated local comparison of complete JSON fields, see the
[structured corpus evaluator](https://github.com/back2zion/ko-pii-guard/blob/main/docs/structured-evaluation.md). It reports masking
accuracy without timing or exporting record values.

### Guardrails AI

```python
from guardrails import Guard
from ko_pii_guard.guardrails_validator import KoreanPII

guard = Guard().use(KoreanPII(on_fail="fix"))
guard.validate("주민번호 900101-1234567 확인 부탁드립니다").validated_output
# '주민번호 <KR_RRN> 확인 부탁드립니다'
```

Guardrails AI sends usage telemetry unless it is disabled. To turn it off, run `guardrails configure --disable-metrics` or put `enable_metrics=false` in `~/.guardrailsrc`. `ko-pii-guard` adds no network calls of its own (see the offline-use note below).

## Supported entities

| Entity | What | Source |
|---|---|---|
| `KR_RRN` | Resident registration number (주민등록번호) | Presidio, checksum for pre-2020 numbers |
| `KR_FRN` | Foreigner registration number (외국인등록번호) | Presidio |
| `KR_BRN` | Business registration number (사업자등록번호) | Presidio, checksum |
| `KR_DRIVER_LICENSE` | Driver's license number (운전면허번호) | Presidio. Bare 12-digit runs need Korean context (this package) |
| `KR_PASSPORT` | Passport number (여권번호) | Presidio. Needs Korean context such as `여권번호` |
| `PHONE_NUMBER` | Korean phone numbers | Presidio (`KR` region) plus a Korean mobile pattern (this package) |
| `EMAIL_ADDRESS` | Email | Presidio |
| `CREDIT_CARD` | Card number | Presidio, Luhn check |
| `KR_ACCOUNT` | Korean bank account number (계좌번호) | 10–14 digits; generic 3-group candidates plus documented 4-group layouts. Bare and 4-group values require preceding Korean context |
| `KR_NAME` (experimental, opt-in) | Personal name (이름) | Explicit person fields; optional local NER for names inside sentences |
| `KR_ADDRESS` (experimental, opt-in) | Korean street/lot address (주소) | Administrative hierarchy or an address field, street/lot number and bounded unit details; optional local NER |

Health insurance numbers are not covered. Account and address detection recognizes
candidates; it does not verify bank ownership, account validity or address existence.

### Experimental names and addresses in sentences

The default profile keeps the nine identifier types above. Names and addresses
are under development and require explicit opt-in, including when a NER backend
is supplied. Their current evaluations are development regressions, not evidence
of production accuracy:

```python
from ko_pii_guard import DEFAULT_ENTITIES, KoreanPIIGuard

guard = KoreanPIIGuard(entities=[*DEFAULT_ENTITIES, "KR_NAME", "KR_ADDRESS"])
guard.mask("성명: 이상")  # '성명: <KR_NAME>'
```

This rule profile recognizes explicit fields, including rare surnames, compound
surnames and Unicode names. It also recognizes complete Korean road/lot addresses.
A bare place name such as `서울` is not a full address.

For general prose, enable the optional **local contextual NER** backend. Name length
or a surname list cannot distinguish `이상 없습니다` from `이상 씨가 왔습니다`.

Without a model, `contextual_names=True` (included since 0.4.0, off by default) adds rules for
names next to explicit cues: a role word or honorific (`보호자 김민준의`, `이상 씨가`),
compound surnames, and given-only names with a particle in a person context
(`친구 다은과`, `예린의 하원`). It uses common name syllables and an ordinary-word
list, so it misses names without such cues and can still mistake an unusual word
in a person position; see [document PII evaluation](https://github.com/back2zion/ko-pii-guard/blob/main/docs/doc-pii-evaluation.md).

```python
guard = KoreanPIIGuard(entities=[*DEFAULT_ENTITIES, "KR_NAME"], contextual_names=True)
guard.mask("알림장: 하윤은 오후에 친구 채원과 놀았어요.")
# '알림장: <KR_NAME>은 오후에 친구 <KR_NAME>과 놀았어요.'
```
The `ner` extra is included since 0.3.0 (`pip install "ko-pii-guard[ner]"`). From a checkout:

```bash
uv sync --frozen --extra dev --extra ner
uv run python -m ko_pii_guard.ner --download
```

```python
from ko_pii_guard import SUPPORTED_ENTITIES, KoreanPIIGuard
from ko_pii_guard.ner import KoreanNER

guard = KoreanPIIGuard(entities=SUPPORTED_ENTITIES, ner=KoreanNER.from_pretrained())
guard.mask("이상 없습니다.")  # '이상 없습니다.'
guard.mask("이상 씨가 서류를 제출했습니다.")  # '<KR_NAME> 씨가 서류를 제출했습니다.'
guard.mask("소망 씨가 내일 방문합니다.")  # '<KR_NAME> 씨가 내일 방문합니다.'
guard.mask("새해 소망을 적어 주세요.")  # '새해 소망을 적어 주세요.'
```

Setup explicitly downloads pinned model weights (about 555 MB); model loading is
offline by default and document text stays local. This checkout uses CPU PyTorch.
NER is more expensive than the default rules: create and reuse the model once.
Long inputs use overlapping token windows. Model confidence is not a calibrated
probability. See [sources and model license declarations](https://github.com/back2zion/ko-pii-guard/blob/main/docs/name-address-sources.md),
[name span annotation contract](https://github.com/back2zion/ko-pii-guard/blob/main/docs/name-span-contract.md), and
[technical regression evaluation](https://github.com/back2zion/ko-pii-guard/blob/main/docs/name-address-evaluation.md) for scope and limits.
The default model is `Prakani-Harness/korean-pii-e5-base` (formerly
`FrameByFrame/korean-pii-e5-base`; snapshots cached under that name still load) at a fixed revision. We do
not apply its model card's suffix-removal heuristic: characters such as `은` can
belong to the name itself. Explicit non-person fields and missing-value markers
veto model predictions; address predictions need a numeric component. Filename
context does not suppress names: `김철수_이력서.pdf` contains a detectable name.

An opt-in [contextual name model v11](https://github.com/back2zion/ko-pii-guard/blob/main/artifacts/name-context-v11/README.md)
is preserved for reproducing the synthetic regression experiments. **It is not
recommended as an improvement for general prose:** an external KLUE sample
showed lower accuracy than the original E5 runtime.

| Previously inspected KLUE sample: 1,000 sentences, 908 names | Exact F1 | False spans | Missed exact spans | Names not fully covered |
|---|---:|---:|---:|---:|
| Original E5, threshold 0.9 | 85.05% | 126 | 143 | 96 |
| Contextual v11 | 73.75% | 179 | 273 | 255 |

These are separate measurements: an incorrect boundary can still cover the
whole name. Coverage here was calculated from predicted span unions. See the
[external report](https://github.com/back2zion/ko-pii-guard/blob/main/benchmarks/results/name-span-v1-external.json). This sample
is now development data and cannot establish the generalization of subsequent
changes. The new [real-text and character-boundary experiment](https://github.com/back2zion/ko-pii-guard/blob/main/docs/name-generalization-v1.md)
separates training, selection, fresh evaluation, and actual masking checks.

The new LoRA/character candidate **failed the adoption gate**. With the candidate
and cutoff frozen before evaluation, results were:

| Evaluation | Original E5 → candidate exact F1 | False spans | Names not fully masked |
|---|---:|---:|---:|
| Fresh KLUE, 999 sentences / 876 names | 84.58% → 89.14% | 138 → 99 | 80 → 73 |
| KDPII, 500 sentences / 18 `PS_NAME` names | 85.71% → 22.52% | 2 → 116 | 2 → 0 |

One training-overlap sentence was excluded from the original 1,000 KLUE IDs
before inference, without replacement. KLUE still had 12 previously masked names
newly exposed. KDPII had 101 non-person sentences incorrectly masked versus one
for E5. These name-only experiments use guard `score_threshold=0.0` (the library
default is 0.4); they do not describe default-setting accuracy. The candidate is
not promoted. See the [full results and gate](https://github.com/back2zion/ko-pii-guard/blob/main/docs/name-generalization-v1.md).
The completed integration run passed 1,726 tests; model-quality gates are separate.
The [multisource experiment](https://github.com/back2zion/ko-pii-guard/blob/main/docs/name-multisource-v2.md) separates whole-span evidence
from character coverage and requires every development source to pass before
opening a fresh evaluation split. All 40 policies using the fixed LoRA weights
failed that gate. A separate head trained with conversational data also failed
all 20 initial policies. Of 20 further selective policies, one
(`selective:addition=1.0:removal=0.9999`) passed development and
actual-inference replay, but its completed fresh heldout evaluation shows it is
**not an improvement and is not adopted**. This policy only strips existing
baseline spans above a 0.9999 confidence that they are not names
(`addition_threshold=1.0` means it never adds a span baseline did not already
find, so it cannot fix missed names). On the 1,992-sentence KDPII heldout its
output is **identical** to the original E5 baseline (`PS_NAME` F1 85.71% both,
`PS_NAME+PS_NICKNAME` F1 71.28% both — no spans were stripped there) and KLUE
WikiTree is unchanged (418/418). On KLUE NSMC it incorrectly strips one
previously correct name ("가르시아", a foreign surname already gold-tagged
`PS` in KLUE-NER), a regression with no offsetting gain anywhere. The
automatic release gate correctly rejects it
(`quality_gate_passed: false` in
[`name-multisource-v2-release-decision.json`](https://github.com/back2zion/ko-pii-guard/blob/main/benchmarks/results/name-multisource-v2-release-decision.json));
an earlier draft of this README incorrectly described a human override
shipping this checkpoint anyway, based on comparing it against a different,
already-rejected candidate's numbers instead of against the baseline it is
actually evaluated against. That override is retracted: the checkpoint
([`artifacts/name-multisource-v2-verified`](https://github.com/back2zion/ko-pii-guard/blob/main/artifacts/name-multisource-v2-verified))
is **not promoted**, and the shipped default stays the original E5 baseline.
See [the retraction](https://github.com/back2zion/ko-pii-guard/blob/main/docs/name-multisource-v2.md#운영-배포-결정-게이트-통과가-아닌-사람의-승인-철회)
for what was wrong and why. These experiments are name-only at guard threshold
0.0 (default 0.4). Upstream E5 training exposure has not been independently
audited. General prose name-recognition errors remain unresolved; passing
software tests does not imply model accuracy.

To reproduce v11 explicitly:

```python
ner = KoreanNER.from_pretrained(name_context_path="artifacts/name-context-v11")
```

It fixes the five known v9 missed names and two false spans; that original
192-sentence split scores TP234/FP0/FN0. Its historical integration run passed
1,391 tests; this did not predict external name-recognition accuracy.
Historical acceptance protects all 3,222 correct spans across 3,049 sentences.
A separate, frozen 192-sentence synthetic evaluation preserves all 211
baseline-correct spans with no new false span (TP/FP/FN 211/19/23 → 211/17/23).
Those 23 misses and 17 false spans remain; finite synthetic results do not
establish accuracy on arbitrary real-world text.

V11 preserves all existing name decoders and refines learned non-person filtering
with hard-example replay and stricter name retention. V10 was rejected for losing
a previously correct name despite better aggregate scores. See
[evaluation and reproduction](https://github.com/back2zion/ko-pii-guard/blob/main/docs/name-context-v11-evaluation.md),
[regression contracts and experiment history](https://github.com/back2zion/ko-pii-guard/blob/main/docs/name-context-nonregression.md),
and the [research review](https://github.com/back2zion/ko-pii-guard/blob/main/docs/name-context-research.md).
A research-only [joint span experiment](https://github.com/back2zion/ko-pii-guard/blob/main/docs/name-span-experiment-v1.md) evaluates
span scoring and global selection; it does not replace the default runtime.

Detection and replacement policy are separate. `analyze` always reports accepted
findings; `mask(..., should_mask=callback)` lets the caller preserve selected spans,
for example a filename whose character range the application already knows:

```python
text = "첨부: 김철수_이력서.pdf, 연락처 010-1234-5678"
filename_start, filename_end = 4, text.index(",")
guard.mask(text, should_mask=lambda f: not (filename_start <= f.start < filename_end))
# '첨부: 김철수_이력서.pdf, 연락처 <PHONE_NUMBER>'
```

Returning `False` deliberately leaves that finding visible; it does not classify
the filename as non-PII. With no callback, all detected spans are masked.

## Accuracy — default identifier profile

Results measured on 2026-10-13 for the **unreleased checkout** on synthetic sentences from `benchmarks/synthetic_benchmark.py`, seed 2026, 200 samples per case, with the default threshold 0.4. A hit requires both the entity and the exact span to match. Checksums are generated where applicable. Account values use representative bank layouts, are unverified random test data, and are not guaranteed to be unassigned. The NH generator now uses the documented 4-group format; this changes the generated corpus from v0.2.0.

| Entity | Case | Recall |
|---|---|---|
| KR_RRN | `주민번호 … 로 본인확인 부탁드립니다` | 100% |
| KR_RRN | `번호는 … 입니다` (no dash) | 100% |
| KR_FRN | `외국인등록번호 … 확인` | 100% |
| KR_FRN | `등록번호 …` | 100% |
| KR_BRN | `사업자등록번호 …` / `거래처 번호 …` (no dash) | 100% / 100% |
| PHONE_NUMBER | mobile with and without dashes, Seoul landline | 100% |
| KR_DRIVER_LICENSE | with and without context | 100% |
| KR_PASSPORT | `여권번호 …` | 100% |
| KR_PASSPORT | `코드 …` (no context) | 0%, by design |
| EMAIL_ADDRESS, CREDIT_CARD | with context | 100% |

Account recall below is measured on synthetic data, 200 samples per bank and format (seed 2026, threshold 0.4), using `은행명 계좌번호 …` with dashes and `은행명 입금 계좌 …` without dashes. Each cell reports detected/200 and exact-span recall.

| KR_ACCOUNT layout | With dashes | Without dashes |
|---|---|---|
| 신한 | 200/200 (100.0%) | 200/200 (100.0%) |
| 국민 | 199/200 (99.5%) | 192/200 (96.0%) |
| 우리 | 184/200 (92.0%) | 154/200 (77.0%) |
| 하나 | 200/200 (100.0%) | 198/200 (99.0%) |
| 농협 | 200/200 (100.0%) | 200/200 (100.0%) |
| 기업 | 193/200 (96.5%) | 197/200 (98.5%) |
| 카카오뱅크 | 200/200 (100.0%) | 200/200 (100.0%) |
| 토스뱅크 | 200/200 (100.0%) | 200/200 (100.0%) |

The no-context account case (`코드 …`, undelimited) detects 0/200 as KR_ACCOUNT, by design. Some account candidates match existing identifier recognizers; except for the narrow documented-layout rule below, they are classified as those identifiers rather than KR_ACCOUNT, reducing account recall. Representative layouts are not an exhaustive catalog of each bank's formats.

For two source-backed 13-digit layouts, a matching nearby bank name and an explicit account label now resolve incidental card-checksum matches as `KR_ACCOUNT`. On a fixed additional synthetic development set (seed 20261014, 300 unseparated values each), exact account classification changed from 264/300 to 300/300 for both 농협 and 카카오뱅크. All 600 values were fully masked before and after; this improves entity classification, not masking coverage on those cases. All 72 incidental card matches remained `CREDIT_CARD` under a `카드번호` label, and a separate 300-case 16-digit card collision probe had 0 account mislabels before and after. Reproduce with `python benchmarks/account_collision_benchmark.py --check`; see [evaluation details](https://github.com/back2zion/ko-pii-guard/blob/main/docs/evaluation.md). These are generated development cases, not real-world accuracy estimates.

False positives: 0 flagged sentences and 0 findings out of 2,200 PII-free sentences (amounts, dates, order numbers, version strings, tracking numbers, account-like references, and product codes).

A separate collision probe (seed 20261009) prepends `은행 계좌 확인:` to synthetic RRN, BRN, mobile, and card numbers, with and without separators: 0/1,600 were mislabeled KR_ACCOUNT. These are positive PII cases, not part of the PII-free denominator.

**Read these numbers with care.** Rules were developed against this same synthetic set. This is a regression benchmark, not an independent real-world accuracy estimate. Issues and PRs with realistic (anonymized) failure cases are very welcome.

A separate **external synthetic slice** from K-PII-Bench contains 500 documents and 831 annotated spans across seven supported types (published test rows 10,000–10,499, zero-based; fixed revision and hashes in the [reports](https://github.com/back2zion/ko-pii-guard/blob/main/benchmarks/results)). These documents were reserved until the detection changes were complete. Exact-span precision / recall / F1 changed from **97.67% / 65.70% / 78.56%** in v0.2.0 to **99.58% / 84.96% / 91.69%**. This is not a real-world false-positive rate, nor a comparison against other libraries. The authors' data includes format/checksum mismatches; all original labels remain in the denominator. See [methodology and limitations](https://github.com/back2zion/ko-pii-guard/blob/main/docs/evaluation.md).

A separate [finance-style synthetic development sample](https://github.com/back2zion/ko-pii-guard/blob/main/docs/kiii-evaluation.md) of 60 documents and 1,456 supported structured-identifier spans scored **74.89% exact-span F1** for both the pre-work baseline and this checkout. Fully masked gold spans were **951/1,456**; **45/60 documents** had at least one incompletely masked gold span. Predictions overlapped **42/225** annotated hard-negative spans, mainly example placeholders and public contacts. On a different, reserved 60-document slice from the same public dataset (1,396 gold spans), baseline and current exact-span F1 were both **77.05%**; **940/1,396** spans were fully masked and **47/60** documents retained an incompletely masked gold span. Predictions overlapped **37/209** hard-negative spans. The reserved slice has since been inspected and is now a regression set. Neither synthetic score establishes accuracy on private business records.

For the same reserved documents converted to explicit typed JSON fields, full-field masking rose from **1,025/3,020** at the structured-API baseline to **2,439/3,020** in the current default mode. `strict_fields=True` masked **3,020/3,020** positive fields, while both modes changed **37/209** untyped hard-negative fields. The sample does not measure overmasking of negative values inside typed fields. See the [structured evaluation](https://github.com/back2zion/ko-pii-guard/blob/main/docs/structured-evaluation.md) for the different task and denominator. These accuracy figures contain no processing-time measurement.

On a nested 20-document short-text slice, opt-in name/address NER scored **72.81% exact-span F1** and fully masked **161/233** annotated spans; **16/20 documents** still had an incompletely masked gold span. Rules alone scored **20.15% F1**. Both source versions produced the same results; see the [scope and per-type counts](https://github.com/back2zion/ko-pii-guard/blob/main/docs/kiii-evaluation.md).

On the [full public KDPII v1 conversational test diagnostic](https://github.com/back2zion/ko-pii-guard/blob/main/docs/evaluation.md), one of 4,891 source sentences was excluded because its PII annotations overlap. With opt-in E5 NER, both the original baseline and this checkout scored **86.88% exact-name F1** on the remaining 4,890 sentences and 176 name spans. Actual stars fully masked **159/176** spans; **17/168** name-positive sentences retained an incompletely masked name. This public conversation set includes the earlier 500-sentence sample and is not an independent business-data evaluation.
With NER off, the same full set scored **0% exact-name F1** and fully masked only **1/176** name spans. The E5 result does not describe the default rules-only profile.

## Experimental name/address evaluation

Name and address detection remains under development. Small synthetic regression
sets help diagnose missed names, ordinary-word false positives and incorrect span
boundaries; they do not establish real-world accuracy. Current model selection
and thresholds used these development cases.

The [technical regression report](https://github.com/back2zion/ko-pii-guard/blob/main/docs/name-address-evaluation.md) records results
and reproduction details. The [name span contract](https://github.com/back2zion/ko-pii-guard/blob/main/docs/name-span-contract.md)
defines what counts as a name, while the
[context evaluation protocol](https://github.com/back2zion/ko-pii-guard/blob/main/docs/name-context-evaluation.md) freezes the challenge
set before baseline evaluation and controlled scoring experiments. See the
[research sources](https://github.com/back2zion/ko-pii-guard/blob/main/docs/name-address-sources.md) for methods considered and the
distinction between reading a paper and implementing its method.

## Design notes

- **Default rules and optional NER.** Numeric context matching looks at the 20 characters before each match. Names and addresses require explicit opt-in. Without a model, name detection requires explicit fields; optional NER uses sentence context. Neither a common surname nor two/three Korean syllables alone establishes a name.
- **Korean boundaries.** Labels can touch numbers (`계좌번호3333…`); trailing Korean particles stay outside email/card spans. ASCII identifier fragments remain excluded.
- **Unicode and offsets.** Fullwidth ASCII, Unicode decimal digits, common dashes and non-breaking spaces are folded for analysis. Selected invisible characters inside identifiers are removed. Findings and masks refer to the original Python string offsets. Set `normalize_unicode=False` for literal input analysis; this is not a general OCR correction system.
- **Account false positives.** Undelimited accounts require a preceding account keyword in the same clause. A nearer explicit label such as `주문번호` or `카드번호` rejects an account candidate. Date-shaped strings and fragments of longer identifiers are excluded. Existing identifier detections at score 0.4 or higher veto overlapping accounts, including when only KR_ACCOUNT is requested. Documented 농협·카카오뱅크 13-digit layouts are a narrow exception for incidental card checksum matches when the bank and account field agree. Other ambiguous values favor existing identifiers; account-like hyphenated codes without explicit labels can still be false positives.
- **Partial masking.** `style="partial"` keeps the birth-date part of RRN and FRN numbers (6 digits), the first 3 digits of phone and account numbers, the first character of names, no letters/digits of addresses, and the first 2 characters of other types.
- **Masking output.** Each finding gets its own replacement; separators between adjacent findings are preserved. Stars cover the complete span, including spans longer than 1,000 characters. This intentionally changes the upstream anonymizer's merging of adjacent same-type findings.
- **Safety first for RRNs.** RRNs issued after October 2020 have no checksum, so any `YYMMDD-[1-4]XXXXXX` string is flagged at score 0.5. Set `score_threshold=0.6` to require a valid checksum or Korean context.
- **Tie-break.** When spans overlap with equal scores, Korean identifiers win over generic ones. For example, a 13-digit RRN can also pass the Luhn check for a card number.
- **Calendar checks.** Unlabeled RRN/FRN candidates with impossible birth dates are rejected. An explicit Korean identifier label keeps a mistyped value eligible for masking. No new checksum requirement is imposed on post-2020 identifiers.
- **Known gaps.** Identifiers glued together with no separator can be partly missed or mislabeled. A confidence score is a heuristic, not a calibrated probability. A regex timeout raises an error rather than returning partially screened input.
- **Offline use.** Email validation uses the bundled public-suffix snapshot with network fetching and disk cache disabled. Update dependencies to refresh the snapshot. The core detector makes no network calls; optional Guardrails telemetry is separate.
- **Performance.** Project-owned deduplication and overlap selection use O(n log n) algorithms. Regex matching and phone parsing have their own costs, so this is not a whole-pipeline complexity guarantee. See [measured API timings](https://github.com/back2zion/ko-pii-guard/blob/main/docs/evaluation.md).

## Disclaimer

This library reduces the risk of leaking personal information. It does not guarantee compliance with Korea's Personal Information Protection Act (개인정보 보호법) or any other regulation.

## Development

```bash
uv venv
uv sync --frozen --extra dev --extra guardrails
uv run pytest -q
uv run ruff check .
uv run python benchmarks/synthetic_benchmark.py --check
uv run python benchmarks/account_collision_benchmark.py --check
uv run python benchmarks/robustness_benchmark.py --check
uv run python benchmarks/name_address_benchmark.py --check
```

Keep `uv.lock` under version control. CI uses the same locked dependencies. For test runs with Guardrails telemetry disabled through OpenTelemetry, use `OTEL_SDK_DISABLED=true uv run pytest -q`.

Further reading: [CAPID (2026)](https://arxiv.org/abs/2602.10074) and [SPY (NAACL 2025)](https://aclanthology.org/2025.naacl-srw.23/). Their methods are not implemented in this package, and their results do not establish Korean bank-account accuracy.

For Korean usage and contribution guidance, see [개발·평가 안내](https://github.com/back2zion/ko-pii-guard/blob/main/docs/development.md).
To compare a baseline with this checkout on locally annotated business documents, see
[비공개 실무 문서 평가](https://github.com/back2zion/ko-pii-guard/blob/main/docs/private-evaluation.md). The evaluator keeps source text out of reports.
Prepare that private holdout (annotation templates, validation and sampling) outside
this repository, and never commit raw records. For a release decision, use the separate
[business-data readiness checklist](https://github.com/back2zion/ko-pii-guard/blob/main/docs/release-readiness.md). No annotated private
business holdout has been supplied, so practical-data accuracy and readiness for
automatic redaction remain unverified.

For JSON objects, a sibling `bank`, `bank_name`, or `bankName` field containing an explicit 농협 or
카카오뱅크 name supplies account context to `account_number` or `accountNumber`. This resolves the documented
13-digit account/card checksum collision for those banks; it does not validate account ownership.
Common snake_case and camelCase schema keys such as `phone_number`/`phoneNumber`, `email`,
and `card_number`/`cardNumber` also supply
their explicit type context to ambiguous values.
An explicit `card_number` field containing a complete 13–19 digit card-shaped value is
masked even if its check digit is mistyped; this fallback does not apply to ordinary text.

## License

Apache-2.0. Built on [Microsoft Presidio](https://github.com/microsoft/presidio) (MIT).

---

## 한국어 안내

**LLM·RAG 앞단과 로그에서 한국어 개인정보를 가립니다.** 주민등록번호·외국인등록번호·사업자등록번호·운전면허번호·여권번호·전화번호·이메일·카드번호·계좌번호는 규칙으로, **문장 속 한국어 사람 이름**은 선택형 로컬 모델로 찾습니다(`이상 씨가 왔습니다`와 `이상 없습니다`를 구분). Microsoft Presidio 기반이며, 기본으로 꺼져 있는 Presidio 한국 식별번호 탐지기·한국 전화번호 범위·한국어 문맥 단어(`주민번호`, `연락처` 등) 설정을 미리 해 두었습니다.

LLM·RAG 서비스에서 프롬프트·문서·로그의 개인정보를 가려야 하는 한국 개발팀을 위한 도구입니다.

```bash
pip install ko-pii-guard
```

```python
from ko_pii_guard import KoreanPIIGuard

guard = KoreanPIIGuard()
guard.mask("주민번호 900101-1234567, 연락처 010-0000-0000")
# '주민번호 <KR_RRN>, 연락처 <PHONE_NUMBER>'
```

문장 속 이름은 직접 켜야 합니다. `ner` 선택 기능과 고정 모델 내려받기는 0.3.0 부터 들어 있습니다([설치 방법](#experimental-names-and-addresses-in-sentences)).

```python
from ko_pii_guard import SUPPORTED_ENTITIES, KoreanPIIGuard
from ko_pii_guard.ner import KoreanNER

guard = KoreanPIIGuard(entities=SUPPORTED_ENTITIES, ner=KoreanNER.from_pretrained())
guard.mask("이상 씨가 서류를 제출했습니다.")  # '<KR_NAME> 씨가 서류를 제출했습니다.'
```

**이름 탐지 정확도** — 공개 KDPII v1 대화체 시험 분할 4,890문장, 이름 176구간, 구간·유형 정확 일치 기준:

| 설정 | F1 | 정밀도 | 재현율 | 완전히 가린 이름 | 이름 없는 문장의 오탐 |
|---|---:|---:|---:|---:|---:|
| 선택형 로컬 NER (E5, 임계값 0.9) | **86.88%** | 89.22% | 84.66% | 159/176 | 8/4,722 |
| 규칙만 (기본) | 0% | 0% | 0% | 1/176 | — |

출처: [`kdpii-full-test-e5-accuracy-2026-10-14.json`](https://github.com/back2zion/ko-pii-guard/blob/main/benchmarks/results/kdpii-full-test-e5-accuracy-2026-10-14.json), [`kdpii-full-test-rules-accuracy-2026-10-14.json`](https://github.com/back2zion/ko-pii-guard/blob/main/benchmarks/results/kdpii-full-test-rules-accuracy-2026-10-14.json), 방법은 [평가 문서](https://github.com/back2zion/ko-pii-guard/blob/main/docs/evaluation.md). 공개 대화체 자료이며 업무 문서 정확도는 검증되지 않았습니다.

- 이름·주소는 개발 중인 실험적 기능이며 명시적으로 켜야 합니다. 이름 규칙은 명시적인 이름 필드를 탐지합니다. 일반 문장에는 선택적인 로컬 NER 모델을 연결해야 합니다. 모델 없이 쓰려면 0.4.0부터 포함된 `contextual_names=True`(기본 꺼짐)로 역할어·호칭 옆 이름(`보호자 김민준의`, `이상 씨가`)과 조사가 붙은 성 없는 아이 이름(`친구 다은과`, `예린의 하원`)을 규칙으로 찾을 수 있습니다([문서 속 개인정보 평가](https://github.com/back2zion/ko-pii-guard/blob/main/docs/doc-pii-evaluation.md)). `이상`, `소망`처럼 일반 단어와 같은 이름은 문맥으로 판단하며, 모델도 오탐·미탐과 조사 경계 오류가 있습니다. [주석 계약](https://github.com/back2zion/ko-pii-guard/blob/main/docs/name-span-contract.md)과 [문맥 평가 계획](https://github.com/back2zion/ko-pii-guard/blob/main/docs/name-context-evaluation.md)을 참고하세요.
- 기본 패키지와 로컬 NER은 Python 3.14에서 확인했습니다. 현재 잠금된 `guardrails-ai` 0.11.0의 지원 범위는 Python 3.10~3.13이므로 Guardrails 연동은 그 버전에서 설치하세요.
- 주소는 도로명/지번·건물번호·일부 상세주소를 탐지하며 전국 주소의 존재 여부를 검증하지 않습니다. 이름·주소 기능은 0.3.0부터 포함되어 있습니다(직접 켜야 함). 건강보험증 번호는 지원하지 않습니다.
- 계좌번호는 형식과 앞쪽 문맥으로 탐지하며 실제 계좌의 유효성을 검증하지 않습니다. 구분자 없는 숫자는 문맥이 필수이고, 기존 식별번호와 겹치면 기존 유형을 우선합니다.
- 식별번호 정확도 표는 합성 데이터 기준이며, 규칙을 같은 데이터로 다듬었기 때문에 실제 환경에서는 더 낮을 수 있습니다. 이름·주소의 소규모 개발 회귀 결과는 [기술 평가 문서](https://github.com/back2zion/ko-pii-guard/blob/main/docs/name-address-evaluation.md)에 기록하며 일반적인 정확도로 제시하지 않습니다.
- 별도 예약한 공개 합성 60문서에서 문장형 정확 구간 F1은 기존·현재 모두 77.05%였고, 60문서 중 47문서에 미가림 정답이 남았습니다. 같은 문서를 명시적 유형 JSON 필드로 바꾸면 전체 가림이 기준 1,025/3,020에서 현재 기본 모드 2,439/3,020으로 늘었습니다. 엄격 모드는 3,020/3,020을 가렸지만 유형 필드 안의 음성값 과잉 가림은 이 자료에서 측정되지 않았습니다. 실무 원문 정확도는 별도 주석 평가가 없어 아직 검증되지 않았습니다.
- 개인정보 보호법 준수를 보장하지 않습니다. 유출 위험을 줄이는 보조 도구로 사용하세요.
