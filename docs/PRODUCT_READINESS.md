# 제품화 준비 상태 점검 — ko-pii-guard

점검일: 2026-12-21 · 기준 커밋: `45dec7e` (main) · 점검 방법: 파일·메타데이터 읽기와
PyPI·Hugging Face 공개 API 조회만 했다. 전체 테스트·CI·벤치마크는 돌리지 않았다.

정확도와 실무 적용 승인은 [release-readiness.md](release-readiness.md)에서 따로 다룬다.
이 문서는 **공개 패키지로 내보낼 수 있는 상태인지**만 본다.

## 요약

| 항목 | 상태 | 비고 |
|---|---|---|
| 실행/설치 경로 | 준비됨 | `pip install ko-pii-guard`, 콘솔 명령 `ko-pii-guard`, `python -m ko_pii_guard` |
| README·설치 문서 | 대체로 준비됨 | 영어+한국어. 상대 링크가 PyPI 화면에서 깨짐, 개인 로컬 경로(Downloads) 언급 있음 → 수정 대상 |
| 라이선스 | 준비됨 | Apache-2.0, `LICENSE` 포함, PEP 639 `license`/`license-files` |
| 의존성 라이선스 | 문제 없음 | 아래 표. 모두 허용형(MIT·BSD·Apache) |
| 패키징 설정 | 준비됨 | hatchling, wheel/sdist 포함 목록 명시, `scripts/check_distribution.py` |
| 버전 | 갱신 필요 | PyPI 에 0.1.0·0.2.0 이 이미 공개됨. `Unreleased` 변경이 많아 다음 버전(0.3.0) 필요 |
| 배포 경로 | 준비됨(사람 몫) | `.github/workflows/publish.yml` — GitHub Release 발행 시 PyPI trusted publishing |
| 알려진 결함 | 1건 수리 대상 | 기본 NER 모델 저장소 이름이 바뀜(아래) |
| 커밋 안 한 변경 | 1건 | `.gitignore` (아래) |

## 1. 실행/설치 경로

- 설치: `pip install ko-pii-guard`, 선택 기능 `[guardrails]`, `[ner]`(torch·transformers).
- 명령: `ko-pii-guard` (`project.scripts` → `ko_pii_guard.cli:main`), `python -m ko_pii_guard`.
- 라이브러리: `from ko_pii_guard import ...` — `__version__` 은 설치 메타데이터에서 읽음.
- 지원 Python: `>=3.10`. Guardrails 선택 기능은 의존성 때문에 3.10–3.13.
- NER 모델은 `KoreanNER.download()` 를 명시적으로 부를 때만 내려받고, 평소에는 오프라인으로 읽음.

## 2. README·설치 문서

- `README.md`(영어 본문 + 한국어 안내), `CHANGELOG.md`, `docs/development.md`(개발·평가 안내) 있음.
- 고칠 점
  - README 의 `docs/…`, `benchmarks/…` 상대 링크 32개는 PyPI 프로젝트 화면에서 깨진다
    (sdist 에 benchmarks 가 없고 PyPI 는 상대 경로를 풀지 않음) → GitHub 절대 주소로 바꾼다.
  - README 와 `docs/release-readiness.md` 가 "사용자의 Downloads 폴더" 에 있는 평가 도구를
    가리킨다. 공개 문서에 개인 PC 경로가 들어가 있어 일반 설명으로 바꾼다.

## 3. 라이선스와 의존성 라이선스

패키지 코드: **Apache-2.0** (`LICENSE`). 의존성(2026-12-21 PyPI 메타데이터 기준):

| 의존성 | 구분 | 라이선스 |
|---|---|---|
| presidio-analyzer / presidio-anonymizer | 필수 | MIT |
| tldextract | 필수 | BSD-3-Clause |
| regex | 필수 | Apache-2.0 AND CNRI-Python |
| phonenumbers | 필수 | Apache-2.0 |
| (presidio 경유) spacy | 간접 | MIT |
| guardrails-ai | 선택 `guardrails` | Apache-2.0 |
| torch | 선택 `ner` | BSD 계열·Apache·MIT 등 허용형 묶음 |
| transformers / huggingface-hub | 선택 `ner` | Apache-2.0 |

내려받는 모델(패키지에 들어 있지 않음):

| 모델 | 라이선스 | 비고 |
|---|---|---|
| `Prakani-Harness/korean-pii-e5-base` (구 `FrameByFrame/…`) | MIT | 기반 `intfloat/multilingual-e5-base` MIT, 학습 자료 KDPII CC BY 4.0 |
| `kiyuyeon/pii-ner-kcelectra` | MIT | 기반 `beomi/KcELECTRA-base-v2022` |

배포물에 들어가지 않지만 **공개 저장소에는 있는 것** (법무 확인 필요, 6절):
- `docs/papers/` 의 arXiv PDF 2개·PMC HTML 1개 — 저작권은 원저자·발행처.
- `artifacts/` 의 학습한 이름 문맥 가중치(약 43 MB) — KDPII(CC BY 4.0) 등 학습 자료 출처 고지 필요.

## 4. 패키징 설정

- `pyproject.toml`: 이름·설명·README·라이선스·작성자·Python 범위·키워드·분류자·URL·콘솔 명령 있음.
- wheel 은 `src/ko_pii_guard` 만, sdist 는 소스·README·CHANGELOG·LICENSE·pyproject·`docs/**/*.md` 만 담는다.
  (PDF·가중치·벤치마크는 배포물에서 빠짐.)
- `scripts/check_distribution.py` 가 wheel/sdist 구성을 소스와 바이트 단위로 대조(배포 워크플로가 호출).
- 고칠 점
  - 버전 `0.2.0` 은 PyPI 에 이미 있다. 같은 번호로는 다시 올릴 수 없으므로 `0.3.0` 으로 올린다.
  - `project.urls` 에 Changelog·Documentation 이 없다.
  - 타입 정보 표시 파일(`py.typed`)이 없다 — 이번 범위에서는 추가하지 않음(타입 검사 미실시).
  - `authors` 에 연락 이메일이 없다 — 공개할 주소는 사람이 정한다.
  - `dist/` 의 0.2.0 빌드물은 이전 것이다(무시 대상, 커밋 안 됨).

## 5. 빠진 기능·알려진 결함

- **결함: 기본 NER 모델 저장소 이름 변경.** `ner.py` 의 기본 `e5` 모델 ID
  `FrameByFrame/korean-pii-e5-base` 가 Hugging Face 에서
  `Prakani-Harness/korean-pii-e5-base` 로 바뀌었다(같은 고정 revision `a308c54…`, MIT).
  지금은 옛 이름이 새 이름으로 넘겨지지만, 옛 이름을 누가 새로 등록하면
  `download()` 가 실패한다. 이미 옛 이름으로 받아 둔 캐시는 오프라인 로딩에서
  새 이름으로는 찾지 못하므로 옛 이름도 함께 받아들여야 한다. 학습한 이름 문맥
  체크포인트(`artifacts/*/name_context_config.json`)도 옛 ID 를 기록하고 있다.
  → 새 ID 를 기본으로 하고 옛 ID 를 별칭으로 받아들이도록 고친다(단위 테스트 포함).
- 이름·주소 탐지는 실험 기능(README 명시). 업무 원문 최종 평가가 없어 실무 자동
  비식별화 승인은 보류([release-readiness.md](release-readiness.md)).
- 소스에 TODO/FIXME 없음.

## 6. 사람이 판단할 일

- PyPI 공개: 버전 확인 → GitHub Release 발행(→ `publish.yml`). PyPI 쪽 trusted publisher 설정 유지 여부 확인.
- 법무: `docs/papers/` 원문 보관이 재배포에 해당하는지, `artifacts/` 가중치의 학습 자료 고지.
- 작성자 연락처 공개 여부, 업무 원문 최종 평가와 그 허용 기준.

## 7. 커밋 안 한 변경 (1건)

`.gitignore` 에 다음 4줄이 추가된 상태다(2026-10-14 정리 작업에서 생김):

```
# Local generated files; archived during 2026-10-14 cleanup
/.pytest_cache/
/.ruff_cache/
```

같은 폴더가 바로 위에 이미 `.pytest_cache/`, `.ruff_cache/` 로 무시되고 있어 동작은 바뀌지
않는 중복이다. 해롭지 않지만 필요도 없으므로 **이번 작업에서는 건드리지 않고 남겨 둔다**
(커밋할지 버릴지는 소유자가 정함).

## 8. 이번 작업 결과 (2026-12-21, 로컬 커밋만 · 푸시·배포·태그 없음)

| 커밋 | 내용 |
|---|---|
| `0e9036a` | 이 점검 문서 추가 |
| `05cd88c` | 기본 e5 모델을 새 저장소 ID 로, 옛 ID 의 캐시·체크포인트도 인정(단위 테스트 4개 `tests/test_model_source.py` 통과) |
| `e35835e` | README 상대 링크 37개를 GitHub 절대 주소로, 모델 이름 갱신, 개인 로컬 경로 언급 제거 |
| `43da72d` | 버전 0.3.0, CHANGELOG 절 이름, Documentation·Changelog URL, OS 분류자, `uv.lock` 의 자체 버전 한 줄 |

남은 것: `scripts/train_name_*.py` 는 재현 기록과 캐시 키에 옛 모델 ID 를 쓰므로 그대로 둠(배포물 아님).
wheel/sdist 빌드는 이번에 돌리지 않았다 — 배포 워크플로가 빌드 후 `check_distribution.py` 로 확인한다.
