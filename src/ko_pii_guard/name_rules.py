"""Opt-in rule-based Korean person names in running text (no model).

Enabled with ``KoreanPIIGuard(..., contextual_names=True)`` and the KR_NAME
entity. Field rules in :mod:`ko_pii_guard.names` stay unchanged.

A candidate must have a name *shape* and a *cue* in the same sentence:

* Full names: a common surname (including 남궁·제갈·선우·황보 …) followed by
  one or two given-name syllables, then only a particle/honorific. Accepted
  after a role or relation word (보호자, 신고자, 교사, 위원 …), before an
  honorific or person noun (씨, 님, 선생님, 어린이, 드림, 앞 …), before a
  relation/age parenthesis ((조모), (만 4세)), or inside a parenthesis that
  follows an identifier. Surname + one syllable needs an honorific.
* Given-only names (two syllables, e.g. a child called by first name): both
  syllables must be common given-name syllables, the token must carry a
  particle, and the sentence must show a person cue: an affectionate
  ``-이`` (하준이가), a peer/kin word before it (친구 X), a possessive before a
  personal noun (X의 하원/부모), or a childcare/peer context for subject or
  companion particles.
* Names that continue a list or pair (``위원 A, B, C``, ``A과 B``) after an
  accepted name are accepted when they have the same shape.

The syllable inventories and the ordinary-word list are hand-written
linguistic facts (common name syllables and common nouns), not a list of
people. They will miss rare names and can still accept an unusual noun in a
person-like position; measure on your own documents.
"""

from __future__ import annotations

import re

from presidio_analyzer import RecognizerResult

COMPOUND_SURNAMES = ("남궁", "제갈", "선우", "황보", "독고", "사공", "서문", "동방")
SURNAMES = frozenset(
    "김 이 박 최 정 강 조 윤 장 임 한 오 서 신 권 황 안 송 류 유 홍 전 고 문 양 손 배 백 허 "
    "남 심 노 하 곽 성 차 주 우 구 민 진 나 지 엄 채 원 천 방 공 현 함 변 염 여 추 도 소 석 "
    "선 설 마 길 연 위 표 명 기 반 라 왕 금 옥 육 인 맹 제 모 탁 국 어 은 편 용 예 경 봉 탁".split()
)
# Common syllables in Korean given names, by position (linguistic inventory).
_FIRST = frozenset(
    "가 건 경 광 규 기 나 다 도 동 로 명 미 민 병 보 상 서 석 선 성 세 소 수 순 승 시 아 "
    "연 영 예 옥 용 우 운 원 유 윤 율 은 의 이 인 재 정 종 주 준 지 진 찬 채 철 춘 태 하 "
    "한 해 혁 현 형 혜 호 효 희 슬 단 온 라 리 루 나 해 새 여 언 윤 정 효".split()
)
_SECOND = frozenset(
    "결 경 국 규 균 근 기 길 나 남 담 란 람 래 련 령 리 린 민 범 별 빈 서 석 섭 성 솔 수 "
    "숙 순 식 아 안 언 연 열 영 옥 온 완 용 우 욱 운 웅 원 윤 율 은 인 자 재 정 제 주 "
    "준 지 진 찬 철 한 혁 현 협 호 화 환 효 후 훈 휘 희 미 혜 환 율 예 유 애 늘 빛 봄".split()
)
# '하'/'해' as a second syllable (서하, 도해) are left out: X하는/X해서 verb forms
# are far more frequent in running text.
_GIVEN = _FIRST | _SECOND
# Ordinary nouns made of name-like syllables. Never a person in this module.
COMMON_WORDS = frozenset("""
가을 가정 가족 각자 감기 감사 강당 강사 건강 결과 결정 경우 계획 고객 공원 과장 관리 교사
교실 교육 구름 국가 기간 기관 기록 기쁨 기준 나라 나무 나비 노래 노을 다음 단계 담당 담임
대상 대표 도움 동의 동화 마음 명단 문의 미소 민원 바다 보람 보호 부모 사랑 상담 서류 선생
성장 소리 소망 수업 수영 시간 시설 신청 아동 아침 안내 안전 여름 연락 연수 영아 예정 오늘
오후 우리 우정 운영 원장 위원 유아 유치 은행 의견 의미 이상 이유 인사 인원 일정 자료 자연
재미 저녁 정도 정보 정리 조사 주간 주의 준비 지원 진행 차량 채소 체육 친구 하늘 하루 한결
해님 햇살 행복 현장 협조 확인 희망 다솜 새봄 별님 소풍 여행 하원 등원 간식 낮잠 점심 생일
가방 이불 신발 장난 놀이 그림 블록 모래 물감 색종이 동생 언니 오빠 누나 형님 이번 지난 매일
주말 방학 개학 입학 졸업 행사 발표 공연 운동 시장 가게 도서 동물 식물 과일 우유 기분 마을
성실 정직 용기 지혜 은혜 사람 인간 세상 미래 현재 과거 시작 마지막 처음 나중 이제 아이 어린
하나 나이 아기 여자 남자 여기 거기 저기 언제 원래 명의 추가 영화 병원 한국 미국 중국 영국
주인 주식 수준 선수 성인 동기 형수 제수 계수 우이 아가 아저 시안 미용 정서 연예 이성 차주
가지 해주 지휘 소개 지정 고운 온화 다정 차분 단정 긍정 진주 은하 보석 수리 이사 기사 상장
주차 주소 성명 이름 연락 전화 문자 사진 영상 기도 예수 하나님 수도 도시 시청 구청 지역 동네
""".split())
# Words ending in 이 that are not "given name + affectionate 이".
COMMON_I_WORDS = frozenset(
    "지은이 옮긴이 엮은이 그린이 젊은이 늙은이 어린이 지킴이 길잡이 놀이".split()
)

_PARTICLE = (r"(?:에게서|한테서|에게|한테|께서|께|으로|로|이랑|랑|하고|과|와|은|는|이|가|을|를"
             r"|의|도|만|이나|나|이며|이고|이다|입니다|이었다|였다|이요|요|이었|였)")
_FULL_SUFFIX = re.compile(rf"(?:님|씨)?(?:{_PARTICLE})?")
# Given-only names keep an attached particle; the affectionate -이 is optional.
_GIVEN_SUFFIX = re.compile(rf"(?P<aff>이)?(?P<p>{_PARTICLE})")

_ROLE = (
    "보호자|학부모|부모|어머니|어머님|아버지|아버님|엄마|아빠|할머니|할아버지|조모|조부|"
    "원장|원감|교장|교감|교사|담임|담임교사|보육교사|보조교사|특수교사|주무관|사무관|서기관|"
    "과장|팀장|국장|실장|부장|차장|대리|주임|계장|위원장|부위원장|위원|연구책임자|공동연구원|"
    "연구원|연구위원|청구인|신고자|민원인|신청자|신청인|대상자|피해자|가해자|아동|원아|유아|"
    "학생|어린이|기사|운전기사|작성자|확인자|검토자|결재자|승인자|참석자|세대주|예금주|담당|"
    "담당자|장학사|대리인|수령인|수취인|친구|동생|언니|오빠|누나|형|대표자|이사장|회장|"
    "총무|간사|강사|상담사|간호사|영양사|조리사|사회복지사|도우미|배우자|남편|아내|딸|아들|"
    "손자|손녀|조카|선배|후배|동료|짝꿍|받는[ \t]?사람|보내는[ \t]?사람|발신인|수신인|증인|"
    "고소인|피고소인|원고|피고|환자|직원|사원|대표이사|책임자|교수|박사|변호사|의사"
)
_ROLE_BEFORE = re.compile(rf"(?:^|[^가-힣])(?:{_ROLE})[ \t]*[(:：]?[ \t]*$")
# Kinship/peer words often modify an ordinary noun ('엄마 나이가', '오빠 연예인'),
# so after them a bare name needs a particle or honorific of its own.
_WEAK_ROLE_BEFORE = re.compile(
    r"(?:^|[^가-힣])(?:엄마|아빠|어머니|어머님|아버지|아버님|할머니|할아버지|친구|동생|언니|오빠|"
    r"누나|형|아내|남편|딸|아들|조카|손자|손녀|선배|후배|동료|짝꿍|배우자|부모)[ \t]*$"
)
_PEER_BEFORE = re.compile(r"(?:^|[^가-힣])(?:친구|동생|언니|오빠|누나|형|짝꿍|짝)[ \t]+$")
_HONORIFIC_AFTER = re.compile(
    r"[ \t]*(?:씨|님|선생님|선생|원장님|원장|어린이|아동|원아|학생|군|양|드림|올림|배상|앞|"
    r"귀하|가정|보호자|어머니|어머님|아버지|아버님|교사|주무관|과장|팀장|위원)"
    rf"(?:{_PARTICLE})?(?![가-힣])"
)
_HONORIFIC_ATTACHED = re.compile(r"^(?:님|씨)")
# Surname + one syllable (이상, 김솔) is too word-like for person nouns: 씨/님 only.
_STRICT_HONORIFIC_AFTER = re.compile(rf"[ \t]*(?:씨|님)(?:{_PARTICLE})?(?![가-힣])")
_RELATION_PAREN = re.compile(
    r"\([ \t]*(?:(?:조모|조부|모|부|부친|모친|할머니|할아버지|어머니|아버지|언니|오빠|누나|형|"
    r"동생|딸|아들|만[ \t]*\d+[ \t]*세|\d+[ \t]*세)(?=[ \t]*[),])|[^()]{0,20}(?:연구위원|교사|"
    r"원장|위원|주무관|과장|팀장|교수|직원|담당)[ \t]*\))"
)
_POSSESSED = re.compile(
    r"[ \t]*(?:부모|어머니|어머님|아버지|아버님|엄마|아빠|보호자|하원|등원|낮잠|가방|이불|생일|"
    r"담임|짝꿍|동생|형|누나|언니|오빠|할머니|할아버지|투약|알림장|사물함|신발|옷|도시락|"
    r"자리|이름표|건강|발달|상담|친구)"
)
_CHILD_CONTEXT = re.compile(
    r"알림장|하원|등원|낮잠|놀이|간식|어린이집|유치원|친구|선생님|원아|아이|아동|투약|엄마|아빠|"
    r"생일|교실|점심|소풍|짝꿍|다투|울었|웃었|넘어|보호자|어머니|아버지|어린이|담임"
)
_SENTENCE = re.compile(r"[^.!?\n。]+[.!?。]?")
_TOKEN = re.compile(r"[가-힣]+")
_LIST_SEP = re.compile(r"[ \t]*[,，·ㆍ][ \t]*|[ \t]+")
_PAIR_PARTICLES = ("과", "와", "랑", "이랑", "하고")
_IDENT_BEFORE_PAREN = re.compile(r"[0-9A-Za-z][ \t]*\($")

_SEPARATE_SSI = re.compile(r"[ \t]+씨(?:가|는|의|에게|와|도)?(?![가-힣])")

FULL_SCORE = 0.8
GIVEN_SCORE = 0.7


def _batchim(syllable: str) -> bool:
    return "가" <= syllable <= "힣" and (ord(syllable) - 0xAC00) % 28 != 0


def _full_name(token: str, allow_common: bool = False) -> list[tuple[int, str]]:
    """Return (name length, rest) parses, longest given name first.

    ``allow_common`` admits a name spelled like an ordinary word (이상) when a
    씨 honorific follows: '이상 씨가' but not '이상 없습니다'.
    """
    parses = []
    for surname in [s for s in COMPOUND_SURNAMES if token.startswith(s)] + (
        [token[0]] if token[0] in SURNAMES else []
    ):
        for given_len in (2, 1):
            given = token[len(surname):len(surname) + given_len]
            if (len(given) != given_len or given[0] not in _GIVEN
                    or (given_len == 2 and given[1] not in _SECOND)):
                continue
            name = surname + given
            rest = token[len(name):]
            common = (name in COMMON_WORDS
                      # 지원자·소리가: an ordinary word followed by a suffix/particle syllable
                      or (len(name) == 3 and len(surname) == 1 and name[:2] in COMMON_WORDS
                          and name[2] in "자인이가은는을를의도와과로"))
            if (common and not allow_common) or not _FULL_SUFFIX.fullmatch(rest):
                continue
            parses.append((len(name), rest))
    return parses


def _given_name(token: str, need_particle: bool = True) -> tuple[int, bool, str] | None:
    """Two-syllable given name + particle: (length, affectionate, particle)."""
    name, rest = token[:2], token[2:]
    if (len(name) != 2 or name in COMMON_WORDS or token[:3] in COMMON_I_WORDS
            or name[0] not in _FIRST or name[1] not in _SECOND):
        return None
    if not rest and not need_particle:
        return 2, False, ""
    match = _GIVEN_SUFFIX.fullmatch(rest)
    if match is None:
        return None
    aff = match.group("aff") is not None
    if aff and not _batchim(name[1]):
        return None
    return 2, aff, match.group("p")


def _result(start: int, end: int, score: float) -> RecognizerResult:
    return RecognizerResult("KR_NAME", start, end, score, recognition_metadata={
        RecognizerResult.RECOGNIZER_NAME_KEY: "KrContextualNameRecognizer",
        RecognizerResult.RECOGNIZER_IDENTIFIER_KEY: "KrContextualNameRecognizer",
    })


def _full_cue(text: str, sentence_start: int, start: int, name_end: int, rest: str,
              length: int) -> bool:
    before = text[sentence_start:start]
    after = text[name_end:]
    honorific = bool(_HONORIFIC_ATTACHED.match(rest)) or (
        not rest and bool(_HONORIFIC_AFTER.match(after)))
    if length - (2 if text[start:start + 2] in COMPOUND_SURNAMES else 1) == 1:
        return bool(_HONORIFIC_ATTACHED.match(rest)) or (
            not rest and bool(_STRICT_HONORIFIC_AFTER.match(after)))
    if honorific:
        return True
    if _ROLE_BEFORE.search(before):
        return bool(rest) or not _WEAK_ROLE_BEFORE.search(before)
    if not rest and _RELATION_PAREN.match(after):
        return True
    # "(조윤서)" right after an identifier such as a phone or registration number.
    return (not rest and before.endswith("(") and after.lstrip().startswith(")")
            and bool(_IDENT_BEFORE_PAREN.search(before)))


def _given_cue(text: str, sentence: str, sentence_start: int, start: int, aff: bool,
               particle: str, token_end: int) -> bool:
    if aff:
        return True
    before = text[sentence_start:start]
    if _PEER_BEFORE.search(before):
        return True
    if particle == "의" and _POSSESSED.match(text, token_end):
        return True
    # Look for context outside the candidate itself ('지아이' contains '아이').
    offset = start - sentence_start
    outside = sentence[:offset] + " " + sentence[offset + (token_end - start):]
    context = _CHILD_CONTEXT.search(outside) is not None
    return context and particle in ("은", "는", "이", "가", "과", "와", "랑", "이랑", "하고",
                                    "에게", "한테", "도")


def recognize_contextual_names(text: str) -> list[RecognizerResult]:
    """Return KR_NAME spans for names in prose, with offsets into ``text``."""
    results: dict[tuple[int, int], RecognizerResult] = {}
    for sentence_match in _SENTENCE.finditer(text):
        s0, s1 = sentence_match.span()
        sentence = sentence_match.group()
        tokens = [(m.start() + s0, m.end() + s0, m.group())
                  for m in _TOKEN.finditer(sentence)]
        accepted: dict[int, str] = {}  # token index -> "full" / "given"
        for i, (start, end, token) in enumerate(tokens):
            if start and text[start - 1].isdigit():
                continue  # a counter: '2명이랑', '3반'
            allow_common = bool(_SEPARATE_SSI.match(text, end))
            for length, rest in _full_name(token, allow_common):
                if _full_cue(text, s0, start, start + length, rest, length):
                    results[start, start + length] = _result(start, start + length, FULL_SCORE)
                    accepted[i] = "full"
                    break
            if i in accepted:
                continue
            parsed = _given_name(token)
            if parsed and _given_cue(text, sentence, s0, start, parsed[1], parsed[2], end):
                results[start, start + 2] = _result(start, start + 2, GIVEN_SCORE)
                accepted[i] = "given"
        # Lists and pairs: extend from accepted names to same-shape neighbours.
        changed = True
        while changed:
            changed = False
            for i in sorted(accepted):
                for j in (i - 1, i + 1):
                    if j in accepted or not 0 <= j < len(tokens):
                        continue
                    left, right = (tokens[j], tokens[i]) if j < i else (tokens[i], tokens[j])
                    gap = text[left[1]:right[0]]
                    joined_by_pair = any(left[2].endswith(p) for p in _PAIR_PARTICLES) and gap in (
                        " ", "\t")
                    if not (_LIST_SEP.fullmatch(gap) and ("," in gap or "，" in gap or "·" in gap
                                                          or "ㆍ" in gap)) and not joined_by_pair:
                        continue
                    start, end, token = tokens[j]
                    span = None
                    for length, _rest in _full_name(token):
                        if length - (2 if token[:2] in COMPOUND_SURNAMES else 1) == 2:
                            span, kind = (start, start + length), "full"
                            break
                    if span is None and accepted[i] == "given":
                        parsed = _given_name(token, need_particle=False)
                        if parsed:
                            span, kind = (start, start + 2), "given"
                    if span is None:
                        continue
                    results[span] = _result(*span, FULL_SCORE if kind == "full" else GIVEN_SCORE)
                    accepted[j] = kind
                    changed = True
    return sorted(results.values(), key=lambda r: (r.start, -r.end))
