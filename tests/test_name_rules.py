"""Opt-in rule-based names in prose (contextual_names=True), without a model.

All names are synthetic syllable combinations. Positive and negative cases are
hand-written here and are not copied from the document-PII evaluation sets.
"""

import pytest

from ko_pii_guard import KoreanPIIGuard
from ko_pii_guard.name_rules import recognize_contextual_names


@pytest.fixture(scope="module")
def guard():
    return KoreanPIIGuard(entities=["KR_NAME", "PHONE_NUMBER"], contextual_names=True)


def names(guard, text):
    return [f.text for f in guard.analyze(text) if f.entity == "KR_NAME"]


@pytest.mark.parametrize("text,expected", [
    ("보호자 김민준의 연락처를 확인했습니다.", ["김민준"]),
    ("학부모 남궁영수님이 상담을 요청했습니다.", ["남궁영수"]),
    ("아동학대 의심 신고, 신고자 문서준.", ["문서준"]),
    ("서류는 경비실에 두었습니다 (조윤서 앞)", ["조윤서"]),
    ("결재: 과장 정지호, 팀장 박태윤", ["정지호", "박태윤"]),
    ("위원장 박성호, 위원 이정희, 최동현, 강소율", ["박성호", "이정희", "최동현", "강소율"]),
    ("이상 씨가 서류를 제출했습니다.", ["이상"]),
    ("긴급 연락처 정미경(조모) 010-1234-5678", ["정미경"]),
    ("전출 아동 제갈주원: 새 주소는 별도 안내", ["제갈주원"]),
    ("황보민서 어린이는 햇님반입니다.", ["황보민서"]),
    ("어머니 윤지아 씨가 서류를 냈습니다.", ["윤지아"]),
    # A given name spelled like an ordinary word is still a name after a surname.
    ("보호자 김하늘의 연락처를 받았습니다.", ["김하늘"]),
    ("결재: 원장 박지원", ["박지원"]),
])
def test_full_names_with_role_or_honorific(guard, text, expected):
    assert names(guard, text) == expected


@pytest.mark.parametrize("text,expected", [
    ("알림장: 하윤은 점심을 잘 먹었고, 오후에 채원과 블록 놀이를 했어요.", ["하윤", "채원"]),
    ("예준이가 친구 다은과 다투어 상담했습니다.", ["예준", "다은"]),
    ("어머니가 예린의 하원을 할머니께 맡겼습니다.", ["예린"]),
    ("낮잠 시간에 지호가 열이 나서 보호자께 연락했어요.", ["지호"]),
    ("교사가 서진의 부모에게 전화했습니다.", ["서진"]),
])
def test_given_only_child_names(guard, text, expected):
    assert names(guard, text) == expected


@pytest.mark.parametrize("text", [
    "점검 결과 이상 없습니다.",
    "담당 선생님 배정은 다음 주에 안내합니다.",
    "보호자 동의서와 신고자 안내문을 제출해 주세요.",
    "원장 인사말을 누리집에 게시했습니다.",
    "새싹어린이집은 다음 주부터 방학입니다.",
    "아동 수는 25명이고 교사 대 아동 비율은 1:5입니다.",
    "진주는 조개 속에서 만들어집니다.",
    "친구들과 함께 노래하고 그림을 그렸어요.",
    "보육정책과 주무관에게 문의하세요.",
    "학부모 상담 주간에 부모 교육을 합니다.",
    "고객 정보 보호 정책을 확인해 주세요.",
])
def test_role_words_and_ordinary_words_are_not_names(guard, text):
    assert names(guard, text) == []


def test_offsets_match_original_text():
    text = "보호자 김민준의 연락처"
    [result] = recognize_contextual_names(text)
    assert text[result.start:result.end] == "김민준"


def test_contextual_names_are_opt_in():
    text = "보호자 김민준의 연락처를 확인했습니다."
    assert KoreanPIIGuard(entities=["KR_NAME"]).analyze(text) == []
    assert names(KoreanPIIGuard(entities=["KR_NAME"], contextual_names=True), text) == ["김민준"]


def test_contextual_names_need_kr_name_entity():
    guard = KoreanPIIGuard(entities=["PHONE_NUMBER"], contextual_names=True)
    assert guard.analyze("보호자 김민준의 연락처를 확인했습니다.") == []
