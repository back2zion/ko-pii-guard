"""Build the fresh document-PII holdout (v2) with synthetic values only.

Written before the 2026-12 name-rule work and evaluated once, after it.
Its sentence templates, given-name pool and organization names do not appear
in pii_eval_v1 / pii_eval_v1_holdout (copied from an internal project, see
benchmarks/data/doc_pii/README.md). It covers given-only child names, names
inside parentheses, names after role words, compound surnames and rule-only
use, plus traps: organization names, ordinary nouns that are also possible
given names, and role words that are followed by a non-name.

No real personal data is used. Names are random combinations of common
surnames and given-name syllables; numbers only have the right shape.

Run: uv run python benchmarks/make_doc_pii_holdout_v2.py
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

OUT = Path(__file__).parent / "data" / "doc_pii" / "pii_eval_v2_holdout.jsonl"
SEED = 20261225

SUR = ("김 이 박 최 정 강 조 윤 장 임 한 오 서 신 권 황 안 송 류 홍 전 고 문 양 손 배 백 허 "
       "유 노 남궁 제갈 선우 황보").split()
COMPOUND = "남궁 제갈 선우 황보".split()
# Different from the v1 pool on purpose.
GIV = ("서아 하준 도현 시윤 수빈 유나 채윤 민서 지유 이준 우진 연우 하람 지후 예은 민재 "
       "아린 로아 은서 다인 시아 준우 하율 윤아 서우 지원 태민 소윤 재희 나은 은호 영미 "
       "철민 정숙 광수 기현").split()
CENTER = ["하늘빛어린이집", "서연유치원", "다온어린이집", "꿈터유치원", "소망어린이집",
          "한결유치원", "누리보듬센터", "아이숲어린이집"]
# Ordinary words that are also possible given names; here they are not people.
COMMON = ["하늘", "바다", "사랑", "보람", "다음", "이상", "소망", "가을", "나비", "구름", "햇살",
          "미소", "노을", "한결", "다솜", "아침", "여름", "우정", "기쁨", "새봄", "나무", "별님"]
SIDO = ["서울특별시", "부산광역시", "대구광역시", "경기도", "충청북도", "전라남도", "경상북도"]
SGG = ["온누리구", "해솔시", "가온군", "마루구"]
ROAD = ["느티나무로", "달빛길", "참나무로", "하늬길"]
APT = ["솔내", "가온", "푸른뜰", "새빛"]


class Gen:
    def __init__(self, seed: int):
        self.r = random.Random(seed)

    def d(self, n):
        return "".join(self.r.choice("0123456789") for _ in range(n))

    def name(self):
        return self.r.choice(SUR) + self.r.choice(GIV)

    def compound(self):
        return self.r.choice(COMPOUND) + self.r.choice(GIV)

    def given(self):
        return self.r.choice(GIV)

    def common(self):
        return self.r.choice(COMMON)

    def center(self):
        return self.r.choice(CENTER)

    def mobile(self):
        return self.r.choice([f"010-{self.d(4)}-{self.d(4)}", f"010{self.d(8)}"])

    def orgphone(self):
        return self.r.choice([f"02-{self.d(3)}-{self.d(4)}", f"1577-{self.d(4)}",
                              f"043-{self.d(3)}-{self.d(4)}"])

    def home_addr(self):
        return (f"{self.r.choice(SIDO)} {self.r.choice(SGG)} {self.r.choice(ROAD)} "
                f"{self.r.randint(1, 299)}, {self.r.choice(APT)}아파트 "
                f"{self.r.randint(101, 112)}동 "
                f"{self.r.randint(1, 20)}{self.r.randint(1, 4):02d}호")

    def org_addr(self):
        return (f"{self.r.choice(SIDO)} {self.r.choice(SGG)} {self.r.choice(ROAD)} "
                f"{self.r.randint(1, 299)}, {self.r.randint(2, 7)}층")

    def stat(self):
        return self.r.choice([f"{self.r.randint(2, 30)}명",
                              f"{self.r.randint(1, 12)}월 {self.r.randint(1, 28)}일"])


SLOTS = {
    "이름": ("name", "이름", "mask"), "복성이름": ("compound", "이름", "mask"),
    "아이이름": ("name", "아이 이름", "mask"), "아이복성": ("compound", "아이 이름", "mask"),
    "아이이름만": ("given", "아이 이름", "mask"),
    "휴대전화": ("mobile", "휴대전화", "mask"), "기관전화": ("orgphone", "기관 전화", "keep"),
    "집주소": ("home_addr", "주소(개인)", "mask"), "기관주소": ("org_addr", "주소(기관)", "keep"),
    "기관명": ("center", "기관 이름", "keep"), "일반단어": ("common", "일반 단어", "keep"),
    "통계": ("stat", "숫자(통계·날짜)", "keep"),
}

TEMPLATES = [
    # Given-only child names
    "오늘 {아이이름만:는} 바깥 놀이 시간에 넘어져 무릎에 밴드를 붙였습니다.",
    "{아이이름만:이가} 오늘 처음으로 혼자 신발을 신었어요!",
    "{아이이름만:이랑} {아이이름만:이가} 같이 그림을 그렸어요.",
    "{아이이름만:의} 낮잠 이불을 금요일에 가져가 세탁해 주세요.",
    "친구들({아이이름만}, {아이이름만}, {아이이름만})과 함께 텃밭에 물을 주었습니다.",
    "오후 간식 시간에 {아이이름만:에게} 생일 축하 노래를 불러 주었어요.",
    "투약 의뢰: {아이이름만} 해열제 5ml, 12시 30분 복용",
    # Parentheses, role words, compound surnames
    "상담 일지 — 내담 보호자 {이름}(모), 아동 {아이복성}({통계} 등원)",
    "민원인 {이름:가} 제기한 내용은 아래와 같습니다.",
    "참석자: {이름}, {이름}, {복성이름}",
    "등원 도우미 {이름} 선생님과 보조교사 {이름} 선생님이 함께합니다.",
    "아버지 {복성이름}님께 {휴대전화}로 연락 부탁드립니다.",
    "작성자 {이름} / 확인자 {이름}",
    "택배는 경비실에 맡겨 주세요 ({이름} 드림)",
    "신청 아동 {아이복성}의 보호자 연락처는 {휴대전화}입니다.",
    "보호자 {이름} 씨 댁({집주소})으로 안내문을 보냈습니다.",
    # Traps: organizations, ordinary words, role words without a name
    "{기관명:은} {통계}부터 방학이며, 문의는 {기관전화}로 해 주세요.",
    "주제 활동: {일반단어:과} 친해지기 — 아이들이 {일반단어:을} 그림으로 표현했어요.",
    "{일반단어:의} 의미를 생각해 보는 시간을 가졌습니다.",
    "오늘의 노래는 '{일반단어:이가} 좋아요'였고, 모두 {일반단어:을} 흉내 냈어요.",
    "보호자 동의서와 신고자 안내문은 {기관명} 행정실({기관주소})에 있습니다.",
    "아동 수는 {통계}이고 담당 선생님 배정은 다음 주에 안내합니다.",
    "현장 체험 장소: {기관명} 강당, 원장 {이름}",
    "{일반단어:은} 친구 관계 형성에 도움이 됩니다.",
]


def josa(word: str, kind: str | None) -> str:
    if not kind:
        return ""
    last = word[-1]
    batchim = "가" <= last <= "힣" and (ord(last) - 0xAC00) % 28 != 0
    table = {"는": "은" if batchim else "는", "은": "은" if batchim else "는",
             "과": "과" if batchim else "와", "을": "을" if batchim else "를",
             "가": "이" if batchim else "가", "이가": "이가" if batchim else "가",
             "이랑": "이랑" if batchim else "랑", "의": "의", "에게": "에게"}
    return table[kind]


def build(n_per_template: int = 8, seed: int = SEED) -> list[dict]:
    g = Gen(seed)
    rows = []
    for ti, tpl in enumerate(TEMPLATES):
        for k in range(n_per_template):
            text, spans, pos = "", [], 0
            for m in re.finditer(r"\{([^}:]+)(?::([^}]+))?\}", tpl):
                text += tpl[pos:m.start()]
                fn, typ, action = SLOTS[m.group(1)]
                val = getattr(g, fn)()
                spans.append({"start": len(text), "end": len(text) + len(val), "text": val,
                              "type": typ, "action": action})
                text += val + josa(val, m.group(2))
                pos = m.end()
            text += tpl[pos:]
            rows.append({"id": f"V{ti:02d}-{k}", "text": text, "spans": spans})
    return rows


def main():
    rows = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{OUT} - {len(rows)} sentences, {sum(len(r['spans']) for r in rows)} gold spans")


if __name__ == "__main__":
    main()
