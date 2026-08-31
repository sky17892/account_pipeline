# -*- coding: utf-8 -*-
"""
2단계: 한글 텍스트 전처리/정규화
- 특수문자/공백 정리
- 형태소 분석 (Kiwi 사용 - 딥러닝 아님, 사전+통계기반 형태소 분석기)
- 정규식 기반 표준화 (금액, 날짜, 사업자번호 등)
"""
import re
import sqlite3

DB_PATH = "db/pipeline.db"

# ---------------------------
# 정규식 패턴 (사전 정의)
# ---------------------------
PATTERNS = {
    "biz_reg_no": re.compile(r"\d{3}-\d{2}-\d{5}"),                     # 사업자등록번호
    "date": re.compile(r"\d{4}[.\-/]\d{1,2}[.\-/]\d{1,2}"),             # 날짜
    "money": re.compile(r"[\d,]+\s*원"),                                 # 금액
    "phone": re.compile(r"0\d{1,2}-\d{3,4}-\d{4}"),                     # 전화번호
}

# 공고문 관련 핵심 키워드 사전 (도메인 사전)
ANNOUNCEMENT_KEYWORDS = [
    "입찰공고", "제안요청서", "RFP", "공고문", "모집공고",
    "낙찰", "계약체결", "사업자선정", "견적서제출", "입찰참가",
]


def clean_text(text: str) -> str:
    """특수문자/공백 정리"""
    text = re.sub(r"\s+", " ", text)             # 연속 공백 제거
    text = re.sub(r"[^\w\s가-힣.,%()\-/:]", " ", text)  # 불필요 특수문자 제거
    return text.strip()


def tokenize_kiwi(text: str):
    """
    Kiwi 형태소 분석 (딥러닝 아님, 사전+통계 기반)
    pip install kiwipiepy
    """
    from kiwipiepy import Kiwi
    kiwi = Kiwi()
    tokens = []
    for sent in kiwi.split_into_sents(text):
        for token in kiwi.tokenize(sent.text):
            # 명사(N), 동사(V) 계열만 추출 (불용어성 조사/어미 제외)
            if token.tag.startswith(("N", "V", "SL")):
                tokens.append(token.form)
    return tokens


def extract_regex_fields(text: str) -> dict:
    """정규식 기반 표준 필드 추출"""
    result = {}
    for name, pattern in PATTERNS.items():
        matches = pattern.findall(text)
        if matches:
            result[name] = matches
    return result


def keyword_hit_score(text: str) -> int:
    """도메인 키워드 매칭 개수 (규칙기반 1차 필터용 피처)"""
    return sum(1 for kw in ANNOUNCEMENT_KEYWORDS if kw in text)


def preprocess_document(doc_id: int, raw_text: str) -> dict:
    cleaned = clean_text(raw_text)
    tokens = tokenize_kiwi(cleaned)
    regex_fields = extract_regex_fields(cleaned)
    kw_score = keyword_hit_score(cleaned)

    return {
        "doc_id": doc_id,
        "cleaned_text": cleaned,
        "tokens": tokens,
        "token_text": " ".join(tokens),   # TF-IDF 입력용
        "regex_fields": regex_fields,
        "keyword_hit_score": kw_score,
    }


def run_preprocess_all():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT doc_id, raw_text FROM documents WHERE raw_text IS NOT NULL")
    rows = cur.fetchall()
    conn.close()

    results = []
    for doc_id, raw_text in rows:
        res = preprocess_document(doc_id, raw_text)
        results.append(res)
        print(f"[전처리완료] doc_id={doc_id}, 키워드매칭={res['keyword_hit_score']}, "
              f"정규식필드={list(res['regex_fields'].keys())}")
    return results


if __name__ == "__main__":
    run_preprocess_all()