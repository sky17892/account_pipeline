# -*- coding: utf-8 -*-
"""
4단계: 값 추출 (규칙기반, 정규식 기반 정보추출)
공고문으로 판별된 문서에서 주요 필드값 추출 -> extracted_fields 테이블 저장
"""
import re
import sqlite3

DB_PATH = "db/pipeline.db"

FIELD_PATTERNS = {
    "사업자등록번호": re.compile(r"\d{3}-\d{2}-\d{5}"),
    "마감일": re.compile(r"(마감일자?|접수마감|제출기한)\s*[:：]?\s*(\d{4}[.\-/]\d{1,2}[.\-/]\d{1,2})"),
    "계약금액": re.compile(r"(계약금액|사업금액|예산)\s*[:：]?\s*([\d,]+\s*원)"),
    "담당자": re.compile(r"(담당자|문의처)\s*[:：]?\s*([가-힣]{2,4})"),
    "전화번호": re.compile(r"0\d{1,2}-\d{3,4}-\d{4}"),
    "회사명": re.compile(r"(주식회사\s?[가-힣A-Za-z]+|[가-힣A-Za-z]+\s?주식회사|\(주\)\s?[가-힣A-Za-z]+)"),
}


def extract_fields(text: str) -> list:
    """규칙기반 필드 추출 -> [(필드명, 값, 추출방식), ...]"""
    results = []
    for field_name, pattern in FIELD_PATTERNS.items():
        for match in pattern.finditer(text):
            value = match.group(2) if match.lastindex and match.lastindex >= 2 else match.group(0)
            results.append((field_name, value.strip(), "regex_rule"))
    return results


def save_extracted_fields(doc_id: int, fields: list):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    for field_name, value, method in fields:
        cur.execute(
            """INSERT INTO extracted_fields (doc_id, field_name, field_value, extraction_method)
               VALUES (?, ?, ?, ?)""",
            (doc_id, field_name, value, method),
        )
    conn.commit()
    conn.close()
    print(f"[필드추출저장] doc_id={doc_id}, 추출개수={len(fields)}")


def run_extract_for_announcements():
    """분류 결과 is_announcement=1 인 문서만 필드 추출 수행"""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        SELECT d.doc_id, d.raw_text
        FROM documents d
        JOIN classification_result c ON d.doc_id = c.doc_id
        WHERE c.is_announcement = 1
    """)
    rows = cur.fetchall()
    conn.close()

    for doc_id, raw_text in rows:
        fields = extract_fields(raw_text)
        save_extracted_fields(doc_id, fields)


if __name__ == "__main__":
    run_extract_for_announcements()