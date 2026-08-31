# -*- coding: utf-8 -*-
"""
5단계: 회사정보 매칭 (원문 회사명 -> 마스터DB 표준 회사명, "대자어화"/정규화)
문자열 유사도(rapidfuzz) + 사업자등록번호 우선매칭
"""
import sqlite3
from rapidfuzz import fuzz, process

DB_PATH = "db/pipeline.db"
MATCH_THRESHOLD = 82  # 유사도 매칭 임계값 (0~100)


def normalize_company_name(name: str) -> str:
    """회사명 표준화 전처리 (공백/괄호/주식회사 표기 통일)"""
    name = name.replace("(주)지에프씨코리아", "지에프씨코리아").replace(" ", "")
    name = name.replace("주식회사 지에프씨코리아", "지에프씨코리아")
    name = name.replace("지에프씨코리아", "지에프씨코리아")
    return name.strip()


def get_master_companies():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT company_id, biz_reg_no, company_name_std FROM companies")
    rows = cur.fetchall()
    conn.close()
    return rows


def match_company(raw_name: str, biz_reg_no: str = None):
    """
    1순위: 사업자등록번호 완전 일치
    2순위: 회사명 유사도 매칭 (rapidfuzz)
    """
    master_list = get_master_companies()

    # 1순위: 사업자번호 매칭
    if biz_reg_no:
        for company_id, reg_no, std_name in master_list:
            if reg_no == biz_reg_no:
                return {"company_id": company_id, "matched_name": std_name,
                        "score": 100.0, "method": "biz_reg_no_exact"}

    # 2순위: 이름 유사도 매칭
    norm_raw = normalize_company_name(raw_name)
    choices = {c[0]: normalize_company_name(c[2]) for c in master_list}
    if not choices:
        return None

    best = process.extractOne(norm_raw, choices, scorer=fuzz.token_sort_ratio)
    if best is None:
        return None
    matched_std_name, score, matched_company_id = best

    if score >= MATCH_THRESHOLD:
        return {"company_id": matched_company_id, "matched_name": matched_std_name,
                "score": score, "method": "fuzzy_name_match"}
    else:
        return {"company_id": None, "matched_name": None,
                "score": score, "method": "no_match_below_threshold"}


def save_company_match(doc_id: int, raw_name: str, match_result: dict):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """INSERT INTO document_company_raw
           (doc_id, raw_company_name, match_score, matched_company_id)
           VALUES (?, ?, ?, ?)""",
        (doc_id, raw_name, match_result["score"] if match_result else None,
         match_result["company_id"] if match_result else None),
    )
    conn.commit()
    conn.close()
    print(f"[회사매칭] doc_id={doc_id}, 원문='{raw_name}' -> "
          f"{match_result['matched_name'] if match_result and match_result['company_id'] else '매칭실패'} "
          f"(score={match_result['score'] if match_result else 'N/A'})")


def run_company_matching():
    """extracted_fields 에서 회사명 필드를 뽑아 마스터DB와 매칭"""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        SELECT doc_id, field_value FROM extracted_fields WHERE field_name = '회사명'
    """)
    rows = cur.fetchall()
    biz_cur = conn.cursor()

    for doc_id, raw_name in rows:
        biz_cur.execute("""
            SELECT field_value FROM extracted_fields
            WHERE doc_id = ? AND field_name = '사업자등록번호' LIMIT 1
        """, (doc_id,))
        biz_row = biz_cur.fetchone()
        biz_no = biz_row[0] if biz_row else None

        result = match_company(raw_name, biz_no)
        save_company_match(doc_id, raw_name, result)

    conn.close()


if __name__ == "__main__":
    run_company_matching()