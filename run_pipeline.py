# -*- coding: utf-8 -*-
"""
전체 파이프라인 실행 스크립트
[원천데이터] -> [전처리/정규화] -> [특징추출] -> [분류(앙상블)] -> [정보추출]
-> [회사매칭] -> [적합도 회귀+판정등급] -> [판정근거 저장]

전제조건:
  - data/ 폴더 안에 실제 첨부파일이 있어야 함 (없으면 안내 후 종료)
  - models/clf_pipeline.pkl, models/fit_score_ridge.pkl 이 미리 학습되어 있어야 함
    (없으면 labeling_app.py로 라벨링 후 학습 스크립트를 먼저 실행하라고 안내 후 종료)
"""
import sqlite3
import os
import sys

import step1_extract_text as s1
import step2_preprocess as s2
import step3_classify_linear as s3
import step4_extract_fields as s4
import step5_company_match as s5
import step6_fit_score_regression as s6

DB_PATH = "db/pipeline.db"
DATA_DIR = "data"


def init_db():
    os.makedirs("db", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    with open("db/schema.sql", "r", encoding="utf-8") as f:
        conn.executescript(f.read())
    conn.commit()
    conn.close()
    print("[DB 초기화 완료]")


def check_data_folder():
    """data 폴더가 비어있으면 안내 후 종료"""
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR, exist_ok=True)

    # 실제 첨부파일만 체크 (폴더 제외)
    files = [
        f for f in os.listdir(DATA_DIR)
        if os.path.isfile(os.path.join(DATA_DIR, f))
    ]

    if not files:
        print("=" * 60)
        print("데이터가 없습니다. 첨부파일을 업로드해주십시요!")
        print(f"    -> '{DATA_DIR}' 폴더에 pdf/docx/xlsx/hwp/txt/zip/이미지 파일을")
        print("       넣은 뒤 다시 실행해주세요.")
        print("=" * 60)
        sys.exit(1)

    return files


def check_models_ready():
    """분류/회귀 모델이 학습되어 있는지 확인. 없으면 안내 후 종료"""
    missing = []
    if not os.path.exists(s3.MODEL_PATH):
        missing.append(s3.MODEL_PATH)
    if not os.path.exists(s6.MODEL_PATH):
        missing.append(s6.MODEL_PATH)

    if missing:
        print("=" * 60)
        print("학습된 모델이 없습니다:")
        for m in missing:
            print(f"    - {m}")
        print()
        print("    다음 순서로 먼저 진행해주세요:")
        print("    1) streamlit run labeling_app.py 실행 -> 실제 문서 라벨링")
        print("    2) 라벨링 데이터로 아래 학습 스크립트 실행")
        print("       - python train_classifier.py   (분류 앙상블 학습)")
        print("       - python train_fit_score.py     (적합도 회귀 학습)")
        print("=" * 60)
        sys.exit(1)


def main():
    if not os.path.exists(DB_PATH):
        init_db()

    # 0. data 폴더 첨부파일 존재 여부 체크
    files = check_data_folder()
    print(f"[데이터 확인] data/ 폴더 내 {len(files)}개 파일 발견: {files}")

    # 0-1. 학습된 모델 존재 여부 체크 (없으면 여기서 종료)
    check_models_ready()

    # 1. 원천 파일 로딩 (첨부파일 -> documents 테이블)
    doc_ids_loaded = []
    for fname in files:
        try:
            result = s1.save_document(os.path.join(DATA_DIR, fname))
            if isinstance(result, list):
                doc_ids_loaded.extend(result)
            else:
                doc_ids_loaded.append(result)
        except Exception as e:
            print(f"[1단계 에러] {fname}: {e}")

    if not doc_ids_loaded:
        print("첨부파일에서 텍스트를 추출하지 못했습니다. 파일 형식을 확인해주세요.")
        sys.exit(1)

    # 2. 전처리 (형태소분석, 정규화, 키워드 매칭점수 등)
    preprocessed = s2.run_preprocess_all()
    preprocessed_map = {item["doc_id"]: item for item in preprocessed}

    # 3. 분류 (LogisticRegression + RandomForest 소프트보팅 앙상블) - 저장된 모델 로드
    clf_pipeline = s3.load_pipeline()
    for item in preprocessed:
        s3.predict_with_reason(clf_pipeline, item["doc_id"], item["token_text"])

    # 4. 정보추출 (공고문으로 판별된 문서만, 규칙기반)
    s4.run_extract_for_announcements()

    # 5. 회사정보 매칭 (원문 회사명 -> 마스터DB 표준회사명)
    s5.run_company_matching()

    # 6. 적합도 회귀(Ridge) + 4단계 판정등급 - 5단계 결과를 실제 feature로 연결
    reg_pipeline = s6.load_pipeline()
    run_fit_score_for_all(reg_pipeline, preprocessed_map)

    print("\n[전체 파이프라인 완료] db/pipeline.db 확인하세요.")
    print("   - classification_result : 공고문 분류 결과")
    print("   - fit_score_result      : 적합도 점수 + 투찰판정등급")
    print("   - judgement_log         : 판정 근거 전체 로그")


def run_fit_score_for_all(reg_pipeline, preprocessed_map: dict):
    """
    분류에서 공고문(is_announcement=1)으로 판별된 문서에 대해
    실제 DB 값(step2 전처리결과, step4 필드추출, step5 회사매칭)을 모아
    FEATURE_NAMES 순서에 맞는 feature_dict를 구성한 뒤 회귀예측 수행
    """
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("""
        SELECT doc_id FROM classification_result WHERE is_announcement = 1
    """)
    announcement_doc_ids = [row[0] for row in cur.fetchall()]

    for doc_id in announcement_doc_ids:
        # keyword_hit_score: step2 전처리 결과에서 가져옴
        keyword_hit_score = 0
        if doc_id in preprocessed_map:
            keyword_hit_score = preprocessed_map[doc_id]["keyword_hit_score"]

        # company_match_score, matched company_id: step5 결과에서 가져옴
        cur.execute("""
            SELECT match_score, matched_company_id FROM document_company_raw
            WHERE doc_id = ? ORDER BY match_score DESC LIMIT 1
        """, (doc_id,))
        row = cur.fetchone()
        company_match_score = row[0] if row and row[0] is not None else 0.0
        matched_company_id = row[1] if row and row[1] is not None else None

        # field_completeness: 추출된 필드 개수 / 기대 필드 개수(6개 기준)
        cur.execute("SELECT COUNT(*) FROM extracted_fields WHERE doc_id = ?", (doc_id,))
        extracted_count = cur.fetchone()[0]
        field_completeness = min(1.0, extracted_count / 6.0)

        # industry_match: 매칭된 회사가 있으면 1, 없으면 0 (단순 규칙, 필요시 업종코드 비교로 고도화)
        industry_match = 1 if matched_company_id else 0

        # doc_length_norm: 원문 길이를 0~1로 정규화 (5000자 기준)
        cur.execute("SELECT raw_text FROM documents WHERE doc_id = ?", (doc_id,))
        raw_row = cur.fetchone()
        doc_len = len(raw_row[0]) if raw_row and raw_row[0] else 0
        doc_length_norm = min(1.0, doc_len / 5000.0)

        feature_dict = {
            "keyword_hit_score": keyword_hit_score,
            "company_match_score": company_match_score,
            "field_completeness": field_completeness,
            "industry_match": industry_match,
            "doc_length_norm": doc_length_norm,
        }

        # 매칭된 회사가 없으면 company_id=0으로 기록 (미매칭 문서도 판정은 남김)
        s6.predict_fit_score_with_reason(
            reg_pipeline, doc_id, matched_company_id or 0, feature_dict
        )

    conn.close()


if __name__ == "__main__":
    main()