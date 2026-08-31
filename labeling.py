# -*- coding: utf-8 -*-
"""
Streamlit 기반 라벨링 툴
- SQLite(pipeline.db)에서 documents 를 불러와 원문을 보여주고
- 실무자가 직접 라벨(공고문 여부 / 적합도점수 / 투찰판정등급)을 입력하면
  labels 테이블에 즉시 저장됨
- 저장된 라벨은 step3(분류), step6(회귀) 재학습 시 학습데이터로 바로 사용 가능

실행:
    pip install streamlit
    streamlit run labeling_app.py
"""
import sqlite3
import os
import pandas as pd
import streamlit as st

DB_PATH = "db/pipeline.db"

VERDICT_OPTIONS = ["투찰가능", "투찰대기", "공동수급검토", "투찰불가"]


# ------------------------------------------------------------
# DB 초기화 (labels 테이블이 없으면 생성)
# ------------------------------------------------------------
def init_label_table():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS labels (
            label_id         INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id           INTEGER NOT NULL,
            is_announcement  INTEGER,           -- 0/1 (사람이 직접 판단한 정답)
            fit_score        REAL,              -- 0~100 (실무자가 매긴 적합도 점수)
            verdict          TEXT,              -- 투찰가능/투찰대기/공동수급검토/투찰불가
            memo             TEXT,              -- 라벨링 사유/메모 (근거 학습용)
            labeled_by       TEXT,              -- 라벨링한 사람
            labeled_dt       TEXT DEFAULT (datetime('now')),
            UNIQUE(doc_id)                      -- 문서당 최신 라벨 1건 유지
        )
    """)
    conn.commit()
    conn.close()


def get_connection():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def load_documents():
    conn = get_connection()
    df = pd.read_sql_query("""
        SELECT d.doc_id, d.file_name, d.file_type, d.raw_text,
               l.is_announcement AS labeled_is_announcement,
               l.fit_score       AS labeled_fit_score,
               l.verdict         AS labeled_verdict,
               l.memo            AS labeled_memo
        FROM documents d
        LEFT JOIN labels l ON d.doc_id = l.doc_id
        ORDER BY d.doc_id
    """, conn)
    conn.close()
    return df


def load_model_prediction(doc_id: int):
    """기존 모델이 이미 판정한 결과가 있으면 참고용으로 같이 보여줌"""
    conn = get_connection()
    cls_df = pd.read_sql_query(
        "SELECT * FROM classification_result WHERE doc_id=? ORDER BY judged_dt DESC LIMIT 1",
        conn, params=(doc_id,)
    )
    fit_df = pd.read_sql_query(
        "SELECT * FROM fit_score_result WHERE doc_id=? ORDER BY judged_dt DESC LIMIT 1",
        conn, params=(doc_id,)
    )
    log_df = pd.read_sql_query(
        "SELECT * FROM judgement_log WHERE doc_id=? ORDER BY created_dt DESC",
        conn, params=(doc_id,)
    )
    conn.close()
    return cls_df, fit_df, log_df


def save_label(doc_id, is_announcement, fit_score, verdict, memo, labeled_by):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO labels (doc_id, is_announcement, fit_score, verdict, memo, labeled_by, labeled_dt)
        VALUES (?, ?, ?, ?, ?, ?, datetime('now'))
        ON CONFLICT(doc_id) DO UPDATE SET
            is_announcement=excluded.is_announcement,
            fit_score=excluded.fit_score,
            verdict=excluded.verdict,
            memo=excluded.memo,
            labeled_by=excluded.labeled_by,
            labeled_dt=excluded.labeled_dt
    """, (doc_id, is_announcement, fit_score, verdict, memo, labeled_by))
    conn.commit()
    conn.close()


def export_training_csv():
    """라벨링 완료된 데이터를 학습용 CSV로 내보내기 (step3/step6 재학습 입력용)"""
    conn = get_connection()
    df = pd.read_sql_query("""
        SELECT d.doc_id, d.raw_text, l.is_announcement, l.fit_score, l.verdict, l.memo
        FROM labels l
        JOIN documents d ON d.doc_id = l.doc_id
        WHERE l.is_announcement IS NOT NULL OR l.fit_score IS NOT NULL
    """, conn)
    conn.close()
    return df


# ------------------------------------------------------------
# Streamlit UI
# ------------------------------------------------------------
def main():
    st.set_page_config(page_title="공고문 라벨링 툴", layout="wide")
    st.title("📋 공고문 판별 라벨링 툴")
    st.caption("실무자가 직접 공고문 여부 / 적합도 점수 / 투찰 판정등급을 입력하는 화면입니다.")

    if not os.path.exists(DB_PATH):
        st.error(f"DB 파일이 없습니다: {DB_PATH}. run_pipeline.py 를 먼저 실행해주세요.")
        return

    init_label_table()
    docs_df = load_documents()

    if docs_df.empty:
        st.warning("documents 테이블에 데이터가 없습니다. step1_extract_text.py로 문서를 먼저 적재해주세요.")
        return

    # ---------------- 사이드바: 문서 선택 & 필터 ----------------
    st.sidebar.header("문서 선택")

    filter_option = st.sidebar.radio(
        "필터", ["전체", "라벨링 안된 문서만", "라벨링 완료된 문서만"]
    )
    if filter_option == "라벨링 안된 문서만":
        filtered_df = docs_df[docs_df["labeled_is_announcement"].isna()]
    elif filter_option == "라벨링 완료된 문서만":
        filtered_df = docs_df[docs_df["labeled_is_announcement"].notna()]
    else:
        filtered_df = docs_df

    st.sidebar.write(f"총 {len(docs_df)}건 중 {len(filtered_df)}건 표시")

    if filtered_df.empty:
        st.info("조건에 맞는 문서가 없습니다.")
        return

    doc_options = [
        f"doc_id={row.doc_id} | {row.file_name} "
        f"{'✅' if pd.notna(row.labeled_is_announcement) else '⬜'}"
        for row in filtered_df.itertuples()
    ]
    selected = st.sidebar.selectbox("문서 선택", doc_options)
    selected_doc_id = int(selected.split("|")[0].replace("doc_id=", "").strip())

    labeled_by = st.sidebar.text_input("라벨링 담당자명", value=st.session_state.get("labeled_by", ""))
    st.session_state["labeled_by"] = labeled_by

    st.sidebar.divider()
    if st.sidebar.button("📥 라벨링 데이터 CSV로 내보내기"):
        export_df = export_training_csv()
        csv = export_df.to_csv(index=False).encode("utf-8-sig")
        st.sidebar.download_button(
            "다운로드", csv, file_name="labeled_training_data.csv", mime="text/csv"
        )

    # ---------------- 메인 화면: 좌(원문) / 우(라벨입력) ----------------
    row = docs_df[docs_df["doc_id"] == selected_doc_id].iloc[0]

    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.subheader(f"📄 원문 (doc_id={selected_doc_id})")
        st.text(f"파일명: {row['file_name']} | 형식: {row['file_type']}")
        st.text_area("문서 원문", row["raw_text"] or "", height=500)

    with col_right:
        st.subheader("🤖 모델 참고 판정 (있는 경우)")
        cls_df, fit_df, log_df = load_model_prediction(selected_doc_id)

        if not cls_df.empty:
            c = cls_df.iloc[0]
            st.info(
                f"모델 분류결과: {'공고문' if c['is_announcement']==1 else '비공고문'} "
                f"(확률={c['probability']:.3f}, 모델={c['model_version']})"
            )
        else:
            st.caption("아직 모델 분류결과 없음")

        if not fit_df.empty:
            f = fit_df.iloc[0]
            st.info(f"모델 적합도판정: {f['verdict']} (점수={f['fit_score']:.1f})")
        else:
            st.caption("아직 모델 적합도판정 없음")

        if not log_df.empty:
            with st.expander("판정 근거 로그 보기"):
                for _, l in log_df.iterrows():
                    st.write(f"[{l['judgement_type']}] {l['final_verdict']}")
                    st.code(l["top_features"], language="json")

        st.divider()
        st.subheader("✍️ 실무자 라벨 입력")

        default_is_ann = row["labeled_is_announcement"]
        default_fit = row["labeled_fit_score"]
        default_verdict = row["labeled_verdict"]
        default_memo = row["labeled_memo"] or ""

        is_announcement = st.radio(
            "이 문서는 공고문입니까?",
            options=[1, 0],
            format_func=lambda x: "공고문 (1)" if x == 1 else "비공고문 (0)",
            index=0 if (pd.isna(default_is_ann) or default_is_ann == 1) else 1,
            horizontal=True,
        )

        fit_score = st.slider(
            "회사-공고 적합도 점수 (0~100)",
            min_value=0, max_value=100,
            value=int(default_fit) if pd.notna(default_fit) else 50,
        )

        verdict = st.selectbox(
            "최종 투찰 판정 등급",
            options=VERDICT_OPTIONS,
            index=VERDICT_OPTIONS.index(default_verdict) if default_verdict in VERDICT_OPTIONS else 0,
        )

        memo = st.text_area(
            "라벨링 근거/메모 (예: 자격요건 미충족 항목, 판단 이유 등)",
            value=default_memo, height=120,
        )

        if st.button("💾 라벨 저장", type="primary", use_container_width=True):
            if not labeled_by:
                st.warning("사이드바에서 라벨링 담당자명을 입력해주세요.")
            else:
                save_label(selected_doc_id, is_announcement, fit_score, verdict, memo, labeled_by)
                st.success(f"doc_id={selected_doc_id} 라벨 저장 완료!")
                st.rerun()

    # ---------------- 하단: 라벨링 진행현황 ----------------
    st.divider()
    total = len(docs_df)
    labeled = docs_df["labeled_is_announcement"].notna().sum()
    st.progress(labeled / total if total else 0, text=f"라벨링 진행률: {labeled}/{total}건")


if __name__ == "__main__":
    main()