-- ============================================================
-- 공고문 판별 시스템 DB 스키마 (3NF 정규화)
-- ============================================================

-- 1. 원천 문서 메타 테이블
CREATE TABLE documents (
    doc_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    file_name        TEXT NOT NULL,
    file_type        TEXT NOT NULL,          -- pdf, hwp, docx, xlsx, image
    raw_text         TEXT,                   -- 추출된 원문 텍스트
    upload_dt        TEXT DEFAULT (datetime('now')),
    source_path      TEXT
);

-- 2. 회사 마스터 테이블 (표준화된 회사정보)
CREATE TABLE companies (
    company_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    biz_reg_no       TEXT UNIQUE,            -- 사업자등록번호 (정규화 키)
    company_name_std TEXT NOT NULL,          -- 표준 회사명
    industry_code    TEXT,
    address           TEXT,
    updated_dt       TEXT DEFAULT (datetime('now'))
);

-- 3. 문서 내 원문 회사명 (정규화 전, 다대다 관계 해소용)
CREATE TABLE document_company_raw (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id           INTEGER NOT NULL,
    raw_company_name TEXT NOT NULL,          -- 문서에서 추출된 원문 회사명
    match_score      REAL,                   -- 마스터DB와 유사도 매칭 점수
    matched_company_id INTEGER,              -- companies.company_id (nullable)
    FOREIGN KEY (doc_id) REFERENCES documents(doc_id),
    FOREIGN KEY (matched_company_id) REFERENCES companies(company_id)
);

-- 4. 추출된 필드 값 (정규화된 key-value, 문서별 다수)
CREATE TABLE extracted_fields (
    field_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id           INTEGER NOT NULL,
    field_name       TEXT NOT NULL,          -- 예: 마감일, 계약금액, 담당자
    field_value      TEXT,
    extraction_method TEXT,                  -- regex / rule / crf
    FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
);

-- 5. 분류 판정 결과 (공고문 여부)
CREATE TABLE classification_result (
    result_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id           INTEGER NOT NULL,
    is_announcement  INTEGER NOT NULL,       -- 0/1
    probability      REAL,                   -- LogisticRegression predict_proba
    model_version    TEXT,
    judged_dt        TEXT DEFAULT (datetime('now')),
    FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
);

-- 6. 회귀 기반 적합도 점수 (회사-공고 매칭도, 0~100 연속값) + 4단계 판정등급
CREATE TABLE fit_score_result (
    score_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id           INTEGER NOT NULL,
    company_id       INTEGER NOT NULL,
    fit_score        REAL NOT NULL,          -- Ridge 회귀 예측값 (0~100)
    verdict          TEXT,                   -- 투찰가능 / 투찰대기 / 공동수급검토 / 투찰불가
    model_version    TEXT,
    judged_dt        TEXT DEFAULT (datetime('now')),
    FOREIGN KEY (doc_id) REFERENCES documents(doc_id),
    FOREIGN KEY (company_id) REFERENCES companies(company_id)
);

-- 7. 판정 근거 로그 (설명가능성)
CREATE TABLE judgement_log (
    log_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id           INTEGER NOT NULL,
    judgement_type   TEXT NOT NULL,          -- 'classification' or 'fit_score'
    top_features     TEXT,                   -- JSON 문자열: [["입찰",0.42],["공고",0.31]...]
    matched_rules    TEXT,                   -- JSON 문자열: 매칭된 정규식/키워드 규칙
    company_match_score REAL,
    final_verdict    TEXT,
    created_dt       TEXT DEFAULT (datetime('now')),
    FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
);

CREATE INDEX idx_doc_company_raw ON document_company_raw(doc_id);
CREATE INDEX idx_extracted_fields_doc ON extracted_fields(doc_id);
CREATE INDEX idx_judgement_doc ON judgement_log(doc_id);