# -*- coding: utf-8 -*-
"""
6단계: 선형 회귀 모델 (Ridge)로 회사-공고 적합도 점수(0~100) 산출
분류(LogisticRegression)와 별개로, "얼마나 적합한가"를 연속값으로 추정.
근거: Ridge 계수(coef_) 기반 피처 기여도 산출
"""
import json
import pickle
import sqlite3

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

DB_PATH = "db/pipeline.db"
MODEL_PATH = "models/fit_score_ridge.pkl"
MODEL_VERSION = "ridge_fit_v1"

# 회귀에 사용할 피처 정의 (규칙기반으로 산출된 수치형 피처들)
FEATURE_NAMES = [
    "keyword_hit_score",     # 공고 키워드 매칭 개수
    "company_match_score",   # 회사명 유사도 매칭 점수 (0~100)
    "field_completeness",    # 추출된 필드 개수 비율 (0~1)
    "industry_match",        # 업종코드 일치 여부 (0/1)
    "doc_length_norm",       # 문서 길이 정규화값
]

# ---------------------------------------------------------
# 판정 등급 기준 (fit_score 0~100 -> 4단계 등급)
# 필요에 따라 임계값(THRESHOLDS)은 조정 가능
# ---------------------------------------------------------
THRESHOLDS = {
    "투찰가능":     80,   # 80점 이상
    "투찰대기":     60,   # 60점 이상 ~ 80점 미만
    "공동수급검토":  40,   # 40점 이상 ~ 60점 미만
    "투찰불가":      0,    # 40점 미만
}

VERDICT_REASON_TEMPLATE = {
    "투찰가능":     "적합도 {score}점(기준 80점 이상) - 회사요건, 사업자매칭, 공고요건이 모두 충족되어 즉시 투찰 가능",
    "투찰대기":     "적합도 {score}점(기준 60~80점) - 요건은 대체로 충족하나 일부 미흡항목 확인 후 투찰 검토 필요",
    "공동수급검토": "적합도 {score}점(기준 40~60점) - 단독 요건 충족 미흡, 공동수급체 구성 검토 필요",
    "투찰불가":     "적합도 {score}점(기준 40점 미만) - 핵심 요건 미충족으로 투찰 불가",
}


def score_to_verdict(score: float) -> str:
    """0~100 회귀 예측값 -> 4단계 판정 등급 변환"""
    if score >= THRESHOLDS["투찰가능"]:
        return "투찰가능"
    elif score >= THRESHOLDS["투찰대기"]:
        return "투찰대기"
    elif score >= THRESHOLDS["공동수급검토"]:
        return "공동수급검토"
    else:
        return "투찰불가"


def build_verdict_reason(score: float, top_features: list, verdict: str) -> str:
    """숫자근거(top_features) + 등급기준을 결합한 서술형 근거 문장 생성"""
    base_reason = VERDICT_REASON_TEMPLATE[verdict].format(score=round(score, 1))
    feature_desc = ", ".join(f"{name}={val:+.3f}" for name, val in top_features[:3])
    return f"{base_reason} | 주요 기여요인: {feature_desc}"


def build_pipeline():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("reg", Ridge(alpha=1.0)),
    ])


def train(X, y):
    """
    X: shape (n_samples, len(FEATURE_NAMES)) 의 피처 행렬
    y: 실제 적합도 점수 (0~100), 과거 라벨링/전문가 평가 데이터
    """
    X = np.array(X)
    y = np.array(y)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    print(f"MAE={mean_absolute_error(y_test, y_pred):.3f}, R2={r2_score(y_test, y_pred):.3f}")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"[회귀모델저장완료] {MODEL_PATH}")
    return pipeline


def load_pipeline():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def predict_fit_score_with_reason(pipeline, doc_id: int, company_id: int, feature_dict: dict):
    """
    feature_dict: {"keyword_hit_score":3, "company_match_score":92.5, ...} (FEATURE_NAMES 순서 맞춰야 함)
    """
    x = np.array([[feature_dict[name] for name in FEATURE_NAMES]])

    pred_score = float(pipeline.predict(x)[0])
    pred_score = max(0.0, min(100.0, pred_score))  # 0~100 클리핑

    # 근거 추출: (표준화된 x값) x (회귀계수)
    scaler = pipeline.named_steps["scaler"]
    reg = pipeline.named_steps["reg"]
    x_scaled = scaler.transform(x)[0]
    contribution = x_scaled * reg.coef_

    top_features = sorted(
        zip(FEATURE_NAMES, [round(float(c), 4) for c in contribution]),
        key=lambda t: abs(t[1]), reverse=True
    )

    # 숫자 점수 -> 4단계 판정 등급 + 서술형 근거
    verdict = score_to_verdict(pred_score)
    verdict_reason = build_verdict_reason(pred_score, top_features, verdict)

    result = {
        "doc_id": doc_id,
        "company_id": company_id,
        "fit_score": round(pred_score, 2),
        "verdict": verdict,
        "verdict_reason": verdict_reason,
        "top_features": top_features,
        "model_version": MODEL_VERSION,
    }
    save_fit_score_result(result)
    return result


def save_fit_score_result(result: dict):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """INSERT INTO fit_score_result (doc_id, company_id, fit_score, verdict, model_version)
           VALUES (?, ?, ?, ?, ?)""",
        (result["doc_id"], result["company_id"], result["fit_score"],
         result["verdict"], result["model_version"]),
    )
    cur.execute(
        """INSERT INTO judgement_log
           (doc_id, judgement_type, top_features, company_match_score, final_verdict)
           VALUES (?, ?, ?, ?, ?)""",
        (result["doc_id"], "fit_score",
         json.dumps(result["top_features"], ensure_ascii=False),
         result["fit_score"],
         result["verdict_reason"]),
    )
    conn.commit()
    conn.close()
    print(f"[적합도판정저장] doc_id={result['doc_id']}, company_id={result['company_id']} "
          f"-> 판정등급={result['verdict']} (점수={result['fit_score']})")
    print(f"   근거: {result['verdict_reason']}")


if __name__ == "__main__":
    # ===== 예시 학습 데이터 (실제로는 과거 이력 데이터 사용) =====
    sample_X = [
        [3, 92.5, 0.8, 1, 0.6],
        [0, 40.0, 0.2, 0, 0.3],
        [4, 100.0, 1.0, 1, 0.9],
        [1, 55.0, 0.4, 0, 0.4],
        [2, 70.0, 0.6, 1, 0.5],
        [5, 98.0, 0.9, 1, 0.8],
    ]
    sample_y = [78, 25, 95, 40, 60, 90]  # 실제 적합도 라벨 (0~100)

    pipeline = train(sample_X, sample_y)

    # ===== 예시 단일 예측 (판정등급까지 출력) =====
    result = predict_fit_score_with_reason(
        pipeline, doc_id=1, company_id=1,
        feature_dict={
            "keyword_hit_score": 3,
            "company_match_score": 92.5,
            "field_completeness": 0.8,
            "industry_match": 1,
            "doc_length_norm": 0.6,
        }
    )
    print("\n=== 최종 판정 결과 ===")
    print(f"판정: {result['verdict']}")
    print(f"점수: {result['fit_score']}")
    print(f"근거: {result['verdict_reason']}")

    # ===== 예시: 4개 등급 전부 확인해보기 =====
    print("\n=== 등급 구간 테스트 ===")
    for test_score in [95, 70, 50, 20]:
        v = score_to_verdict(test_score)
        print(f"점수 {test_score} -> {v}")