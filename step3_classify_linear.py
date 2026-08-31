# -*- coding: utf-8 -*-
"""
3단계: 공고문 판별 - LogisticRegression + RandomForest 소프트보팅 앙상블
딥러닝 미사용. TF-IDF + (LogisticRegression, RandomForest) VotingClassifier(soft).
판정 근거:
  - LR: 계수(coefficient) x TF-IDF 값 = 기여 키워드
  - RF: feature_importances_ 기반 기여 키워드
  두 모델 근거를 함께 로그에 남김
"""
import json
import pickle
import sqlite3

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

DB_PATH = "db/pipeline.db"
MODEL_PATH = "models/clf_pipeline.pkl"
MODEL_VERSION = "lr_rf_ensemble_v1"


def build_pipeline():
    lr = LogisticRegression(max_iter=1000, class_weight="balanced")
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=8, class_weight="balanced", random_state=42
    )
    ensemble = VotingClassifier(
        estimators=[("lr", lr), ("rf", rf)],
        voting="soft",   # 확률 평균 -> 임계값 조정 및 근거 산출에 유리
    )
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
        ("clf", ensemble),
    ])


def train(token_texts, labels):
    """
    token_texts: 형태소분석된 텍스트 리스트 (step2 결과의 token_text)
    labels: 0/1 라벨 리스트 (공고문 여부, 사람이 라벨링한 학습데이터)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        token_texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    print(classification_report(y_test, y_pred))

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"[모델저장완료] {MODEL_PATH}")
    return pipeline


def load_pipeline():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def predict_with_reason(pipeline, doc_id: int, token_text: str, top_n: int = 5):
    """
    단일 문서 판별 + 근거 추출 (LR 근거 + RF 근거 각각 산출 후 함께 기록)
    """
    tfidf = pipeline.named_steps["tfidf"]
    ensemble = pipeline.named_steps["clf"]  # VotingClassifier(soft)
    lr = ensemble.named_estimators_["lr"]
    rf = ensemble.named_estimators_["rf"]
    feature_names = tfidf.get_feature_names_out()
    doc_vec = tfidf.transform([token_text]).toarray()[0]

    # 최종 앙상블(soft voting) 확률/예측
    proba = ensemble.predict_proba([doc_vec])[0]
    pred = int(np.argmax(proba))
    probability = float(proba[pred])

    # 개별 모델 확률 (근거 비교용)
    lr_proba = float(lr.predict_proba([doc_vec])[0][1])
    rf_proba = float(rf.predict_proba([doc_vec])[0][1])

    # LR 근거: coef x tfidf value
    lr_contribution = doc_vec * lr.coef_[0]
    lr_top_idx = np.argsort(np.abs(lr_contribution))[::-1][:top_n]
    lr_top_features = [
        (feature_names[i], round(float(lr_contribution[i]), 4))
        for i in lr_top_idx if doc_vec[i] > 0
    ]

    # RF 근거: feature_importances_ (전역 중요도) x 문서 내 등장여부
    rf_importance = rf.feature_importances_
    rf_contribution = doc_vec * rf_importance
    rf_top_idx = np.argsort(rf_contribution)[::-1][:top_n]
    rf_top_features = [
        (feature_names[i], round(float(rf_contribution[i]), 4))
        for i in rf_top_idx if doc_vec[i] > 0
    ]

    result = {
        "doc_id": doc_id,
        "is_announcement": pred,
        "probability": round(probability, 4),
        "lr_probability": round(lr_proba, 4),
        "rf_probability": round(rf_proba, 4),
        "lr_top_features": lr_top_features,
        "rf_top_features": rf_top_features,
        "model_version": MODEL_VERSION,
    }
    save_classification_result(result)
    return result


def save_classification_result(result: dict):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """INSERT INTO classification_result
           (doc_id, is_announcement, probability, model_version)
           VALUES (?, ?, ?, ?)""",
        (result["doc_id"], result["is_announcement"], result["probability"],
         result["model_version"]),
    )

    # LR/RF 두 모델의 근거를 함께 JSON으로 기록
    combined_features = {
        "ensemble_probability": result["probability"],
        "lr_probability": result["lr_probability"],
        "rf_probability": result["rf_probability"],
        "lr_top_features": result["lr_top_features"],
        "rf_top_features": result["rf_top_features"],
    }
    verdict_text = "공고문" if result["is_announcement"] == 1 else "비공고문"
    verdict_reason = (
        f"{verdict_text} (앙상블확률={result['probability']}) | "
        f"LR확률={result['lr_probability']}(근거:{result['lr_top_features'][:3]}) | "
        f"RF확률={result['rf_probability']}(근거:{result['rf_top_features'][:3]})"
    )

    cur.execute(
        """INSERT INTO judgement_log
           (doc_id, judgement_type, top_features, final_verdict)
           VALUES (?, ?, ?, ?)""",
        (result["doc_id"], "classification",
         json.dumps(combined_features, ensure_ascii=False),
         verdict_reason),
    )
    conn.commit()
    conn.close()
    print(f"[판정저장] doc_id={result['doc_id']} -> {verdict_text} "
          f"(앙상블확률={result['probability']}, LR={result['lr_probability']}, RF={result['rf_probability']})")
    print(f"   LR근거: {result['lr_top_features']}")
    print(f"   RF근거: {result['rf_top_features']}")


if __name__ == "__main__":
    # ===== 예시: 학습 데이터로 모델 학습 =====
    # 실제로는 라벨링된 데이터셋(csv 등)을 불러와야 함
    sample_texts = [
        "입찰 공고 사업자 선정 계약 체결 마감일 제안요청서",
        "회사 소개 및 연혁 안내 자료",
        "제안요청서 RFP 견적서 제출 입찰참가 자격요건",
        "직원 워크숍 사진 후기 게시글",
    ]
    sample_labels = [1, 0, 1, 0]

    pipeline = train(sample_texts, sample_labels)

    # ===== 예시: 단일 문서 판별 =====
    predict_with_reason(pipeline, doc_id=1, token_text=sample_texts[0])