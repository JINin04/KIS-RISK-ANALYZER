"""
predict/model.py
XGBoost 기반 위험 수준 예측 모델
"""

import logging
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score
from xgboost import XGBClassifier
from config.settings import PredictConfig
from predict.feature_engineer import feature_engineer

logger = logging.getLogger("predict")


class RiskPredictor:
    """
    XGBoost 기반 위험 수준 예측 클래스

    사용 예:
        from predict.model import risk_predictor

        result = risk_predictor.train(df, ticker="005930")
        pred   = risk_predictor.predict(df)
    """

    def __init__(self):
        self.model    : XGBClassifier | None = None
        self.scaler   : StandardScaler | None = None
        self.ticker   : str  = ""
        self.horizon  : int  = PredictConfig.FORECAST_HORIZON
        self.is_trained: bool = False

        self.save_dir = PredictConfig.MODEL_SAVE_DIR
        self.save_dir.mkdir(parents=True, exist_ok=True)

    # ─────────────────────────────────────────────
    # 학습
    # ─────────────────────────────────────────────

    def train(
        self,
        df      : pd.DataFrame,
        ticker  : str = "",
        horizon : int = PredictConfig.FORECAST_HORIZON,
        n_splits: int = 3,
    ) -> dict:
        """
        XGBoost 모델 학습.

        Args:
            df      : OHLCV DataFrame
            ticker  : 종목코드
            horizon : 예측 기간 (거래일)
            n_splits: 시계열 교차검증 분할 수

        Returns:
            dict: 학습 결과
        """
        self.ticker  = ticker
        self.horizon = horizon

        logger.info("[%s] 모델 학습 시작 (horizon=%d일)", ticker, horizon)

        # 피처 생성
        X, y = feature_engineer.build(df, horizon)

        if len(X) < 30:
            raise ValueError(
                f"학습 데이터 부족: {len(X)}개 (최소 30개 필요). "
                "조회 기간을 늘려주세요."
            )

        # 타겟 이진 분류
        y_binary = (y > 0).astype(int)

        # 학습/테스트 분할
        split_idx = int(len(X) * PredictConfig.TRAIN_RATIO)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y_binary.iloc[:split_idx], y_binary.iloc[split_idx:]

        if len(X_test) == 0:
            X_test = X.iloc[-5:]
            y_test = y_binary.iloc[-5:]

        # 스케일링
        self.scaler  = StandardScaler()
        X_train_sc   = self.scaler.fit_transform(X_train)
        X_test_sc    = self.scaler.transform(X_test)

        # 시계열 교차검증
        n_splits  = min(n_splits, max(2, len(X_train) // 20))
        tscv      = TimeSeriesSplit(n_splits=n_splits)
        cv_aucs   = []

        for tr_idx, val_idx in tscv.split(X_train_sc):
            X_tr, X_val = X_train_sc[tr_idx], X_train_sc[val_idx]
            y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]

            if len(np.unique(y_val)) < 2:
                continue

            tmp = self._build_model()
            tmp.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
            y_prob = tmp.predict_proba(X_val)[:, 1]
            cv_aucs.append(roc_auc_score(y_val, y_prob))

        # 최종 모델
        self.model = self._build_model()
        self.model.fit(
            X_train_sc, y_train,
            eval_set=[(X_test_sc, y_test)],
            verbose=False,
        )
        self.is_trained = True

        # 평가
        y_pred      = self.model.predict(X_test_sc)
        y_prob_test = self.model.predict_proba(X_test_sc)[:, 1]
        acc         = accuracy_score(y_test, y_pred)
        auc         = roc_auc_score(y_test, y_prob_test) \
                      if len(np.unique(y_test)) > 1 else 0.5

        fi_df = feature_engineer.feature_importance_df(
            self.model.feature_importances_
        )

        result = {
            "ticker"           : ticker,
            "horizon"          : horizon,
            "train_samples"    : len(X_train),
            "test_samples"     : len(X_test),
            "accuracy"         : round(float(acc), 4),
            "auc"              : round(float(auc), 4),
            "cv_auc_mean"      : round(float(np.mean(cv_aucs)), 4) if cv_aucs else None,
            "cv_auc_std"       : round(float(np.std(cv_aucs)),  4) if cv_aucs else None,
            "feature_importance": fi_df,
            "y_test"           : y_test,
            "y_pred"           : y_pred,
            "y_prob"           : y_prob_test,
            "test_index"       : X_test.index,
        }

        logger.info("[%s] 학습 완료 → 정확도: %.2f%%, AUC: %.4f",
                    ticker, acc * 100, auc)
        self._save(ticker)
        return result

    # ─────────────────────────────────────────────
    # 예측
    # ─────────────────────────────────────────────

    def predict(self, df: pd.DataFrame) -> dict:
        """최신 데이터 기반 향후 위험 수준 예측"""
        if not self.is_trained or self.model is None:
            raise RuntimeError("모델 학습 필요. train()을 먼저 호출하세요.")

        X = feature_engineer.build_inference(df)
        if X.empty:
            raise ValueError("예측용 피처 생성 실패: 데이터 부족")

        X_latest = X.iloc[[-1]]
        X_scaled = self.scaler.transform(X_latest)

        prob      = self.model.predict_proba(X_scaled)[0]
        fall_prob = float(prob[0])
        rise_prob = float(prob[1])
        direction = "상승" if rise_prob > 0.5 else "하락"

        result = {
            "ticker"    : self.ticker,
            "horizon"   : self.horizon,
            "rise_prob" : round(rise_prob, 4),
            "fall_prob" : round(fall_prob, 4),
            "direction" : direction,
            "risk_level": self._prob_to_risk(fall_prob),
            "confidence": self._prob_to_confidence(max(rise_prob, fall_prob)),
        }

        logger.info("[%s] 예측: %s (상승 %.1f%% / 하락 %.1f%%)",
                    self.ticker, direction,
                    rise_prob * 100, fall_prob * 100)
        return result

    def predict_series(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        전체 기간 롤링 예측 시계열 생성 (시각화용).

        Args:
            df: OHLCV DataFrame

        Returns:
            pd.DataFrame: {rise_prob, fall_prob, direction, risk_level}
        """
        if not self.is_trained or self.model is None:
            raise RuntimeError("모델 학습 필요.")

        X = feature_engineer.build_inference(df)

        if X.empty:
            raise ValueError("피처 생성 실패: 데이터 부족")

        # 최소 데이터 체크 완화 (10개 이상이면 진행)
        if len(X) < 10:
            raise ValueError(f"데이터 부족: {len(X)}개 (최소 10개 필요)")

        X_scaled = self.scaler.transform(X)
        probs    = self.model.predict_proba(X_scaled)

        result_df = pd.DataFrame({
            "rise_prob"  : probs[:, 1],
            "fall_prob"  : probs[:, 0],
            "direction"  : ["상승" if p > 0.5 else "하락" for p in probs[:, 1]],
            "risk_level" : [self._prob_to_risk(p) for p in probs[:, 0]],
        }, index=X.index)

        logger.debug("롤링 예측 완료: %d개", len(result_df))
        return result_df

    # ─────────────────────────────────────────────
    # 저장 / 로드
    # ─────────────────────────────────────────────

    def _save(self, ticker: str) -> None:
        path = self.save_dir / f"{ticker}_model.pkl"
        with open(path, "wb") as f:
            pickle.dump({
                "model"        : self.model,
                "scaler"       : self.scaler,
                "ticker"       : self.ticker,
                "horizon"      : self.horizon,
                "feature_cols" : feature_engineer.feature_cols,
            }, f)
        logger.info("모델 저장: %s", path)

    def load(self, ticker: str) -> bool:
        path = self.save_dir / f"{ticker}_model.pkl"
        if not path.exists():
            return False
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.model                    = data["model"]
        self.scaler                   = data["scaler"]
        self.ticker                   = data["ticker"]
        self.horizon                  = data["horizon"]
        feature_engineer.feature_cols = data["feature_cols"]
        self.is_trained               = True
        logger.info("모델 로드: %s", ticker)
        return True

    # ─────────────────────────────────────────────
    # 내부 메서드
    # ─────────────────────────────────────────────

    @staticmethod
    def _build_model() -> XGBClassifier:
        return XGBClassifier(
            n_estimators         = 200,
            max_depth            = 4,
            learning_rate        = 0.05,
            subsample            = 0.8,
            colsample_bytree     = 0.8,
            reg_alpha            = 0.1,
            reg_lambda           = 1.0,
            random_state         = 42,
            eval_metric          = "auc",
            early_stopping_rounds= 20,
            verbosity            = 0,
        )

    @staticmethod
    def _prob_to_risk(fall_prob: float) -> str:
        if fall_prob >= 0.65:
            return "높음"
        elif fall_prob >= 0.45:
            return "보통"
        return "낮음"

    @staticmethod
    def _prob_to_confidence(max_prob: float) -> str:
        if max_prob >= 0.70:
            return "높음"
        elif max_prob >= 0.55:
            return "보통"
        return "낮음"


# ─────────────────────────────────────────────
# 싱글턴 인스턴스
# ─────────────────────────────────────────────
risk_predictor = RiskPredictor()