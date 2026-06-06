"""
predict/evaluator.py
모델 예측 성능 평가 및 백테스트 모듈
"""

import logging
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from config.settings import PredictConfig, RiskConfig

logger = logging.getLogger("predict")


class Evaluator:
    """
    모델 성능 평가 및 백테스트 클래스

    사용 예:
        from predict.evaluator import evaluator

        # 모델 성능 평가
        metrics = evaluator.evaluate(y_test, y_pred, y_prob)

        # 백테스트
        bt_result = evaluator.backtest(df, pred_series)
    """

    # ─────────────────────────────────────────────
    # 모델 성능 평가
    # ─────────────────────────────────────────────

    def evaluate(
        self,
        y_test : pd.Series,
        y_pred : np.ndarray,
        y_prob : np.ndarray,
    ) -> dict:
        """
        분류 모델 성능 지표 계산.

        Args:
            y_test: 실제 레이블 (0/1)
            y_pred: 예측 레이블 (0/1)
            y_prob: 상승 예측 확률 (0~1)

        Returns:
            dict: 정확도, 정밀도, 재현율, F1, AUC 등
        """
        acc  = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec  = float(recall_score(y_test, y_pred, zero_division=0))
        f1   = float(f1_score(y_test, y_pred, zero_division=0))
        auc  = float(roc_auc_score(y_test, y_prob)) \
               if len(np.unique(y_test)) > 1 else 0.5
        cm   = confusion_matrix(y_test, y_pred)

        result = {
            "정확도"   : round(acc,  4),
            "정밀도"   : round(prec, 4),
            "재현율"   : round(rec,  4),
            "F1_점수"  : round(f1,   4),
            "AUC"      : round(auc,  4),
            "혼동_행렬": cm.tolist(),
            "상승_예측_정확도": round(
                float(cm[1][1] / (cm[1][0] + cm[1][1] + 1e-9)), 4
            ),
            "하락_예측_정확도": round(
                float(cm[0][0] / (cm[0][0] + cm[0][1] + 1e-9)), 4
            ),
        }

        logger.info("모델 평가 완료: 정확도=%.2f%%, AUC=%.4f",
                    acc * 100, auc)
        return result

    # ─────────────────────────────────────────────
    # 백테스트
    # ─────────────────────────────────────────────

    def backtest(
        self,
        df          : pd.DataFrame,
        pred_series : pd.DataFrame,
        initial_cash: float = 1_000_000,
        commission  : float = 0.00015,
    ) -> dict:
        """
        예측 기반 단순 백테스트.
        - 상승 예측 시 매수 보유
        - 하락 예측 시 현금 보유

        Args:
            df          : OHLCV DataFrame
            pred_series : predict_series() 반환값
            initial_cash: 초기 자본 (기본 100만원)
            commission  : 수수료율 (기본 0.015%)

        Returns:
            dict: 백테스트 결과
        """
        # 날짜 정렬 및 공통 구간
        close       = df["close"].reindex(pred_series.index).dropna()
        pred_aligned = pred_series.reindex(close.index).dropna()
        common_idx  = close.index.intersection(pred_aligned.index)

        if len(common_idx) < 10:
            logger.warning("백테스트 데이터 부족: %d개", len(common_idx))
            return {}

        close = close.loc[common_idx]
        preds = pred_aligned.loc[common_idx]

        # 포지션: 1=보유, 0=현금
        position  = (preds["direction"] == "상승").astype(int).shift(1).fillna(0)
        daily_ret = close.pct_change().fillna(0)

        # 전략 수익률 (수수료 반영)
        trade_cost    = position.diff().abs() * commission
        strategy_ret  = position * daily_ret - trade_cost

        # 벤치마크: 단순 보유 (Buy & Hold)
        bnh_ret = daily_ret

        # 누적 수익률
        strategy_cum = (1 + strategy_ret).cumprod()
        bnh_cum      = (1 + bnh_ret).cumprod()

        # 포트폴리오 가치
        strategy_value = initial_cash * strategy_cum
        bnh_value      = initial_cash * bnh_cum

        # 성과 지표 계산
        total_ret_strategy = float(strategy_cum.iloc[-1] - 1)
        total_ret_bnh      = float(bnh_cum.iloc[-1] - 1)

        ann_factor = RiskConfig.ANNUALIZE_FACTOR
        ann_ret    = float((1 + total_ret_strategy) ** (ann_factor / len(strategy_ret)) - 1)
        ann_vol    = float(strategy_ret.std() * np.sqrt(ann_factor))

        rf_daily   = RiskConfig.RISK_FREE_RATE / ann_factor
        sharpe     = float((strategy_ret.mean() - rf_daily) / (strategy_ret.std() + 1e-9)
                           * np.sqrt(ann_factor))

        # MDD
        rolling_max = strategy_cum.cummax()
        drawdown    = (strategy_cum / rolling_max) - 1
        mdd         = float(drawdown.min())

        # 승률
        win_rate = float((strategy_ret > 0).mean())

        result = {
            # 전략 성과
            "전략_누적수익률"  : round(total_ret_strategy, 4),
            "전략_연간수익률"  : round(ann_ret, 4),
            "전략_변동성"      : round(ann_vol, 4),
            "전략_샤프비율"    : round(sharpe, 4),
            "전략_MDD"        : round(mdd, 4),
            "전략_승률"        : round(win_rate, 4),

            # 벤치마크 (Buy & Hold) 비교
            "BnH_누적수익률"   : round(total_ret_bnh, 4),
            "초과수익률"        : round(total_ret_strategy - total_ret_bnh, 4),

            # 시계열 (시각화용)
            "strategy_value"  : strategy_value,
            "bnh_value"       : bnh_value,
            "strategy_cum"    : strategy_cum,
            "bnh_cum"         : bnh_cum,
            "drawdown_series" : drawdown,
            "position_series" : position,
        }

        logger.info(
            "백테스트 완료: 전략 %.2f%% / BnH %.2f%% (초과 %.2f%%)",
            total_ret_strategy * 100,
            total_ret_bnh * 100,
            (total_ret_strategy - total_ret_bnh) * 100,
        )
        return result

    # ─────────────────────────────────────────────
    # 요약 리포트
    # ─────────────────────────────────────────────

    def summary(
        self,
        train_result : dict,
        bt_result    : dict | None = None,
    ) -> dict:
        """
        학습 결과 + 백테스트 결과 통합 요약.

        Args:
            train_result: model.train() 반환값
            bt_result   : backtest() 반환값 (선택)

        Returns:
            dict: 통합 요약
        """
        metrics = self.evaluate(
            train_result["y_test"],
            train_result["y_pred"],
            train_result["y_prob"],
        )

        result = {
            "종목"          : train_result.get("ticker", ""),
            "예측_기간"     : f"{train_result.get('horizon', 5)}일",
            "학습_샘플수"   : train_result.get("train_samples", 0),
            "테스트_샘플수" : train_result.get("test_samples", 0),
            "모델_성능"     : metrics,
        }

        if bt_result:
            result["백테스트"] = {
                k: v for k, v in bt_result.items()
                if not isinstance(v, pd.Series)
            }

        logger.info("[%s] 평가 요약 완료", result["종목"])
        return result


# ─────────────────────────────────────────────
# 싱글턴 인스턴스
# ─────────────────────────────────────────────
evaluator = Evaluator()