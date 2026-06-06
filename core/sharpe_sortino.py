"""
core/sharpe_sortino.py
샤프 비율 / 소르티노 비율 계산 모듈

지표 설명:
    - 샤프 비율   : 초과 수익률 / 전체 변동성
                   위험 한 단위당 얼마나 수익을 냈는지
                   값이 클수록 위험 대비 수익이 좋음
                   1 이상 = 양호, 2 이상 = 우수, 3 이상 = 탁월

    - 소르티노 비율 : 초과 수익률 / 하방 변동성
                    손실 위험만을 고려한 수익 효율성
                    샤프 비율보다 투자자 관점에 더 적합
                    (상승 변동성은 위험이 아니므로 제외)

    - 칼마 비율   : 연간 수익률 / |MDD|
                   최대 손실 대비 수익률
"""

import logging
import numpy as np
import pandas as pd
from config.settings import RiskConfig

logger = logging.getLogger("core")


class SharpeSortino:
    """
    샤프 / 소르티노 / 칼마 비율 계산 클래스

    사용 예:
        from core.sharpe_sortino import sharpe_sortino

        sharpe  = sharpe_sortino.sharpe(returns)
        sortino = sharpe_sortino.sortino(returns)
        calmar  = sharpe_sortino.calmar(returns, close)
        summary = sharpe_sortino.summary(returns, close)
    """

    # ─────────────────────────────────────────────
    # 샤프 비율
    # ─────────────────────────────────────────────

    def sharpe(
        self,
        returns: pd.Series,
        risk_free_rate: float = RiskConfig.RISK_FREE_RATE,
        annualize: bool = True,
    ) -> float:
        """
        샤프 비율 계산.

        공식: Sharpe = (E(R) - Rf) / σ × √252

        Args:
            returns       : 일간 수익률 시계열
            risk_free_rate: 무위험 수익률 (연율, 기본 3.5%)
            annualize     : 연율화 여부

        Returns:
            float: 샤프 비율
        """
        self._validate(returns)

        # 일간 무위험 수익률로 변환
        rf_daily      = risk_free_rate / RiskConfig.ANNUALIZE_FACTOR
        excess_return = returns - rf_daily

        mean_excess = float(excess_return.mean())
        std_excess  = float(excess_return.std())

        if std_excess == 0:
            logger.warning("변동성이 0입니다. 샤프 비율 계산 불가.")
            return float("nan")

        sharpe = mean_excess / std_excess
        if annualize:
            sharpe *= np.sqrt(RiskConfig.ANNUALIZE_FACTOR)

        logger.debug("샤프 비율: %.4f", sharpe)
        return float(sharpe)

    def rolling_sharpe(
        self,
        returns: pd.Series,
        window: int = RiskConfig.ROLLING_WINDOW,
        risk_free_rate: float = RiskConfig.RISK_FREE_RATE,
    ) -> pd.Series:
        """
        롤링 샤프 비율 시계열 (시각화용).

        Args:
            returns       : 일간 수익률 시계열
            window        : 롤링 윈도우 (기본: 20 거래일)
            risk_free_rate: 무위험 수익률 (연율)

        Returns:
            pd.Series: 롤링 샤프 비율 시계열
        """
        self._validate(returns)

        rf_daily      = risk_free_rate / RiskConfig.ANNUALIZE_FACTOR
        excess_return = returns - rf_daily

        roll_mean = excess_return.rolling(window).mean()
        roll_std  = excess_return.rolling(window).std()

        roll_sharpe = (roll_mean / roll_std) * np.sqrt(RiskConfig.ANNUALIZE_FACTOR)

        logger.debug("롤링 샤프 비율 계산 완료 (window=%d)", window)
        return roll_sharpe.dropna()

    # ─────────────────────────────────────────────
    # 소르티노 비율
    # ─────────────────────────────────────────────

    def sortino(
        self,
        returns: pd.Series,
        risk_free_rate: float = RiskConfig.RISK_FREE_RATE,
        target_return: float = 0.0,
        annualize: bool = True,
    ) -> float:
        """
        소르티노 비율 계산.

        공식: Sortino = (E(R) - Rf) / σ_d × √252
              σ_d = 하방 편차 (목표 수익률 미만 수익률의 표준편차)

        Args:
            returns       : 일간 수익률 시계열
            risk_free_rate: 무위험 수익률 (연율)
            target_return : 목표 수익률 (기본 0, 손실만 위험으로 간주)
            annualize     : 연율화 여부

        Returns:
            float: 소르티노 비율
        """
        self._validate(returns)

        rf_daily      = risk_free_rate / RiskConfig.ANNUALIZE_FACTOR
        excess_return = returns.mean() - rf_daily

        # 하방 편차: 목표 수익률 미만인 수익률만 사용
        downside_returns = returns[returns < target_return]

        if len(downside_returns) == 0:
            logger.warning("하방 수익률 데이터가 없습니다.")
            return float("inf")

        downside_std = float(downside_returns.std())

        if downside_std == 0:
            logger.warning("하방 편차가 0입니다.")
            return float("nan")

        sortino = excess_return / downside_std
        if annualize:
            sortino *= np.sqrt(RiskConfig.ANNUALIZE_FACTOR)

        logger.debug("소르티노 비율: %.4f", sortino)
        return float(sortino)

    def rolling_sortino(
        self,
        returns: pd.Series,
        window: int = RiskConfig.ROLLING_WINDOW,
        risk_free_rate: float = RiskConfig.RISK_FREE_RATE,
    ) -> pd.Series:
        """
        롤링 소르티노 비율 시계열 (시각화용).

        Args:
            returns       : 일간 수익률 시계열
            window        : 롤링 윈도우
            risk_free_rate: 무위험 수익률 (연율)

        Returns:
            pd.Series: 롤링 소르티노 비율
        """
        self._validate(returns)

        rf_daily = risk_free_rate / RiskConfig.ANNUALIZE_FACTOR

        def _sortino_window(r: pd.Series) -> float:
            excess   = r.mean() - rf_daily
            downside = r[r < 0]
            if len(downside) == 0 or downside.std() == 0:
                return float("nan")
            return float(excess / downside.std() * np.sqrt(RiskConfig.ANNUALIZE_FACTOR))

        roll_sortino = returns.rolling(window).apply(_sortino_window, raw=False)
        logger.debug("롤링 소르티노 비율 계산 완료 (window=%d)", window)
        return roll_sortino.dropna()

    # ─────────────────────────────────────────────
    # 칼마 비율
    # ─────────────────────────────────────────────

    def calmar(
        self,
        returns: pd.Series,
        close: pd.Series,
    ) -> float:
        """
        칼마 비율 계산.

        공식: Calmar = 연간 수익률 / |MDD|

        Args:
            returns: 일간 수익률 시계열
            close  : 종가 시계열 (MDD 계산용)

        Returns:
            float: 칼마 비율
        """
        self._validate(returns)

        from core.drawdown import drawdown as dd_module

        annual_return = float(returns.mean() * RiskConfig.ANNUALIZE_FACTOR)
        mdd_value     = abs(dd_module.mdd(close))

        if mdd_value == 0:
            logger.warning("MDD가 0입니다. 칼마 비율 계산 불가.")
            return float("nan")

        calmar = annual_return / mdd_value
        logger.debug("칼마 비율: %.4f", calmar)
        return float(calmar)

    # ─────────────────────────────────────────────
    # 요약
    # ─────────────────────────────────────────────

    def summary(
        self,
        returns: pd.Series,
        close: pd.Series | None = None,
        ticker: str = "",
        risk_free_rate: float = RiskConfig.RISK_FREE_RATE,
    ) -> dict:
        """
        샤프 / 소르티노 / 칼마 비율 전체 요약.

        Args:
            returns       : 일간 수익률 시계열
            close         : 종가 시계열 (칼마 비율 계산용, 선택)
            ticker        : 종목코드 (로그용)
            risk_free_rate: 무위험 수익률 (연율)

        Returns:
            dict: {
                "샤프_비율"   : float,
                "소르티노_비율": float,
                "칼마_비율"   : float | None,
                "연간_수익률" : float,
                "무위험_수익률": float,
            }
        """
        self._validate(returns)

        sharpe_val  = self.sharpe(returns, risk_free_rate)
        sortino_val = self.sortino(returns, risk_free_rate)
        annual_ret  = float(returns.mean() * RiskConfig.ANNUALIZE_FACTOR)

        calmar_val = None
        if close is not None:
            try:
                calmar_val = round(self.calmar(returns, close), 4)
            except Exception as e:
                logger.warning("칼마 비율 계산 실패: %s", e)

        result = {
            "샤프_비율"    : round(sharpe_val, 4),
            "소르티노_비율" : round(sortino_val, 4),
            "칼마_비율"    : calmar_val,
            "연간_수익률"  : round(annual_ret, 4),
            "무위험_수익률" : risk_free_rate,
        }

        logger.info("[%s] 수익률 지표 요약: %s", ticker, result)
        return result

    # ─────────────────────────────────────────────
    # 내부 메서드
    # ─────────────────────────────────────────────

    @staticmethod
    def _validate(returns: pd.Series, min_length: int = 2) -> None:
        """수익률 시계열 유효성 검사"""
        if returns is None or len(returns) < min_length:
            raise ValueError(
                f"수익률 데이터가 부족합니다. "
                f"최소 {min_length}개 필요, 현재 {len(returns) if returns is not None else 0}개"
            )


# ─────────────────────────────────────────────
# 싱글턴 인스턴스
# ─────────────────────────────────────────────
sharpe_sortino = SharpeSortino()