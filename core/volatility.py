"""
core/volatility.py
변동성(Volatility) 계산 모듈

지표 설명:
    - 역사적 변동성 : 과거 수익률의 표준편차 (연율화)
    - EWMA 변동성   : 최근 데이터에 더 높은 가중치 부여 (지수가중이동평균)
    - 롤링 변동성   : 특정 윈도우 기간의 변동성 시계열
    - 변동성 비율   : 단기/장기 변동성 비율 (변동성 추세 파악)
"""

import logging
import numpy as np
import pandas as pd
from config.settings import RiskConfig

logger = logging.getLogger("core")


class Volatility:
    """
    변동성 계산 클래스

    사용 예:
        from core.volatility import volatility

        hist_vol = volatility.historical(returns)
        ewma_vol = volatility.ewma(returns)
        roll_vol = volatility.rolling(returns)
    """

    # ─────────────────────────────────────────────
    # 역사적 변동성
    # ─────────────────────────────────────────────

    def historical(
        self,
        returns: pd.Series,
        annualize: bool = True,
    ) -> float:
        """
        역사적 변동성 계산.
        수익률의 표준편차를 연율화한 값.

        공식: σ = std(returns) × √252

        Args:
            returns  : 일간 수익률 시계열
            annualize: 연율화 여부 (기본 True)

        Returns:
            float: 변동성 (예: 0.20 = 20%)
        """
        self._validate(returns)

        vol = returns.std()
        if annualize:
            vol *= np.sqrt(RiskConfig.ANNUALIZE_FACTOR)

        logger.debug("역사적 변동성: %.4f (연율화: %s)", vol, annualize)
        return float(vol)

    # ─────────────────────────────────────────────
    # EWMA 변동성
    # ─────────────────────────────────────────────

    def ewma(
        self,
        returns: pd.Series,
        lam: float = RiskConfig.EWMA_LAMBDA,
        annualize: bool = True,
    ) -> float:
        """
        EWMA(지수가중이동평균) 변동성 계산.
        최근 수익률에 더 높은 가중치 부여 → 시장 변화에 민감.

        공식: σ²_t = λ × σ²_{t-1} + (1-λ) × r²_{t-1}
        RiskMetrics 표준: λ = 0.94

        Args:
            returns  : 일간 수익률 시계열
            lam      : 감쇠 계수 (0 < λ < 1, 클수록 과거 데이터 중시)
            annualize: 연율화 여부

        Returns:
            float: EWMA 변동성 (가장 최근 값)
        """
        self._validate(returns)

        squared_returns = returns ** 2
        ewma_variance   = squared_returns.ewm(alpha=1 - lam, adjust=False).mean()
        vol             = float(np.sqrt(ewma_variance.iloc[-1]))

        if annualize:
            vol *= np.sqrt(RiskConfig.ANNUALIZE_FACTOR)

        logger.debug("EWMA 변동성 (λ=%.2f): %.4f", lam, vol)
        return vol

    # ─────────────────────────────────────────────
    # 롤링 변동성
    # ─────────────────────────────────────────────

    def rolling(
        self,
        returns: pd.Series,
        window: int = RiskConfig.ROLLING_WINDOW,
        annualize: bool = True,
    ) -> pd.Series:
        """
        롤링 변동성 시계열 계산.
        각 시점에서 과거 window 기간의 변동성을 계산.

        Args:
            returns  : 일간 수익률 시계열
            window   : 롤링 윈도우 (기본: 20 거래일)
            annualize: 연율화 여부

        Returns:
            pd.Series: 변동성 시계열
        """
        self._validate(returns)

        roll_vol = returns.rolling(window=window).std()
        if annualize:
            roll_vol *= np.sqrt(RiskConfig.ANNUALIZE_FACTOR)

        roll_vol = roll_vol.dropna()
        logger.debug("롤링 변동성 계산 완료 (window=%d): %d개", window, len(roll_vol))
        return roll_vol

    # ─────────────────────────────────────────────
    # EWMA 롤링 시계열
    # ─────────────────────────────────────────────

    def ewma_series(
        self,
        returns: pd.Series,
        lam: float = RiskConfig.EWMA_LAMBDA,
        annualize: bool = True,
    ) -> pd.Series:
        """
        EWMA 변동성 전체 시계열 반환 (시각화용).

        Args:
            returns  : 일간 수익률 시계열
            lam      : 감쇠 계수
            annualize: 연율화 여부

        Returns:
            pd.Series: EWMA 변동성 시계열
        """
        self._validate(returns)

        squared_returns = returns ** 2
        ewma_variance   = squared_returns.ewm(alpha=1 - lam, adjust=False).mean()
        ewma_vol        = np.sqrt(ewma_variance)

        if annualize:
            ewma_vol *= np.sqrt(RiskConfig.ANNUALIZE_FACTOR)

        logger.debug("EWMA 변동성 시계열 계산 완료: %d개", len(ewma_vol))
        return ewma_vol

    # ─────────────────────────────────────────────
    # 변동성 비율
    # ─────────────────────────────────────────────

    def ratio(
        self,
        returns: pd.Series,
        short_window: int = 20,
        long_window: int = 60,
    ) -> float:
        """
        단기/장기 변동성 비율.
        1보다 크면 최근 변동성이 확대 중 → 위험 신호.
        1보다 작으면 최근 변동성이 축소 중 → 안정 신호.

        Args:
            returns      : 일간 수익률 시계열
            short_window : 단기 윈도우 (기본: 20 거래일)
            long_window  : 장기 윈도우 (기본: 60 거래일)

        Returns:
            float: 단기변동성 / 장기변동성
        """
        self._validate(returns, min_length=long_window)

        short_vol = float(returns.iloc[-short_window:].std())
        long_vol  = float(returns.iloc[-long_window:].std())

        if long_vol == 0:
            logger.warning("장기 변동성이 0입니다. 비율 계산 불가.")
            return float("nan")

        ratio = short_vol / long_vol
        logger.debug("변동성 비율 (단기%d/장기%d): %.4f", short_window, long_window, ratio)
        return ratio

    # ─────────────────────────────────────────────
    # 요약
    # ─────────────────────────────────────────────

    def summary(
        self,
        returns: pd.Series,
        ticker: str = "",
    ) -> dict:
        """
        변동성 지표 전체 요약.

        Args:
            returns: 일간 수익률 시계열
            ticker : 종목코드 (로그용)

        Returns:
            dict: {
                "역사적_변동성" : float,
                "EWMA_변동성"  : float,
                "변동성_비율"  : float,
                "변동성_등급"  : str,
            }
        """
        hist = self.historical(returns)
        ewa  = self.ewma(returns)

        try:
            vol_ratio = self.ratio(returns)
        except Exception:
            vol_ratio = float("nan")

        grade = self._grade(hist)

        result = {
            "역사적_변동성" : round(hist, 4),
            "EWMA_변동성"  : round(ewa, 4),
            "변동성_비율"  : round(vol_ratio, 4) if not np.isnan(vol_ratio) else None,
            "변동성_등급"  : grade,
        }

        logger.info("[%s] 변동성 요약: %s", ticker, result)
        return result

    # ─────────────────────────────────────────────
    # 내부 메서드
    # ─────────────────────────────────────────────

    @staticmethod
    def _grade(vol: float) -> str:
        """변동성 기준 위험 등급 분류"""
        from config.settings import UIConfig
        thresholds = UIConfig.RISK_THRESHOLDS
        for grade, threshold in thresholds.items():
            if vol < threshold:
                return grade
        return "매우높음"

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
volatility = Volatility()