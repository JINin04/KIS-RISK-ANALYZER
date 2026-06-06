"""
core/var_cvar.py
VaR(Value at Risk) / CVaR(Conditional Value at Risk) 계산 모듈

지표 설명:
    - VaR   : 주어진 신뢰 수준에서 특정 기간 동안 발생할 수 있는 최대 손실
              예) 95% VaR = -3% → 95% 확률로 하루 손실이 3% 이내
    - CVaR  : VaR를 초과하는 손실의 평균값 (꼬리 위험)
              예) 95% CVaR = -5% → VaR 초과 손실의 평균이 5%
    - 방법론:
        historical  : 과거 수익률 분포 직접 사용 (비모수적)
        parametric  : 정규분포 가정 (모수적)
        monte_carlo : 몬테카를로 시뮬레이션
"""

import logging
import numpy as np
import pandas as pd
from scipy import stats
from config.settings import RiskConfig

logger = logging.getLogger("core")


class VaRCVaR:
    """
    VaR / CVaR 계산 클래스

    사용 예:
        from core.var_cvar import var_cvar

        var  = var_cvar.historical_var(returns, confidence=0.95)
        cvar = var_cvar.historical_cvar(returns, confidence=0.95)
        summary = var_cvar.summary(returns)
    """

    # ─────────────────────────────────────────────
    # 역사적 시뮬레이션 (Historical)
    # ─────────────────────────────────────────────

    def historical_var(
        self,
        returns: pd.Series,
        confidence: float = 0.95,
    ) -> float:
        """
        역사적 VaR 계산.
        과거 수익률 분포의 하위 (1-confidence) 분위수.

        Args:
            returns   : 일간 수익률 시계열
            confidence: 신뢰 수준 (기본: 0.95)

        Returns:
            float: VaR (음수, 예: -0.03 = -3%)
        """
        self._validate(returns)

        var = float(np.percentile(returns, (1 - confidence) * 100))
        logger.debug("역사적 VaR (%.0f%%): %.4f", confidence * 100, var)
        return var

    def historical_cvar(
        self,
        returns: pd.Series,
        confidence: float = 0.95,
    ) -> float:
        """
        역사적 CVaR(ES) 계산.
        VaR를 초과하는 손실들의 평균값.

        Args:
            returns   : 일간 수익률 시계열
            confidence: 신뢰 수준 (기본: 0.95)

        Returns:
            float: CVaR (음수, 예: -0.05 = -5%)
        """
        self._validate(returns)

        var          = self.historical_var(returns, confidence)
        tail_losses  = returns[returns <= var]

        if tail_losses.empty:
            logger.warning("꼬리 손실 데이터가 없습니다.")
            return var

        cvar = float(tail_losses.mean())
        logger.debug("역사적 CVaR (%.0f%%): %.4f", confidence * 100, cvar)
        return cvar

    # ─────────────────────────────────────────────
    # 모수적 방법 (Parametric)
    # ─────────────────────────────────────────────

    def parametric_var(
        self,
        returns: pd.Series,
        confidence: float = 0.95,
    ) -> float:
        """
        모수적 VaR 계산 (정규분포 가정).

        공식: VaR = μ - z × σ
              z = 신뢰 수준에 해당하는 정규분포 분위수

        Args:
            returns   : 일간 수익률 시계열
            confidence: 신뢰 수준

        Returns:
            float: VaR
        """
        self._validate(returns)

        mu    = float(returns.mean())
        sigma = float(returns.std())
        z     = stats.norm.ppf(1 - confidence)
        var   = mu + z * sigma

        logger.debug("모수적 VaR (%.0f%%): %.4f", confidence * 100, var)
        return float(var)

    def parametric_cvar(
        self,
        returns: pd.Series,
        confidence: float = 0.95,
    ) -> float:
        """
        모수적 CVaR 계산 (정규분포 가정).

        공식: CVaR = μ - σ × φ(z) / (1 - confidence)
              φ = 정규분포 PDF

        Args:
            returns   : 일간 수익률 시계열
            confidence: 신뢰 수준

        Returns:
            float: CVaR
        """
        self._validate(returns)

        mu    = float(returns.mean())
        sigma = float(returns.std())
        z     = stats.norm.ppf(1 - confidence)
        cvar  = mu - sigma * stats.norm.pdf(z) / (1 - confidence)

        logger.debug("모수적 CVaR (%.0f%%): %.4f", confidence * 100, cvar)
        return float(cvar)

    # ─────────────────────────────────────────────
    # 몬테카를로 시뮬레이션
    # ─────────────────────────────────────────────

    def monte_carlo_var(
        self,
        returns: pd.Series,
        confidence: float = 0.95,
        n_simulations: int = RiskConfig.MONTE_CARLO_SIMULATIONS,
        seed: int = 42,
    ) -> float:
        """
        몬테카를로 VaR 계산.
        과거 수익률의 평균·분산을 이용해 수익률을 시뮬레이션.

        Args:
            returns      : 일간 수익률 시계열
            confidence   : 신뢰 수준
            n_simulations: 시뮬레이션 횟수
            seed         : 랜덤 시드

        Returns:
            float: VaR
        """
        self._validate(returns)

        np.random.seed(seed)
        mu      = float(returns.mean())
        sigma   = float(returns.std())

        simulated = np.random.normal(mu, sigma, n_simulations)
        var       = float(np.percentile(simulated, (1 - confidence) * 100))

        logger.debug("몬테카를로 VaR (%.0f%%, n=%d): %.4f",
                     confidence * 100, n_simulations, var)
        return var

    def monte_carlo_cvar(
        self,
        returns: pd.Series,
        confidence: float = 0.95,
        n_simulations: int = RiskConfig.MONTE_CARLO_SIMULATIONS,
        seed: int = 42,
    ) -> float:
        """
        몬테카를로 CVaR 계산.

        Args:
            returns      : 일간 수익률 시계열
            confidence   : 신뢰 수준
            n_simulations: 시뮬레이션 횟수
            seed         : 랜덤 시드

        Returns:
            float: CVaR
        """
        self._validate(returns)

        np.random.seed(seed)
        mu      = float(returns.mean())
        sigma   = float(returns.std())

        simulated   = np.random.normal(mu, sigma, n_simulations)
        var         = float(np.percentile(simulated, (1 - confidence) * 100))
        tail_losses = simulated[simulated <= var]
        cvar        = float(tail_losses.mean()) if len(tail_losses) > 0 else var

        logger.debug("몬테카를로 CVaR (%.0f%%, n=%d): %.4f",
                     confidence * 100, n_simulations, cvar)
        return cvar

    # ─────────────────────────────────────────────
    # 요약
    # ─────────────────────────────────────────────

    def summary(
        self,
        returns: pd.Series,
        ticker: str = "",
        method: str = RiskConfig.VAR_METHOD,
    ) -> dict:
        """
        VaR / CVaR 전체 요약.
        신뢰 수준 95%, 99% 모두 계산.

        Args:
            returns: 일간 수익률 시계열
            ticker : 종목코드 (로그용)
            method : "historical" | "parametric" | "monte_carlo"

        Returns:
            dict: {
                "VaR_95"  : float,
                "VaR_99"  : float,
                "CVaR_95" : float,
                "CVaR_99" : float,
                "방법론"  : str,
            }
        """
        self._validate(returns)

        var_fn  = self._get_var_fn(method)
        cvar_fn = self._get_cvar_fn(method)

        result = {
            "VaR_95"  : round(var_fn(returns, 0.95), 4),
            "VaR_99"  : round(var_fn(returns, 0.99), 4),
            "CVaR_95" : round(cvar_fn(returns, 0.95), 4),
            "CVaR_99" : round(cvar_fn(returns, 0.99), 4),
            "방법론"  : method,
        }

        logger.info("[%s] VaR/CVaR 요약 (%s): %s", ticker, method, result)
        return result

    # ─────────────────────────────────────────────
    # 내부 메서드
    # ─────────────────────────────────────────────

    def _get_var_fn(self, method: str):
        return {
            "historical"  : self.historical_var,
            "parametric"  : self.parametric_var,
            "monte_carlo" : self.monte_carlo_var,
        }.get(method, self.historical_var)

    def _get_cvar_fn(self, method: str):
        return {
            "historical"  : self.historical_cvar,
            "parametric"  : self.parametric_cvar,
            "monte_carlo" : self.monte_carlo_cvar,
        }.get(method, self.historical_cvar)

    @staticmethod
    def _validate(returns: pd.Series, min_length: int = 30) -> None:
        """수익률 시계열 유효성 검사"""
        if returns is None or len(returns) < min_length:
            raise ValueError(
                f"VaR 계산을 위한 데이터가 부족합니다. "
                f"최소 {min_length}개 필요, 현재 {len(returns) if returns is not None else 0}개"
            )


# ─────────────────────────────────────────────
# 싱글턴 인스턴스
# ─────────────────────────────────────────────
var_cvar = VaRCVaR()