"""
core/beta_correlation.py
베타 계수 / 상관관계 계산 모듈

지표 설명:
    - 베타(Beta)     : 시장(벤치마크) 대비 종목의 민감도
                       β > 1 : 시장보다 더 크게 움직임 (공격적)
                       β = 1 : 시장과 동일하게 움직임
                       β < 1 : 시장보다 덜 움직임 (방어적)
                       β < 0 : 시장과 반대로 움직임

    - 상관계수       : 두 자산 수익률의 선형 관계 (-1 ~ 1)
                       1  = 완전 양의 상관 (함께 상승/하락)
                       0  = 무상관
                      -1  = 완전 음의 상관 (반대로 움직임)

    - 알파(Alpha)    : 시장 수익률로 설명되지 않는 초과 수익률
                       Jensen's Alpha = R - [Rf + β(Rm - Rf)]
"""

import logging
import numpy as np
import pandas as pd
from scipy import stats
from config.settings import RiskConfig

logger = logging.getLogger("core")


class BetaCorrelation:
    """
    베타 계수 / 상관관계 계산 클래스

    사용 예:
        from core.beta_correlation import beta_correlation

        beta  = beta_correlation.beta(stock_returns, market_returns)
        corr  = beta_correlation.correlation(returns_a, returns_b)
        alpha = beta_correlation.alpha(stock_returns, market_returns)
        summary = beta_correlation.summary(stock_returns, market_returns)
    """

    # ─────────────────────────────────────────────
    # 베타 계수
    # ─────────────────────────────────────────────

    def beta(
        self,
        stock_returns: pd.Series,
        market_returns: pd.Series,
    ) -> float:
        """
        베타 계수 계산.

        공식: β = Cov(R_s, R_m) / Var(R_m)

        Args:
            stock_returns : 종목 수익률 시계열
            market_returns: 시장(벤치마크) 수익률 시계열

        Returns:
            float: 베타 계수
        """
        s, m = self._align(stock_returns, market_returns)
        self._validate(s)

        cov    = float(np.cov(s, m)[0][1])
        var_m  = float(np.var(m, ddof=1))

        if var_m == 0:
            logger.warning("시장 분산이 0입니다. 베타 계산 불가.")
            return float("nan")

        beta_val = cov / var_m
        logger.debug("베타: %.4f", beta_val)
        return beta_val

    def rolling_beta(
        self,
        stock_returns: pd.Series,
        market_returns: pd.Series,
        window: int = RiskConfig.ROLLING_WINDOW,
    ) -> pd.Series:
        """
        롤링 베타 시계열 계산 (시각화용).

        Args:
            stock_returns : 종목 수익률
            market_returns: 시장 수익률
            window        : 롤링 윈도우 (기본: 20 거래일)

        Returns:
            pd.Series: 롤링 베타 시계열
        """
        s, m = self._align(stock_returns, market_returns)
        self._validate(s)

        def _beta_window(idx):
            s_w = s.iloc[idx - window:idx]
            m_w = m.iloc[idx - window:idx]
            var_m = float(np.var(m_w, ddof=1))
            if var_m == 0:
                return float("nan")
            return float(np.cov(s_w, m_w)[0][1] / var_m)

        roll_beta = pd.Series(
            [_beta_window(i) for i in range(window, len(s) + 1)],
            index=s.index[window - 1:],
            name="rolling_beta"
        )

        logger.debug("롤링 베타 계산 완료 (window=%d): %d개", window, len(roll_beta))
        return roll_beta.dropna()

    # ─────────────────────────────────────────────
    # 알파
    # ─────────────────────────────────────────────

    def alpha(
        self,
        stock_returns: pd.Series,
        market_returns: pd.Series,
        risk_free_rate: float = RiskConfig.RISK_FREE_RATE,
        annualize: bool = True,
    ) -> float:
        """
        Jensen's Alpha 계산.
        시장 수익률 대비 초과 수익률.

        공식: α = E(R_s) - [Rf + β × (E(R_m) - Rf)]

        Args:
            stock_returns : 종목 수익률
            market_returns: 시장 수익률
            risk_free_rate: 무위험 수익률 (연율)
            annualize     : 연율화 여부

        Returns:
            float: 알파 (연율화)
        """
        s, m = self._align(stock_returns, market_returns)
        self._validate(s)

        rf_daily  = risk_free_rate / RiskConfig.ANNUALIZE_FACTOR
        beta_val  = self.beta(s, m)

        avg_stock  = float(s.mean())
        avg_market = float(m.mean())

        alpha_val = avg_stock - (rf_daily + beta_val * (avg_market - rf_daily))

        if annualize:
            alpha_val *= RiskConfig.ANNUALIZE_FACTOR

        logger.debug("알파 (연율화=%s): %.4f", annualize, alpha_val)
        return float(alpha_val)

    def beta_alpha_regression(
        self,
        stock_returns: pd.Series,
        market_returns: pd.Series,
    ) -> dict:
        """
        선형 회귀로 베타·알파·R² 동시 계산.

        공식: R_s = α + β × R_m + ε

        Returns:
            dict: {
                "alpha" : float,  회귀 절편
                "beta"  : float,  회귀 기울기
                "r2"    : float,  결정계수 (0~1, 클수록 시장 설명력 높음)
                "p_value": float, 유의확률
            }
        """
        s, m = self._align(stock_returns, market_returns)
        self._validate(s)

        slope, intercept, r_value, p_value, std_err = stats.linregress(m, s)

        result = {
            "alpha"  : round(float(intercept), 6),
            "beta"   : round(float(slope), 4),
            "r2"     : round(float(r_value ** 2), 4),
            "p_value": round(float(p_value), 4),
        }

        logger.debug("회귀 결과: %s", result)
        return result

    # ─────────────────────────────────────────────
    # 상관관계
    # ─────────────────────────────────────────────

    def correlation(
        self,
        returns_a: pd.Series,
        returns_b: pd.Series,
        method: str = RiskConfig.CORRELATION_METHOD,
    ) -> float:
        """
        두 종목 수익률의 상관계수 계산.

        Args:
            returns_a: 종목 A 수익률
            returns_b: 종목 B 수익률
            method   : "pearson" | "spearman" | "kendall"

        Returns:
            float: 상관계수 (-1 ~ 1)
        """
        a, b = self._align(returns_a, returns_b)
        self._validate(a)

        corr = float(a.corr(b, method=method))
        logger.debug("상관계수 (%s): %.4f", method, corr)
        return corr

    def correlation_matrix(
        self,
        returns_matrix: pd.DataFrame,
        method: str = RiskConfig.CORRELATION_METHOD,
    ) -> pd.DataFrame:
        """
        복수 종목 상관관계 행렬 계산.

        Args:
            returns_matrix: 수익률 행렬 (columns = 종목코드)
            method        : 상관관계 방법

        Returns:
            pd.DataFrame: 상관관계 행렬
        """
        if returns_matrix.empty:
            raise ValueError("수익률 행렬이 비어 있습니다.")

        corr_matrix = returns_matrix.corr(method=method)
        logger.debug("상관관계 행렬 계산 완료: %s", corr_matrix.shape)
        return corr_matrix

    def rolling_correlation(
        self,
        returns_a: pd.Series,
        returns_b: pd.Series,
        window: int = RiskConfig.ROLLING_WINDOW,
    ) -> pd.Series:
        """
        롤링 상관계수 시계열 (시각화용).

        Args:
            returns_a: 종목 A 수익률
            returns_b: 종목 B 수익률
            window   : 롤링 윈도우

        Returns:
            pd.Series: 롤링 상관계수 시계열
        """
        a, b = self._align(returns_a, returns_b)
        self._validate(a)

        roll_corr = a.rolling(window).corr(b)
        logger.debug("롤링 상관계수 계산 완료 (window=%d)", window)
        return roll_corr.dropna()

    # ─────────────────────────────────────────────
    # 요약
    # ─────────────────────────────────────────────

    def summary(
        self,
        stock_returns: pd.Series,
        market_returns: pd.Series,
        ticker: str = "",
        risk_free_rate: float = RiskConfig.RISK_FREE_RATE,
    ) -> dict:
        """
        베타 / 알파 / 상관관계 전체 요약.

        Returns:
            dict: {
                "베타"        : float,
                "알파"        : float,
                "상관계수"    : float,
                "R²"         : float,
                "베타_해석"   : str,
            }
        """
        s, m = self._align(stock_returns, market_returns)
        self._validate(s)

        regression = self.beta_alpha_regression(s, m)
        corr       = self.correlation(s, m)
        alpha_val  = self.alpha(s, m, risk_free_rate)

        result = {
            "베타"      : regression["beta"],
            "알파"      : round(alpha_val, 4),
            "상관계수"  : round(corr, 4),
            "R²"       : regression["r2"],
            "베타_해석" : self._interpret_beta(regression["beta"]),
        }

        logger.info("[%s] 베타/상관관계 요약: %s", ticker, result)
        return result

    # ─────────────────────────────────────────────
    # 내부 메서드
    # ─────────────────────────────────────────────

    @staticmethod
    def _align(
        a: pd.Series,
        b: pd.Series,
    ) -> tuple[pd.Series, pd.Series]:
        """두 시계열 날짜 기준 정렬 (교집합)"""
        aligned = pd.concat([a, b], axis=1).dropna()
        return aligned.iloc[:, 0], aligned.iloc[:, 1]

    @staticmethod
    def _interpret_beta(beta: float) -> str:
        """베타 값 해석"""
        if beta > 1.5:
            return "매우 공격적 (시장 대비 고위험)"
        elif beta > 1.0:
            return "공격적 (시장보다 변동성 큼)"
        elif beta > 0.5:
            return "중립적 (시장과 유사)"
        elif beta > 0.0:
            return "방어적 (시장보다 변동성 작음)"
        else:
            return "역방향 (시장과 반대로 움직임)"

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
beta_correlation = BetaCorrelation()