"""
core/portfolio.py
포트폴리오 위험도 계산 모듈

지표 설명:
    - 공분산 행렬      : 종목 간 수익률의 공동 변동성
    - 포트폴리오 분산  : 가중치를 반영한 전체 포트폴리오 변동성
    - 개별 기여 위험   : 각 종목이 포트폴리오 위험에 기여하는 비율
    - 분산 효과        : 포트폴리오 구성으로 줄어든 위험의 크기
    - 최소 분산 포트폴리오 : 위험이 가장 낮은 최적 비중
"""

import logging
import numpy as np
import pandas as pd
from config.settings import RiskConfig

logger = logging.getLogger("core")


class Portfolio:
    """
    포트폴리오 위험도 계산 클래스

    사용 예:
        from core.portfolio import portfolio

        # 수익률 행렬 (columns = 종목코드)
        port_vol  = portfolio.volatility(returns_matrix, weights)
        cov_matrix = portfolio.covariance_matrix(returns_matrix)
        summary   = portfolio.summary(returns_matrix, weights)
    """

    # ─────────────────────────────────────────────
    # 공분산 행렬
    # ─────────────────────────────────────────────

    def covariance_matrix(
        self,
        returns_matrix: pd.DataFrame,
        annualize: bool = True,
    ) -> pd.DataFrame:
        """
        수익률 공분산 행렬 계산.

        Args:
            returns_matrix: 수익률 행렬 (columns = 종목코드)
            annualize     : 연율화 여부 (× 252)

        Returns:
            pd.DataFrame: 공분산 행렬
        """
        self._validate_matrix(returns_matrix)

        cov = returns_matrix.cov()
        if annualize:
            cov *= RiskConfig.ANNUALIZE_FACTOR

        logger.debug("공분산 행렬 계산 완료: %s", cov.shape)
        return cov

    def correlation_matrix(
        self,
        returns_matrix: pd.DataFrame,
        method: str = RiskConfig.CORRELATION_METHOD,
    ) -> pd.DataFrame:
        """
        수익률 상관관계 행렬 계산.

        Args:
            returns_matrix: 수익률 행렬
            method        : "pearson" | "spearman" | "kendall"

        Returns:
            pd.DataFrame: 상관관계 행렬 (-1 ~ 1)
        """
        self._validate_matrix(returns_matrix)

        corr = returns_matrix.corr(method=method)
        logger.debug("상관관계 행렬 계산 완료 (method=%s)", method)
        return corr

    # ─────────────────────────────────────────────
    # 포트폴리오 변동성
    # ─────────────────────────────────────────────

    def volatility(
        self,
        returns_matrix: pd.DataFrame,
        weights: list | np.ndarray | None = None,
        annualize: bool = True,
    ) -> float:
        """
        포트폴리오 변동성 계산.

        공식: σ_p = √(w^T × Σ × w)
              w = 비중 벡터, Σ = 공분산 행렬

        Args:
            returns_matrix: 수익률 행렬
            weights       : 종목 비중 (None 이면 동일 비중)
            annualize     : 연율화 여부

        Returns:
            float: 포트폴리오 변동성
        """
        self._validate_matrix(returns_matrix)
        weights = self._normalize_weights(weights, returns_matrix.shape[1])

        cov = self.covariance_matrix(returns_matrix, annualize=annualize)
        port_var = float(weights.T @ cov.values @ weights)
        port_vol = float(np.sqrt(port_var))

        logger.debug("포트폴리오 변동성: %.4f", port_vol)
        return port_vol

    def portfolio_return(
        self,
        returns_matrix: pd.DataFrame,
        weights: list | np.ndarray | None = None,
        annualize: bool = True,
    ) -> float:
        """
        포트폴리오 기대 수익률 계산.

        공식: E(R_p) = w^T × E(R) × 252

        Args:
            returns_matrix: 수익률 행렬
            weights       : 종목 비중
            annualize     : 연율화 여부

        Returns:
            float: 포트폴리오 기대 수익률
        """
        self._validate_matrix(returns_matrix)
        weights = self._normalize_weights(weights, returns_matrix.shape[1])

        mean_returns = returns_matrix.mean().values
        port_ret     = float(weights.T @ mean_returns)

        if annualize:
            port_ret *= RiskConfig.ANNUALIZE_FACTOR

        logger.debug("포트폴리오 기대 수익률: %.4f", port_ret)
        return port_ret

    # ─────────────────────────────────────────────
    # 위험 기여도
    # ─────────────────────────────────────────────

    def risk_contribution(
        self,
        returns_matrix: pd.DataFrame,
        weights: list | np.ndarray | None = None,
    ) -> pd.Series:
        """
        각 종목의 포트폴리오 위험 기여도(%).

        공식: RC_i = w_i × (Σw)_i / σ_p

        Args:
            returns_matrix: 수익률 행렬
            weights       : 종목 비중

        Returns:
            pd.Series: 종목별 위험 기여도 (합계 = 1.0)
        """
        self._validate_matrix(returns_matrix)
        weights = self._normalize_weights(weights, returns_matrix.shape[1])

        cov      = self.covariance_matrix(returns_matrix).values
        port_vol = self.volatility(returns_matrix, weights)

        marginal_contrib = cov @ weights
        contrib          = weights * marginal_contrib / port_vol

        result = pd.Series(
            contrib,
            index=returns_matrix.columns,
            name="위험기여도"
        )

        logger.debug("위험 기여도 계산 완료:\n%s", result)
        return result

    def diversification_ratio(
        self,
        returns_matrix: pd.DataFrame,
        weights: list | np.ndarray | None = None,
    ) -> float:
        """
        분산 효과 비율(Diversification Ratio).
        1에 가까울수록 분산 효과 없음, 클수록 분산 효과 큼.

        공식: DR = (w^T × σ) / σ_p
              σ = 개별 종목 변동성 벡터

        Args:
            returns_matrix: 수익률 행렬
            weights       : 종목 비중

        Returns:
            float: 분산 효과 비율 (≥ 1)
        """
        self._validate_matrix(returns_matrix)
        weights  = self._normalize_weights(weights, returns_matrix.shape[1])

        # 개별 종목 변동성
        individual_vols = (
            returns_matrix.std() * np.sqrt(RiskConfig.ANNUALIZE_FACTOR)
        ).values

        weighted_avg_vol = float(weights.T @ individual_vols)
        port_vol         = self.volatility(returns_matrix, weights)

        if port_vol == 0:
            return float("nan")

        ratio = weighted_avg_vol / port_vol
        logger.debug("분산 효과 비율: %.4f", ratio)
        return ratio

    # ─────────────────────────────────────────────
    # 최소 분산 포트폴리오
    # ─────────────────────────────────────────────

    def min_variance_weights(
        self,
        returns_matrix: pd.DataFrame,
        allow_short: bool = False,
    ) -> pd.Series:
        """
        최소 분산 포트폴리오 비중 계산.
        수치 최적화 없이 해석적 풀이 사용.

        Args:
            returns_matrix: 수익률 행렬
            allow_short   : 공매도 허용 여부

        Returns:
            pd.Series: 종목별 최적 비중
        """
        self._validate_matrix(returns_matrix)

        cov     = self.covariance_matrix(returns_matrix).values
        n       = cov.shape[0]
        ones    = np.ones(n)

        try:
            cov_inv = np.linalg.inv(cov)
            weights = cov_inv @ ones / (ones.T @ cov_inv @ ones)
        except np.linalg.LinAlgError:
            logger.warning("공분산 행렬 역행렬 계산 실패 → 동일 비중 사용")
            weights = ones / n

        if not allow_short:
            weights = np.maximum(weights, 0)
            total   = weights.sum()
            weights = weights / total if total > 0 else ones / n

        result = pd.Series(
            weights,
            index=returns_matrix.columns,
            name="최소분산비중"
        )

        logger.debug("최소 분산 비중:\n%s", result)
        return result

    # ─────────────────────────────────────────────
    # 요약
    # ─────────────────────────────────────────────

    def summary(
        self,
        returns_matrix: pd.DataFrame,
        weights: list | np.ndarray | None = None,
        tickers: list[str] | None = None,
    ) -> dict:
        """
        포트폴리오 위험 지표 전체 요약.

        Returns:
            dict: {
                "포트폴리오_변동성" : float,
                "포트폴리오_수익률" : float,
                "분산_효과_비율"   : float,
                "위험_기여도"      : dict,
                "최소분산_비중"    : dict,
            }
        """
        self._validate_matrix(returns_matrix)
        n       = returns_matrix.shape[1]
        weights = self._normalize_weights(weights, n)

        port_vol    = self.volatility(returns_matrix, weights)
        port_ret    = self.portfolio_return(returns_matrix, weights)
        div_ratio   = self.diversification_ratio(returns_matrix, weights)
        risk_contrib = self.risk_contribution(returns_matrix, weights)
        min_var_w   = self.min_variance_weights(returns_matrix)

        result = {
            "포트폴리오_변동성" : round(port_vol, 4),
            "포트폴리오_수익률" : round(port_ret, 4),
            "분산_효과_비율"   : round(div_ratio, 4),
            "위험_기여도"      : risk_contrib.round(4).to_dict(),
            "최소분산_비중"    : min_var_w.round(4).to_dict(),
        }

        logger.info("포트폴리오 요약: 변동성=%.2f%%, 수익률=%.2f%%",
                    port_vol * 100, port_ret * 100)
        return result

    # ─────────────────────────────────────────────
    # 내부 메서드
    # ─────────────────────────────────────────────

    @staticmethod
    def _normalize_weights(
        weights: list | np.ndarray | None,
        n: int,
    ) -> np.ndarray:
        """비중 벡터 정규화 (합계 = 1)"""
        if weights is None:
            return np.ones(n) / n

        w = np.array(weights, dtype=float)
        if len(w) != n:
            raise ValueError(f"비중 길이({len(w)})와 종목 수({n})가 다릅니다.")

        total = w.sum()
        if total == 0:
            raise ValueError("비중 합계가 0입니다.")

        return w / total

    @staticmethod
    def _validate_matrix(returns_matrix: pd.DataFrame) -> None:
        """수익률 행렬 유효성 검사"""
        if returns_matrix is None or returns_matrix.empty:
            raise ValueError("수익률 행렬이 비어 있습니다.")
        if returns_matrix.shape[1] < 2:
            raise ValueError("포트폴리오는 최소 2개 종목이 필요합니다.")


# ─────────────────────────────────────────────
# 싱글턴 인스턴스
# ─────────────────────────────────────────────
portfolio = Portfolio()