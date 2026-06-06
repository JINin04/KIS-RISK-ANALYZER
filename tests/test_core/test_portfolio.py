"""
tests/test_core/test_portfolio.py
포트폴리오 위험도 계산 단위 테스트
"""

import pytest
import numpy as np
import pandas as pd
from core.portfolio import Portfolio


@pytest.fixture
def returns_matrix() -> pd.DataFrame:
    """3개 종목 수익률 행렬"""
    np.random.seed(42)
    dates = pd.bdate_range("2024-01-01", periods=252)
    return pd.DataFrame({
        "005930": np.random.normal(0.0005, 0.015, 252),
        "000660": np.random.normal(0.0003, 0.020, 252),
        "035420": np.random.normal(0.0007, 0.018, 252),
    }, index=dates)


@pytest.fixture
def port() -> Portfolio:
    return Portfolio()


class TestPortfolio:

    def test_covariance_matrix_shape(self, port, returns_matrix):
        """공분산 행렬 shape"""
        cov = port.covariance_matrix(returns_matrix)
        assert cov.shape == (3, 3)

    def test_covariance_matrix_symmetric(self, port, returns_matrix):
        """공분산 행렬 대칭"""
        cov = port.covariance_matrix(returns_matrix)
        assert np.allclose(cov.values, cov.values.T)

    def test_correlation_matrix_diagonal_one(self, port, returns_matrix):
        """상관관계 행렬 대각선 = 1"""
        corr = port.correlation_matrix(returns_matrix)
        assert np.allclose(np.diag(corr.values), 1.0)

    def test_correlation_matrix_range(self, port, returns_matrix):
        """상관계수 -1 ~ 1"""
        corr = port.correlation_matrix(returns_matrix)
        assert (corr.values >= -1).all()
        assert (corr.values <= 1).all()

    def test_volatility_positive(self, port, returns_matrix):
        """포트폴리오 변동성 > 0"""
        vol = port.volatility(returns_matrix)
        assert vol > 0

    def test_volatility_equal_weights(self, port, returns_matrix):
        """동일 비중 시 변동성"""
        weights = [1/3, 1/3, 1/3]
        vol     = port.volatility(returns_matrix, weights)
        assert isinstance(vol, float)
        assert vol > 0

    def test_risk_contribution_sum_to_vol(self, port, returns_matrix):
        """위험 기여도 합 ≈ 포트폴리오 변동성"""
        weights = [0.4, 0.3, 0.3]
        rc      = port.risk_contribution(returns_matrix, weights)
        vol     = port.volatility(returns_matrix, weights)
        assert abs(rc.sum() - vol) < 1e-6

    def test_diversification_ratio_gte_one(self, port, returns_matrix):
        """분산 효과 비율 ≥ 1"""
        dr = port.diversification_ratio(returns_matrix)
        assert dr >= 1.0

    def test_min_variance_weights_sum_to_one(self, port, returns_matrix):
        """최소 분산 비중 합 = 1"""
        weights = port.min_variance_weights(returns_matrix)
        assert abs(weights.sum() - 1.0) < 1e-6

    def test_min_variance_weights_nonnegative(self, port, returns_matrix):
        """최소 분산 비중 ≥ 0 (공매도 미허용)"""
        weights = port.min_variance_weights(returns_matrix, allow_short=False)
        assert (weights >= 0).all()

    def test_summary_keys(self, port, returns_matrix):
        """요약 딕셔너리 키 검증"""
        result = port.summary(returns_matrix)
        for key in ["포트폴리오_변동성", "포트폴리오_수익률",
                    "분산_효과_비율", "위험_기여도", "최소분산_비중"]:
            assert key in result

    def test_validate_raises_on_single_ticker(self, port):
        """종목 1개일 때 ValueError"""
        single = pd.DataFrame({"A": [0.01, 0.02, -0.01]})
        with pytest.raises(ValueError):
            port.volatility(single)

    def test_normalize_weights_unequal(self, port, returns_matrix):
        """비정규화 비중 자동 정규화"""
        weights = [60, 30, 10]   # 합계 100이지만 float 아님
        vol = port.volatility(returns_matrix, weights)
        assert vol > 0