"""
tests/test_core/test_drawdown.py
최대 낙폭 계산 단위 테스트
"""

import pytest
import numpy as np
import pandas as pd
from core.drawdown import Drawdown


@pytest.fixture
def close() -> pd.Series:
    """상승 후 하락하는 종가 시계열"""
    np.random.seed(42)
    dates  = pd.bdate_range("2024-01-01", periods=252)
    prices = 70000 + np.cumsum(np.random.randn(252) * 500)
    return pd.Series(prices, index=dates)


@pytest.fixture
def dd() -> Drawdown:
    return Drawdown()


class TestDrawdown:

    def test_mdd_negative(self, dd, close):
        """MDD는 항상 0 이하"""
        result = dd.mdd(close)
        assert result <= 0

    def test_mdd_range(self, dd, close):
        """MDD는 -1 ~ 0 범위"""
        result = dd.mdd(close)
        assert -1 <= result <= 0

    def test_underwater_series_length(self, dd, close):
        """수중 곡선 길이 = 종가 길이"""
        result = dd.underwater_series(close)
        assert len(result) == len(close)

    def test_underwater_series_nonpositive(self, dd, close):
        """수중 곡선 모든 값 ≤ 0"""
        result = dd.underwater_series(close)
        assert (result <= 1e-10).all()

    def test_mdd_period_keys(self, dd, close):
        """MDD 구간 딕셔너리 키 검증"""
        result = dd.mdd_period(close)
        for key in ["peak_date", "trough_date", "peak_price",
                    "trough_price", "mdd", "drawdown_days"]:
            assert key in result

    def test_mdd_period_peak_before_trough(self, dd, close):
        """고점 날짜 < 저점 날짜"""
        result = dd.mdd_period(close)
        assert result["peak_date"] <= result["trough_date"]

    def test_mdd_period_peak_price_higher(self, dd, close):
        """고점 가격 > 저점 가격"""
        result = dd.mdd_period(close)
        assert result["peak_price"] > result["trough_price"]

    def test_rolling_mdd_length(self, dd, close):
        """롤링 MDD 길이"""
        result = dd.rolling_mdd(close, window=60)
        assert len(result) == len(close)

    def test_rolling_mdd_nonpositive(self, dd, close):
        """롤링 MDD ≤ 0"""
        result = dd.rolling_mdd(close, window=60)
        assert (result <= 1e-10).all()

    def test_summary_keys(self, dd, close):
        """요약 딕셔너리 키 검증"""
        result = dd.summary(close, "005930")
        for key in ["mdd", "peak_date", "trough_date",
                    "drawdown_days", "is_recovered"]:
            assert key in result

    def test_validate_raises_on_empty(self, dd):
        with pytest.raises(ValueError):
            dd.mdd(pd.Series([], dtype=float))