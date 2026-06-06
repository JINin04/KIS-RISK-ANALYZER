"""
tests/test_core/test_volatility.py
변동성 계산 단위 테스트
"""

import pytest
import numpy as np
import pandas as pd
from core.volatility import Volatility


@pytest.fixture
def returns() -> pd.Series:
    np.random.seed(42)
    dates = pd.bdate_range("2024-01-01", periods=252)
    return pd.Series(np.random.normal(0.0005, 0.015, 252), index=dates)


@pytest.fixture
def vol() -> Volatility:
    return Volatility()


class TestVolatility:

    def test_historical_returns_float(self, vol, returns):
        result = vol.historical(returns)
        assert isinstance(result, float)
        assert result > 0

    def test_historical_annualized(self, vol, returns):
        """연율화 변동성 > 일간 변동성"""
        daily    = vol.historical(returns, annualize=False)
        annual   = vol.historical(returns, annualize=True)
        assert annual > daily

    def test_historical_approx(self, vol, returns):
        """변동성 ≈ std × √252"""
        expected = float(returns.std() * np.sqrt(252))
        result   = vol.historical(returns)
        assert abs(result - expected) < 1e-10

    def test_ewma_returns_float(self, vol, returns):
        result = vol.ewma(returns)
        assert isinstance(result, float)
        assert result > 0

    def test_rolling_returns_series(self, vol, returns):
        result = vol.rolling(returns, window=20)
        assert isinstance(result, pd.Series)
        assert len(result) == 252 - 19

    def test_rolling_all_positive(self, vol, returns):
        result = vol.rolling(returns)
        assert (result > 0).all()

    def test_ewma_series_length(self, vol, returns):
        result = vol.ewma_series(returns)
        assert len(result) == len(returns)

    def test_ratio_positive(self, vol, returns):
        result = vol.ratio(returns, short_window=20, long_window=60)
        assert isinstance(result, float)
        assert not np.isnan(result)

    def test_summary_keys(self, vol, returns):
        result = vol.summary(returns, "005930")
        for key in ["역사적_변동성", "EWMA_변동성", "변동성_등급"]:
            assert key in result

    def test_summary_grade_valid(self, vol, returns):
        result = vol.summary(returns)
        assert result["변동성_등급"] in ["낮음", "보통", "높음", "매우높음"]

    def test_validate_raises_on_empty(self, vol):
        with pytest.raises(ValueError):
            vol.historical(pd.Series([], dtype=float))