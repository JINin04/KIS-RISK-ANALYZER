"""
tests/test_data.py
data 모듈 단위 테스트
"""

import pytest
import numpy as np
import pandas as pd
from data.preprocessor import Preprocessor
from data.cache import Cache


# ─────────────────────────────────────────────
# 공통 픽스처
# ─────────────────────────────────────────────
@pytest.fixture
def sample_df() -> pd.DataFrame:
    """테스트용 OHLCV DataFrame"""
    dates = pd.bdate_range("2024-01-01", periods=100)
    np.random.seed(42)
    close = 70000 + np.cumsum(np.random.randn(100) * 500)
    return pd.DataFrame({
        "open"  : close * 0.99,
        "high"  : close * 1.01,
        "low"   : close * 0.98,
        "close" : close,
        "volume": np.random.randint(1_000_000, 10_000_000, 100),
        "amount": close * np.random.randint(1_000_000, 10_000_000, 100),
    }, index=dates)


@pytest.fixture
def preprocessor_instance() -> Preprocessor:
    return Preprocessor()


# ─────────────────────────────────────────────
# Preprocessor 테스트
# ─────────────────────────────────────────────
class TestPreprocessor:

    def test_clean_removes_duplicates(self, preprocessor_instance, sample_df):
        """중복 날짜 제거"""
        df_dup = pd.concat([sample_df, sample_df.iloc[:5]])
        cleaned = preprocessor_instance.clean(df_dup)
        assert cleaned.index.is_unique

    def test_clean_sorts_index(self, preprocessor_instance, sample_df):
        """날짜 오름차순 정렬"""
        df_shuffled = sample_df.sample(frac=1, random_state=42)
        cleaned     = preprocessor_instance.clean(df_shuffled)
        assert cleaned.index.is_monotonic_increasing

    def test_clean_removes_nan(self, preprocessor_instance, sample_df):
        """결측치 제거"""
        sample_df.iloc[5, 3] = np.nan
        cleaned = preprocessor_instance.clean(sample_df)
        assert not cleaned.isnull().any().any()

    def test_calc_returns_length(self, preprocessor_instance, sample_df):
        """수익률 길이 = 원본 - 1"""
        returns = preprocessor_instance.calc_returns(sample_df)
        assert len(returns) == len(sample_df) - 1

    def test_calc_returns_no_nan(self, preprocessor_instance, sample_df):
        """수익률에 NaN 없음"""
        returns = preprocessor_instance.calc_returns(sample_df)
        assert not returns.isnull().any()

    def test_calc_log_returns(self, preprocessor_instance, sample_df):
        """로그 수익률 계산"""
        log_ret = preprocessor_instance.calc_log_returns(sample_df)
        assert len(log_ret) == len(sample_df) - 1
        assert not log_ret.isnull().any()

    def test_calc_cumulative_returns(self, preprocessor_instance, sample_df):
        """누적 수익률 첫 값 = 단순 수익률 첫 값"""
        returns = preprocessor_instance.calc_returns(sample_df)
        cum_ret = preprocessor_instance.calc_cumulative_returns(returns)
        assert len(cum_ret) == len(returns)
        assert abs(cum_ret.iloc[0] - returns.iloc[0]) < 1e-10

    def test_calc_returns_matrix(self, preprocessor_instance, sample_df):
        """수익률 행렬 shape"""
        close_df = pd.DataFrame({
            "A": sample_df["close"],
            "B": sample_df["close"] * 1.1,
        })
        matrix = preprocessor_instance.calc_returns_matrix(close_df)
        assert matrix.shape == (len(close_df) - 1, 2)

    def test_add_technical_columns(self, preprocessor_instance, sample_df):
        """기술적 지표 컬럼 추가"""
        df_tech = preprocessor_instance.add_technical_columns(sample_df)
        for col in ["return_1d", "log_return", "ma_5", "ma_20", "ma_60"]:
            assert col in df_tech.columns, f"'{col}' 컬럼 없음"

    def test_validate_col_raises(self, preprocessor_instance, sample_df):
        """존재하지 않는 컬럼 접근 시 ValueError"""
        with pytest.raises(ValueError):
            preprocessor_instance.calc_returns(sample_df, col="invalid_col")


# ─────────────────────────────────────────────
# Cache 테스트
# ─────────────────────────────────────────────
class TestCache:

    def setup_method(self):
        self.cache = Cache(expire_seconds=60, use_file_cache=False)

    def test_set_and_get(self):
        """저장 후 조회"""
        self.cache.set("test_key", "test_value")
        result = self.cache.get("test_key")
        assert result == "test_value"

    def test_get_nonexistent(self):
        """없는 키 조회 시 None"""
        result = self.cache.get("nonexistent_key")
        assert result is None

    def test_delete(self):
        """삭제 후 None 반환"""
        self.cache.set("delete_key", "value")
        self.cache.delete("delete_key")
        assert self.cache.get("delete_key") is None

    def test_clear(self):
        """전체 초기화"""
        self.cache.set("key1", "val1")
        self.cache.set("key2", "val2")
        self.cache.clear()
        assert self.cache.get("key1") is None
        assert self.cache.get("key2") is None

    def test_exists(self):
        """키 존재 여부"""
        self.cache.set("exist_key", 123)
        assert self.cache.exists("exist_key")
        assert not self.cache.exists("no_key")

    def test_cache_dataframe(self, ):
        """DataFrame 캐싱"""
        df = pd.DataFrame({"a": [1, 2, 3]})
        self.cache.set("df_key", df)
        result = self.cache.get("df_key")
        assert isinstance(result, pd.DataFrame)
        assert result.equals(df)

    def test_price_key(self):
        """종목 가격 캐시 키"""
        df = pd.DataFrame({"close": [70000, 71000]})
        self.cache.set_price("005930", df, "20240101", "20241231")
        result = self.cache.get_price("005930", "20240101", "20241231")
        assert result is not None