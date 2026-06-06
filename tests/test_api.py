"""
tests/test_api.py
API 모듈 단위 테스트 (mock_client 사용)
"""

import pytest
import pandas as pd
from api.mock_client import MockFetcher, MOCK_STOCKS


# ─────────────────────────────────────────────
# MockFetcher 테스트
# ─────────────────────────────────────────────
class TestMockFetcher:

    def setup_method(self):
        self.fetcher = MockFetcher(seed=42)

    def test_get_daily_price_returns_dataframe(self):
        """일봉 데이터가 DataFrame으로 반환되는지"""
        df = self.fetcher.get_daily_price("005930")
        assert isinstance(df, pd.DataFrame)
        assert not df.empty

    def test_get_daily_price_columns(self):
        """필수 컬럼 존재 여부"""
        df = self.fetcher.get_daily_price("005930")
        required = ["open", "high", "low", "close", "volume", "amount"]
        for col in required:
            assert col in df.columns, f"컬럼 '{col}' 없음"

    def test_get_daily_price_index_is_datetime(self):
        """인덱스가 DatetimeIndex인지"""
        df = self.fetcher.get_daily_price("005930")
        assert isinstance(df.index, pd.DatetimeIndex)

    def test_get_daily_price_sorted(self):
        """날짜 오름차순 정렬 여부"""
        df = self.fetcher.get_daily_price("005930")
        assert df.index.is_monotonic_increasing

    def test_get_daily_price_with_date_range(self):
        """날짜 범위 지정 조회"""
        df = self.fetcher.get_daily_price(
            "005930",
            start_date="20240101",
            end_date="20240630",
        )
        assert not df.empty
        assert df.index.min() >= pd.Timestamp("2024-01-01")
        assert df.index.max() <= pd.Timestamp("2024-06-30")

    def test_get_multiple_daily_price(self):
        """복수 종목 조회"""
        tickers = ["005930", "000660"]
        result  = self.fetcher.get_multiple_daily_price(tickers)
        assert isinstance(result, dict)
        assert set(result.keys()) == set(tickers)
        for ticker, df in result.items():
            assert not df.empty, f"{ticker} 데이터 비어있음"

    def test_get_current_price_keys(self):
        """현재가 딕셔너리 필수 키 존재 여부"""
        price = self.fetcher.get_current_price("005930")
        required = ["ticker", "name", "price", "change", "change_rate",
                    "volume", "high", "low", "open"]
        for key in required:
            assert key in price, f"키 '{key}' 없음"

    def test_get_current_price_types(self):
        """현재가 값 타입 검증"""
        price = self.fetcher.get_current_price("005930")
        assert isinstance(price["price"],       int)
        assert isinstance(price["change"],      int)
        assert isinstance(price["change_rate"], float)
        assert isinstance(price["volume"],      int)

    def test_available_tickers(self):
        """더미 종목 목록 반환"""
        tickers = MockFetcher.available_tickers()
        assert isinstance(tickers, dict)
        assert "005930" in tickers
        assert "069500" in tickers

    def test_unknown_ticker_returns_dataframe(self):
        """미등록 종목도 DataFrame 반환"""
        df = self.fetcher.get_daily_price("999999")
        assert isinstance(df, pd.DataFrame)
        assert not df.empty