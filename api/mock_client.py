"""
api/mock_client.py
개발 및 테스트용 모의 데이터 클라이언트
실제 KIS API 호출 없이 더미 데이터를 반환합니다.
"""

import logging
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

logger = logging.getLogger("api")

# 더미 종목 정보
MOCK_STOCKS = {
    "005930": {"name": "삼성전자",  "base_price": 75000, "volatility": 0.015},
    "000660": {"name": "SK하이닉스", "base_price": 180000, "volatility": 0.020},
    "035420": {"name": "NAVER",    "base_price": 210000, "volatility": 0.018},
    "051910": {"name": "LG화학",   "base_price": 350000, "volatility": 0.016},
    "006400": {"name": "삼성SDI",  "base_price": 400000, "volatility": 0.019},
    "069500": {"name": "KODEX 200", "base_price": 38000,  "volatility": 0.010},
}


class MockFetcher:
    """
    KISFetcher와 동일한 인터페이스를 가진 더미 데이터 클라이언트.

    사용 예:
        from api.mock_client import mock_fetcher as fetcher

        df = fetcher.get_daily_price("005930")
        price = fetcher.get_current_price("005930")
    """

    def __init__(self, seed: int = 42):
        self._seed = seed

    # ─────────────────────────────────────────────
    # 일봉 데이터
    # ─────────────────────────────────────────────

    def get_daily_price(
        self,
        ticker: str,
        start_date: str | None = None,
        end_date: str | None = None,
        adj_price: bool = True,
    ) -> pd.DataFrame:
        """
        더미 일봉 OHLCV 데이터 반환.

        Args:
            ticker     : 종목코드
            start_date : 조회 시작일 (YYYYMMDD)
            end_date   : 조회 종료일 (YYYYMMDD)
            adj_price  : 수정주가 여부 (더미에서는 무시)

        Returns:
            pd.DataFrame: columns = [open, high, low, close, volume, amount]
        """
        end_dt   = datetime.strptime(end_date,   "%Y%m%d") if end_date   else datetime.today()
        start_dt = datetime.strptime(start_date, "%Y%m%d") if start_date else end_dt - timedelta(days=365)

        stock_info = MOCK_STOCKS.get(ticker, {
            "name": ticker, "base_price": 50000, "volatility": 0.015
        })

        logger.info("[MOCK] [%s] %s 더미 데이터 생성: %s ~ %s",
                    ticker,
                    stock_info["name"],
                    start_dt.strftime("%Y-%m-%d"),
                    end_dt.strftime("%Y-%m-%d"))

        # 영업일만 생성
        dates = pd.bdate_range(start=start_dt, end=end_dt)

        np.random.seed(self._seed + sum(ord(c) for c in ticker))

        # GBM(기하브라운운동)으로 주가 시뮬레이션
        n        = len(dates)
        vol      = stock_info["volatility"]
        mu       = 0.0003   # 일간 기대 수익률
        base     = stock_info["base_price"]

        returns  = np.random.normal(mu, vol, n)
        close    = base * np.exp(np.cumsum(returns))
        close    = np.round(close / 100) * 100   # 100원 단위 반올림

        # OHLC 생성
        daily_range = np.abs(np.random.normal(0, vol * 0.5, n))
        high   = np.round(close * (1 + daily_range) / 100) * 100
        low    = np.round(close * (1 - daily_range) / 100) * 100
        open_  = np.round(
            (close + np.random.normal(0, vol * 0.3, n) * close) / 100
        ) * 100

        # 거래량 생성
        avg_volume = int(base * 0.1)
        volume = np.random.lognormal(
            mean=np.log(avg_volume),
            sigma=0.5,
            size=n
        ).astype(int)
        amount = close * volume

        df = pd.DataFrame({
            "open"  : open_.astype(int),
            "high"  : high.astype(int),
            "low"   : low.astype(int),
            "close" : close.astype(int),
            "volume": volume,
            "amount": amount.astype(int),
        }, index=dates)

        df.index.name = "date"
        return df

    def get_multiple_daily_price(
        self,
        tickers: list[str],
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, pd.DataFrame]:
        """복수 종목 더미 일봉 데이터 반환"""
        result = {}
        for ticker in tickers:
            result[ticker] = self.get_daily_price(ticker, start_date, end_date)
            logger.info("[MOCK] [%s] 수집 완료: %d행", ticker, len(result[ticker]))
        return result

    # ─────────────────────────────────────────────
    # 현재가
    # ─────────────────────────────────────────────

    def get_current_price(self, ticker: str) -> dict:
        """더미 현재가 데이터 반환"""
        stock_info = MOCK_STOCKS.get(ticker, {
            "name": ticker, "base_price": 50000, "volatility": 0.015
        })

        np.random.seed(int(datetime.today().strftime("%H%M")))

        base        = stock_info["base_price"]
        change_rate = round(np.random.normal(0, 1.5), 2)
        price       = int(base * (1 + change_rate / 100) / 100) * 100
        change      = price - base

        logger.info("[MOCK] [%s] 현재가 조회: %d원 (%+.2f%%)",
                    ticker, price, change_rate)

        return {
            "ticker"      : ticker,
            "name"        : stock_info["name"],
            "price"       : price,
            "change"      : change,
            "change_rate" : change_rate,
            "volume"      : int(np.random.lognormal(15, 0.5)),
            "high"        : int(price * 1.02 / 100) * 100,
            "low"         : int(price * 0.98 / 100) * 100,
            "open"        : int(base * (1 + np.random.normal(0, 0.005)) / 100) * 100,
        }

    # ─────────────────────────────────────────────
    # 유틸
    # ─────────────────────────────────────────────

    @staticmethod
    def available_tickers() -> dict:
        """사용 가능한 더미 종목 목록 반환"""
        return {k: v["name"] for k, v in MOCK_STOCKS.items()}


# ─────────────────────────────────────────────
# 싱글턴 인스턴스
# ─────────────────────────────────────────────
mock_fetcher = MockFetcher()