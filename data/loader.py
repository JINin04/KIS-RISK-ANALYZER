"""
data/loader.py
API에서 수신한 데이터를 DataFrame으로 변환하는 로더
실제 API(fetcher) 또는 모의 데이터(mock_fetcher)를 선택적으로 사용합니다.
"""

import logging
import pandas as pd
from config.settings import DataConfig, DEBUG

# DEBUG 모드면 mock_fetcher, 아니면 실제 fetcher 사용
if DEBUG:
    from api.mock_client import mock_fetcher as _fetcher
    _mode = "MOCK"
else:
    from api.fetcher import fetcher as _fetcher
    _mode = "REAL"

logger = logging.getLogger("data")


class DataLoader:
    """
    KIS API 데이터 로더

    사용 예:
        loader = DataLoader()

        # 단일 종목
        df = loader.load_daily_price("005930")

        # 복수 종목
        dfs = loader.load_multiple("005930", "000660", "035420")

        # 종가만 추출
        close_df = loader.load_close_prices("005930", "000660")
    """

    def __init__(self):
        self._fetcher = _fetcher
        logger.info("DataLoader 초기화 완료 (모드: %s)", _mode)

    # ─────────────────────────────────────────────
    # 단일 종목
    # ─────────────────────────────────────────────

    def load_daily_price(
        self,
        ticker: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """
        단일 종목 일봉 OHLCV 데이터 로드.

        Args:
            ticker     : 종목코드 (예: "005930")
            start_date : 조회 시작일 (YYYYMMDD), None 이면 1년 전
            end_date   : 조회 종료일 (YYYYMMDD), None 이면 오늘

        Returns:
            pd.DataFrame: columns = [open, high, low, close, volume, amount]
                          index = DatetimeIndex
        """
        logger.info("[%s] 일봉 데이터 로드 시작", ticker)

        df = self._fetcher.get_daily_price(ticker, start_date, end_date)

        if df.empty:
            logger.warning("[%s] 수신된 데이터가 없습니다.", ticker)
            return df

        # 최대 조회 기간 제한
        if len(df) > DataConfig.MAX_PERIOD_DAYS:
            df = df.iloc[-DataConfig.MAX_PERIOD_DAYS:]
            logger.debug("[%s] 최대 기간 초과 → 최근 %d일로 자름",
                         ticker, DataConfig.MAX_PERIOD_DAYS)

        logger.info("[%s] 로드 완료: %d행 (%s ~ %s)",
                    ticker, len(df),
                    df.index.min().strftime("%Y-%m-%d"),
                    df.index.max().strftime("%Y-%m-%d"))

        return df

    # ─────────────────────────────────────────────
    # 복수 종목
    # ─────────────────────────────────────────────

    def load_multiple(
        self,
        *tickers: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, pd.DataFrame]:
        """
        복수 종목 일봉 데이터 로드.

        Args:
            *tickers   : 종목코드 (가변 인자)
            start_date : 조회 시작일
            end_date   : 조회 종료일

        Returns:
            dict[ticker, DataFrame]

        사용 예:
            dfs = loader.load_multiple("005930", "000660", "035420")
            samsung_df = dfs["005930"]
        """
        logger.info("복수 종목 로드 시작: %s", list(tickers))

        result: dict[str, pd.DataFrame] = {}
        for ticker in tickers:
            result[ticker] = self.load_daily_price(ticker, start_date, end_date)

        success = sum(1 for df in result.values() if not df.empty)
        logger.info("복수 종목 로드 완료: %d/%d 성공", success, len(tickers))

        return result

    def load_close_prices(
        self,
        *tickers: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """
        복수 종목의 종가만 추출하여 하나의 DataFrame으로 반환.

        Returns:
            pd.DataFrame: columns = 종목코드, index = DatetimeIndex

        사용 예:
            close_df = loader.load_close_prices("005930", "000660")
            # → DataFrame with columns: ["005930", "000660"]
        """
        dfs = self.load_multiple(*tickers, start_date=start_date, end_date=end_date)

        close_dict = {
            ticker: df["close"]
            for ticker, df in dfs.items()
            if not df.empty and "close" in df.columns
        }

        if not close_dict:
            logger.warning("종가 데이터를 가져오지 못했습니다.")
            return pd.DataFrame()

        close_df = pd.DataFrame(close_dict)

        # 날짜 기준 정렬 및 결측치 처리 (앞 데이터로 채우기)
        close_df = close_df.sort_index().ffill()

        logger.info("종가 DataFrame 생성 완료: %s, %d행",
                    list(close_df.columns), len(close_df))

        return close_df

    # ─────────────────────────────────────────────
    # 현재가
    # ─────────────────────────────────────────────

    def load_current_price(self, ticker: str) -> dict:
        """
        단일 종목 현재가 조회.

        Returns:
            dict: {ticker, name, price, change, change_rate, volume, high, low, open}
        """
        logger.info("[%s] 현재가 조회", ticker)
        return self._fetcher.get_current_price(ticker)

    def load_current_prices(self, *tickers: str) -> list[dict]:
        """
        복수 종목 현재가 조회.

        Returns:
            list[dict]
        """
        result = []
        for ticker in tickers:
            try:
                result.append(self.load_current_price(ticker))
            except Exception as e:
                logger.error("[%s] 현재가 조회 실패: %s", ticker, e)
        return result


# ─────────────────────────────────────────────
# 싱글턴 인스턴스
# ─────────────────────────────────────────────
loader = DataLoader()