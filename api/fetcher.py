"""
api/fetcher.py
한국투자증권 Open API - 주가 및 거래량 데이터 수집
"""

import logging
import pandas as pd
from datetime import datetime, timedelta
from config.settings import KISConfig, DataConfig
from api.kis_client import client

logger = logging.getLogger("api")


class KISFetcher:
    """
    KIS Open API 데이터 수집 클래스

    사용 예:
        fetcher = KISFetcher()

        # 일봉 데이터
        df = fetcher.get_daily_price("005930")

        # 현재가
        price = fetcher.get_current_price("005930")

        # 복수 종목
        df_multi = fetcher.get_multiple_daily_price(["005930", "000660"])
    """

    # ─────────────────────────────────────────────
    # TR ID (모의/실전 공통)
    # ─────────────────────────────────────────────
    TR_DAILY_PRICE   = "FHKST03010100"   # 국내 주식 기간별 시세
    TR_CURRENT_PRICE = "FHKST01010100"   # 국내 주식 현재가 시세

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
        일봉 OHLCV 데이터 조회.

        Args:
            ticker     : 종목코드 (예: "005930" → 삼성전자)
            start_date : 조회 시작일 (YYYYMMDD), None 이면 1년 전
            end_date   : 조회 종료일 (YYYYMMDD), None 이면 오늘
            adj_price  : 수정주가 여부 (기본 True)

        Returns:
            pd.DataFrame: columns = [open, high, low, close, volume, amount]
                          index = DatetimeIndex (날짜)
        """
        end_date   = end_date   or datetime.today().strftime("%Y%m%d")
        start_date = start_date or (
            datetime.today() - timedelta(days=DataConfig.DEFAULT_PERIOD_DAYS * 1.5)
        ).strftime("%Y%m%d")

        logger.info("[%s] 일봉 조회: %s ~ %s", ticker, start_date, end_date)

        params = {
            "FID_COND_MRKT_DIV_CODE" : DataConfig.MARKET_CODE.get("KOSPI", "J"),
            "FID_INPUT_ISCD"         : ticker,
            "FID_INPUT_DATE_1"       : start_date,
            "FID_INPUT_DATE_2"       : end_date,
            "FID_PERIOD_DIV_CODE"    : "D",          # D: 일, W: 주, M: 월
            "FID_ORG_ADJ_PRC"        : "0" if adj_price else "1",
        }

        data = client.get(
            "/uapi/domestic-stock/v1/quotations/inquire-daily-itemchartprice",
            tr_id=self.TR_DAILY_PRICE,
            params=params,
        )

        return self._parse_daily_price(data, ticker)

    def get_multiple_daily_price(
        self,
        tickers: list[str],
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, pd.DataFrame]:
        """
        복수 종목 일봉 데이터 조회.

        Args:
            tickers    : 종목코드 리스트
            start_date : 조회 시작일 (YYYYMMDD)
            end_date   : 조회 종료일 (YYYYMMDD)

        Returns:
            dict[ticker, DataFrame]
        """
        result: dict[str, pd.DataFrame] = {}

        for ticker in tickers:
            try:
                df = self.get_daily_price(ticker, start_date, end_date)
                result[ticker] = df
                logger.info("[%s] 수집 완료: %d행", ticker, len(df))
            except Exception as e:
                logger.error("[%s] 수집 실패: %s", ticker, e)
                result[ticker] = pd.DataFrame()

        return result

    # ─────────────────────────────────────────────
    # 현재가
    # ─────────────────────────────────────────────

    def get_current_price(self, ticker: str) -> dict:
        """
        현재가 및 기본 시세 정보 조회.

        Args:
            ticker: 종목코드

        Returns:
            dict: {
                "ticker"      : str,
                "name"        : str,   종목명
                "price"       : int,   현재가
                "change"      : int,   전일 대비
                "change_rate" : float, 등락률 (%)
                "volume"      : int,   거래량
                "high"        : int,   당일 고가
                "low"         : int,   당일 저가
                "open"        : int,   당일 시가
            }
        """
        logger.info("[%s] 현재가 조회", ticker)

        params = {
            "FID_COND_MRKT_DIV_CODE" : "J",
            "FID_INPUT_ISCD"         : ticker,
        }

        data = client.get(
            "/uapi/domestic-stock/v1/quotations/inquire-price",
            tr_id=self.TR_CURRENT_PRICE,
            params=params,
        )

        return self._parse_current_price(data, ticker)

    # ─────────────────────────────────────────────
    # 파싱 메서드
    # ─────────────────────────────────────────────

    def _parse_daily_price(self, data: dict, ticker: str) -> pd.DataFrame:
        """
        일봉 API 응답 → DataFrame 변환.

        KIS API output2 필드:
            stck_bsop_date : 영업일자
            stck_oprc      : 시가
            stck_hgpr      : 고가
            stck_lwpr      : 저가
            stck_clpr      : 종가
            acml_vol       : 누적 거래량
            acml_tr_pbmn   : 누적 거래대금
        """
        rows = data.get("output2", [])

        if not rows:
            logger.warning("[%s] 수신된 데이터가 없습니다.", ticker)
            return pd.DataFrame(
                columns=["open", "high", "low", "close", "volume", "amount"]
            )

        df = pd.DataFrame(rows)

        # 컬럼 이름 정리
        rename_map = {
            "stck_bsop_date" : "date",
            "stck_oprc"      : "open",
            "stck_hgpr"      : "high",
            "stck_lwpr"      : "low",
            "stck_clpr"      : "close",
            "acml_vol"       : "volume",
            "acml_tr_pbmn"   : "amount",
        }
        df = df.rename(columns=rename_map)

        # 필요한 컬럼만 선택
        cols = ["date", "open", "high", "low", "close", "volume", "amount"]
        df = df[[c for c in cols if c in df.columns]]

        # 타입 변환
        df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
        for col in ["open", "high", "low", "close", "volume", "amount"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # 날짜 인덱스 설정 및 오름차순 정렬
        df = df.set_index("date").sort_index()

        logger.debug("[%s] 파싱 완료: %d행 (%s ~ %s)",
                     ticker, len(df),
                     df.index.min().strftime("%Y-%m-%d"),
                     df.index.max().strftime("%Y-%m-%d"))
        return df

    def _parse_current_price(self, data: dict, ticker: str) -> dict:
        """현재가 API 응답 → dict 변환"""
        output = data.get("output", {})

        return {
            "ticker"      : ticker,
            "name"        : output.get("hts_kor_isnm", ""),
            "price"       : int(output.get("stck_prpr", 0)),
            "change"      : int(output.get("prdy_vrss", 0)),
            "change_rate" : float(output.get("prdy_ctrt", 0.0)),
            "volume"      : int(output.get("acml_vol", 0)),
            "high"        : int(output.get("stck_hgpr", 0)),
            "low"         : int(output.get("stck_lwpr", 0)),
            "open"        : int(output.get("stck_oprc", 0)),
        }


# ─────────────────────────────────────────────
# 싱글턴 인스턴스
# ─────────────────────────────────────────────
fetcher = KISFetcher()