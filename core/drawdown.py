"""
core/drawdown.py
최대 낙폭(Maximum Drawdown) 계산 모듈

지표 설명:
    - 낙폭(Drawdown)     : 특정 시점의 고점 대비 현재 하락률
    - 최대 낙폭(MDD)     : 전체 기간 중 가장 큰 낙폭
                           투자 중 겪을 수 있는 최악의 손실 수준
    - 낙폭 기간          : 고점에서 저점까지 걸린 거래일 수
    - 회복 기간          : 저점에서 이전 고점 회복까지 걸린 거래일 수
    - 수중 곡선          : 각 시점의 낙폭 시계열 (시각화용)
"""

import logging
import numpy as np
import pandas as pd
from config.settings import RiskConfig

logger = logging.getLogger("core")


class Drawdown:
    """
    최대 낙폭 계산 클래스

    사용 예:
        from core.drawdown import drawdown

        mdd        = drawdown.mdd(close_series)
        underwater = drawdown.underwater_series(close_series)
        summary    = drawdown.summary(close_series)
    """

    # ─────────────────────────────────────────────
    # 수중 곡선 (Underwater Curve)
    # ─────────────────────────────────────────────

    def underwater_series(self, close: pd.Series) -> pd.Series:
        """
        수중 곡선(Underwater Curve) 계산.
        각 시점의 직전 고점 대비 낙폭 시계열.

        공식: DD_t = (P_t / max(P_0 ... P_t)) - 1

        Args:
            close: 종가 시계열

        Returns:
            pd.Series: 낙폭 시계열 (0 이하 값, 예: -0.15 = -15%)
        """
        self._validate(close)

        rolling_max = close.cummax()
        underwater  = (close / rolling_max) - 1

        logger.debug("수중 곡선 계산 완료: %d개", len(underwater))
        return underwater

    # ─────────────────────────────────────────────
    # 최대 낙폭 (MDD)
    # ─────────────────────────────────────────────

    def mdd(self, close: pd.Series) -> float:
        """
        최대 낙폭(MDD) 계산.
        전체 기간 중 가장 큰 낙폭값.

        공식: MDD = min(DD_t)

        Args:
            close: 종가 시계열

        Returns:
            float: MDD (예: -0.35 = -35%)
        """
        self._validate(close)

        underwater = self.underwater_series(close)
        mdd_value  = float(underwater.min())

        logger.debug("MDD: %.4f (%.2f%%)", mdd_value, mdd_value * 100)
        return mdd_value

    # ─────────────────────────────────────────────
    # MDD 구간 정보
    # ─────────────────────────────────────────────

    def mdd_period(self, close: pd.Series) -> dict:
        """
        MDD 발생 구간 상세 정보.

        Args:
            close: 종가 시계열

        Returns:
            dict: {
                "peak_date"    : 고점 날짜,
                "trough_date"  : 저점 날짜,
                "peak_price"   : 고점 가격,
                "trough_price" : 저점 가격,
                "mdd"          : 최대 낙폭,
                "drawdown_days": 낙폭 기간 (거래일),
            }
        """
        self._validate(close)

        underwater  = self.underwater_series(close)
        trough_date = underwater.idxmin()           # 저점 날짜
        trough_price = float(close[trough_date])

        # 고점: 저점 이전 구간에서의 최고가 날짜
        peak_date  = close[:trough_date].idxmax()
        peak_price = float(close[peak_date])

        mdd_value      = (trough_price / peak_price) - 1
        drawdown_days  = len(close[peak_date:trough_date])

        result = {
            "peak_date"    : peak_date.strftime("%Y-%m-%d") if hasattr(peak_date, "strftime") else str(peak_date),
            "trough_date"  : trough_date.strftime("%Y-%m-%d") if hasattr(trough_date, "strftime") else str(trough_date),
            "peak_price"   : peak_price,
            "trough_price" : trough_price,
            "mdd"          : round(mdd_value, 4),
            "drawdown_days": drawdown_days,
        }

        logger.debug("MDD 구간: %s ~ %s (%d일)", result["peak_date"], result["trough_date"], drawdown_days)
        return result

    # ─────────────────────────────────────────────
    # 회복 기간
    # ─────────────────────────────────────────────

    def recovery_days(self, close: pd.Series) -> int | None:
        """
        MDD 저점 이후 이전 고점 회복까지 걸린 거래일 수.

        Args:
            close: 종가 시계열

        Returns:
            int  : 회복 거래일 수
            None : 아직 미회복
        """
        self._validate(close)

        period     = self.mdd_period(close)
        trough_idx = close.index.get_loc(
            pd.Timestamp(period["trough_date"])
        )
        peak_price = period["peak_price"]

        # 저점 이후 구간
        after_trough = close.iloc[trough_idx:]

        # 고점 회복 시점 탐색
        recovered = after_trough[after_trough >= peak_price]

        if recovered.empty:
            logger.debug("아직 고점 미회복 상태")
            return None

        recovery_date = recovered.index[0]
        days          = len(close[pd.Timestamp(period["trough_date"]):recovery_date])

        logger.debug("고점 회복 기간: %d 거래일", days)
        return days

    # ─────────────────────────────────────────────
    # 롤링 MDD
    # ─────────────────────────────────────────────

    def rolling_mdd(
        self,
        close: pd.Series,
        window: int = RiskConfig.MDD_WINDOW,
    ) -> pd.Series:
        """
        롤링 MDD 시계열 계산.
        각 시점에서 과거 window 기간의 MDD.

        Args:
            close  : 종가 시계열
            window : 롤링 윈도우 (기본: 252 거래일 = 1년)

        Returns:
            pd.Series: 롤링 MDD 시계열
        """
        self._validate(close)

        rolling_max = close.rolling(window=window, min_periods=1).max()
        rolling_dd  = (close / rolling_max) - 1
        rolling_mdd = rolling_dd.rolling(window=window, min_periods=1).min()

        logger.debug("롤링 MDD 계산 완료 (window=%d): %d개", window, len(rolling_mdd))
        return rolling_mdd

    # ─────────────────────────────────────────────
    # 요약
    # ─────────────────────────────────────────────

    def summary(
        self,
        close: pd.Series,
        ticker: str = "",
    ) -> dict:
        """
        MDD 지표 전체 요약.

        Args:
            close : 종가 시계열
            ticker: 종목코드 (로그용)

        Returns:
            dict: {
                "mdd"           : float,  최대 낙폭
                "peak_date"     : str,    고점 날짜
                "trough_date"   : str,    저점 날짜
                "peak_price"    : float,  고점 가격
                "trough_price"  : float,  저점 가격
                "drawdown_days" : int,    낙폭 기간
                "recovery_days" : int | None, 회복 기간
                "is_recovered"  : bool,   회복 여부
            }
        """
        period = self.mdd_period(close)

        try:
            rec_days = self.recovery_days(close)
        except Exception:
            rec_days = None

        result = {
            **period,
            "recovery_days" : rec_days,
            "is_recovered"  : rec_days is not None,
        }

        logger.info("[%s] MDD 요약: %.2f%% (%s ~ %s), 회복: %s",
                    ticker,
                    result["mdd"] * 100,
                    result["peak_date"],
                    result["trough_date"],
                    f"{rec_days}일" if rec_days else "미회복")
        return result

    # ─────────────────────────────────────────────
    # 내부 메서드
    # ─────────────────────────────────────────────

    @staticmethod
    def _validate(close: pd.Series, min_length: int = 2) -> None:
        """종가 시계열 유효성 검사"""
        if close is None or len(close) < min_length:
            raise ValueError(
                f"종가 데이터가 부족합니다. "
                f"최소 {min_length}개 필요, 현재 {len(close) if close is not None else 0}개"
            )


# ─────────────────────────────────────────────
# 싱글턴 인스턴스
# ─────────────────────────────────────────────
drawdown = Drawdown()