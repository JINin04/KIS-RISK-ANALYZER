"""
data/preprocessor.py
OHLCV 데이터 전처리 및 수익률 계산
"""

import logging
import numpy as np
import pandas as pd

logger = logging.getLogger("data")


class Preprocessor:
    """
    OHLCV DataFrame 전처리 클래스

    사용 예:
        from data.preprocessor import preprocessor

        df      = preprocessor.clean(df)
        returns = preprocessor.calc_returns(df)
        log_ret = preprocessor.calc_log_returns(df)
    """

    # ─────────────────────────────────────────────
    # 정제
    # ─────────────────────────────────────────────

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        OHLCV 데이터 정제.
          - 중복 날짜 제거
          - 결측치 처리 (앞 값으로 채우기 → 남은 결측치 제거)
          - 0 이하 가격 제거
          - 날짜 오름차순 정렬

        Args:
            df: OHLCV DataFrame (index = DatetimeIndex)

        Returns:
            pd.DataFrame: 정제된 DataFrame
        """
        if df.empty:
            logger.warning("빈 DataFrame이 입력됐습니다.")
            return df

        original_len = len(df)

        # 중복 날짜 제거
        df = df[~df.index.duplicated(keep="last")]

        # 날짜 오름차순 정렬
        df = df.sort_index()

        # 결측치 처리
        df = df.ffill().dropna()

        # 0 이하 종가 제거
        if "close" in df.columns:
            df = df[df["close"] > 0]

        logger.debug("정제 완료: %d행 → %d행 (제거: %d행)",
                     original_len, len(df), original_len - len(df))

        return df

    # ─────────────────────────────────────────────
    # 수익률 계산
    # ─────────────────────────────────────────────

    def calc_returns(
        self,
        df: pd.DataFrame,
        col: str = "close",
        periods: int = 1,
    ) -> pd.Series:
        """
        단순 수익률 계산. r_t = (P_t - P_{t-1}) / P_{t-1}

        Args:
            df      : OHLCV DataFrame
            col     : 기준 컬럼 (기본: "close")
            periods : 기간 (기본: 1 → 일간 수익률)

        Returns:
            pd.Series: 수익률 시계열 (첫 행 NaN 제거)
        """
        self._validate_col(df, col)
        returns = df[col].pct_change(periods=periods).dropna()
        logger.debug("단순 수익률 계산 완료: %d개", len(returns))
        return returns

    def calc_log_returns(
        self,
        df: pd.DataFrame,
        col: str = "close",
        periods: int = 1,
    ) -> pd.Series:
        """
        로그 수익률 계산. r_t = ln(P_t / P_{t-1})
        위험 지표 계산에 더 적합 (정규분포 가정)

        Args:
            df      : OHLCV DataFrame
            col     : 기준 컬럼 (기본: "close")
            periods : 기간 (기본: 1 → 일간)

        Returns:
            pd.Series: 로그 수익률 시계열
        """
        self._validate_col(df, col)
        log_returns = np.log(df[col] / df[col].shift(periods)).dropna()
        logger.debug("로그 수익률 계산 완료: %d개", len(log_returns))
        return log_returns

    def calc_cumulative_returns(
        self,
        returns: pd.Series,
    ) -> pd.Series:
        """
        누적 수익률 계산. CR_t = (1 + r_1)(1 + r_2)...(1 + r_t) - 1

        Args:
            returns: 단순 수익률 시계열

        Returns:
            pd.Series: 누적 수익률 시계열
        """
        cum_returns = (1 + returns).cumprod() - 1
        logger.debug("누적 수익률 계산 완료: 최종 %.2f%%", cum_returns.iloc[-1] * 100)
        return cum_returns

    def calc_rolling_returns(
        self,
        df: pd.DataFrame,
        window: int = 20,
        col: str = "close",
    ) -> pd.Series:
        """
        롤링 수익률 계산 (window 기간 기준).

        Args:
            df     : OHLCV DataFrame
            window : 롤링 윈도우 크기 (기본: 20 거래일)
            col    : 기준 컬럼

        Returns:
            pd.Series: 롤링 수익률
        """
        self._validate_col(df, col)
        rolling_returns = df[col].pct_change(periods=window).dropna()
        logger.debug("롤링 수익률 계산 완료 (window=%d): %d개", window, len(rolling_returns))
        return rolling_returns

    # ─────────────────────────────────────────────
    # 복수 종목 수익률
    # ─────────────────────────────────────────────

    def calc_returns_matrix(
        self,
        close_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        복수 종목 종가 DataFrame → 수익률 행렬 변환.
        포트폴리오 위험 계산에 사용.

        Args:
            close_df: 종가 DataFrame (columns = 종목코드)

        Returns:
            pd.DataFrame: 수익률 행렬
        """
        if close_df.empty:
            logger.warning("빈 DataFrame이 입력됐습니다.")
            return close_df

        returns_matrix = close_df.pct_change().dropna()
        logger.debug("수익률 행렬 생성 완료: %s", returns_matrix.shape)
        return returns_matrix

    def calc_log_returns_matrix(
        self,
        close_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        복수 종목 종가 DataFrame → 로그 수익률 행렬 변환.

        Args:
            close_df: 종가 DataFrame (columns = 종목코드)

        Returns:
            pd.DataFrame: 로그 수익률 행렬
        """
        if close_df.empty:
            logger.warning("빈 DataFrame이 입력됐습니다.")
            return close_df

        log_returns_matrix = np.log(close_df / close_df.shift(1)).dropna()
        logger.debug("로그 수익률 행렬 생성 완료: %s", log_returns_matrix.shape)
        return log_returns_matrix

    # ─────────────────────────────────────────────
    # 유틸
    # ─────────────────────────────────────────────

    def add_technical_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        기술적 지표 컬럼 추가.
          - return_1d  : 일간 수익률
          - log_return : 로그 수익률
          - ma_5       : 5일 이동평균
          - ma_20      : 20일 이동평균
          - ma_60      : 60일 이동평균

        Args:
            df: OHLCV DataFrame

        Returns:
            pd.DataFrame: 기술적 지표 컬럼이 추가된 DataFrame
        """
        df = df.copy()

        if "close" in df.columns:
            df["return_1d"]  = df["close"].pct_change()
            df["log_return"] = np.log(df["close"] / df["close"].shift(1))
            df["ma_5"]       = df["close"].rolling(5).mean()
            df["ma_20"]      = df["close"].rolling(20).mean()
            df["ma_60"]      = df["close"].rolling(60).mean()

        logger.debug("기술적 지표 컬럼 추가 완료")
        return df

    @staticmethod
    def _validate_col(df: pd.DataFrame, col: str) -> None:
        """컬럼 존재 여부 검증"""
        if col not in df.columns:
            raise ValueError(f"컬럼 '{col}'이 DataFrame에 없습니다. "
                             f"사용 가능한 컬럼: {list(df.columns)}")


# ─────────────────────────────────────────────
# 싱글턴 인스턴스
# ─────────────────────────────────────────────
preprocessor = Preprocessor()