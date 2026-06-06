"""
predict/feature_engineer.py
과거 가격/거래량 데이터 기반 피처 엔지니어링
"""

import logging
import numpy as np
import pandas as pd
from config.settings import PredictConfig

logger = logging.getLogger("predict")


class FeatureEngineer:
    """OHLCV → 머신러닝 피처 행렬 변환"""

    def __init__(self):
        self.feature_cols: list[str] = []

    def build(
        self,
        df     : pd.DataFrame,
        horizon: int = PredictConfig.FORECAST_HORIZON,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """학습용 피처 + 타겟 생성"""
        df = df.copy()
        df = self._add_all_features(df)
        df["target"] = df["close"].pct_change(horizon).shift(-horizon)
        df = df.dropna()

        exclude = ["open", "high", "low", "close", "volume", "amount", "target"]
        feature_cols = [c for c in df.columns if c not in exclude]
        self.feature_cols = feature_cols

        logger.info("피처 생성 완료: %d개 피처, %d개 샘플",
                    len(feature_cols), len(df))
        return df[feature_cols], df["target"]

    def build_inference(self, df: pd.DataFrame) -> pd.DataFrame:
        """예측용 피처 생성 (타겟 없음)"""
        df = df.copy()
        df = self._add_all_features(df)
        df = df.dropna()

        if self.feature_cols:
            available = [c for c in self.feature_cols if c in df.columns]
            return df[available]

        exclude = ["open", "high", "low", "close", "volume", "amount", "target"]
        cols = [c for c in df.columns if c not in exclude]
        return df[cols]

    # ─────────────────────────────────────────────
    # 피처 추가
    # ─────────────────────────────────────────────

    def _add_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self._add_return_features(df)
        df = self._add_moving_averages(df)
        df = self._add_bollinger_bands(df)
        df = self._add_rsi(df)
        df = self._add_macd(df)
        df = self._add_volume_features(df)
        df = self._add_volatility_features(df)
        df = self._add_price_position(df)
        return df

    def _add_return_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df["return_1d"]    = df["close"].pct_change(1)
        df["return_5d"]    = df["close"].pct_change(5)
        df["return_20d"]   = df["close"].pct_change(20)
        df["log_return_1d"]= np.log(df["close"] / df["close"].shift(1))
        df["hl_ratio"]     = (df["close"] - df["low"]) / \
                             (df["high"] - df["low"] + 1e-9)
        return df

    def _add_moving_averages(self, df: pd.DataFrame) -> pd.DataFrame:
        for w in [5, 10, 20, 60]:
            df[f"ma_{w}"]       = df["close"].rolling(w, min_periods=w//2).mean()
            df[f"ma_{w}_ratio"] = df["close"] / (df[f"ma_{w}"] + 1e-9) - 1
        return df

    def _add_bollinger_bands(self, df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
        ma  = df["close"].rolling(window, min_periods=10).mean()
        std = df["close"].rolling(window, min_periods=10).std()
        df["bb_upper"] = ma + 2 * std
        df["bb_lower"] = ma - 2 * std
        df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / (ma + 1e-9)
        df["bb_pct_b"] = (df["close"] - df["bb_lower"]) / \
                         (df["bb_upper"] - df["bb_lower"] + 1e-9)
        return df

    def _add_rsi(self, df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
        delta = df["close"].diff()
        gain  = delta.clip(lower=0).rolling(window, min_periods=7).mean()
        loss  = (-delta.clip(upper=0)).rolling(window, min_periods=7).mean()
        rs    = gain / (loss + 1e-9)
        df["rsi"]          = 100 - (100 / (1 + rs))
        df["rsi_overbought"]= (df["rsi"] > 70).astype(int)
        df["rsi_oversold"]  = (df["rsi"] < 30).astype(int)
        return df

    def _add_macd(
        self, df: pd.DataFrame,
        fast: int = 12, slow: int = 26, signal: int = 9,
    ) -> pd.DataFrame:
        ema_fast    = df["close"].ewm(span=fast,   adjust=False).mean()
        ema_slow    = df["close"].ewm(span=slow,   adjust=False).mean()
        macd_line   = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal,   adjust=False).mean()
        df["macd"]        = macd_line
        df["macd_signal"] = signal_line
        df["macd_hist"]   = macd_line - signal_line
        df["macd_ratio"]  = df["macd"] / (df["close"] + 1e-9)
        return df

    def _add_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df["volume_ma5"]     = df["volume"].rolling(5,  min_periods=3).mean()
        df["volume_ma20"]    = df["volume"].rolling(20, min_periods=10).mean()
        df["volume_ratio5"]  = df["volume"] / (df["volume_ma5"]  + 1e-9)
        df["volume_ratio20"] = df["volume"] / (df["volume_ma20"] + 1e-9)
        df["volume_change"]  = df["volume"].pct_change()
        obv = (np.sign(df["close"].diff()) * df["volume"]).fillna(0).cumsum()
        df["obv_ratio"] = obv / (obv.abs().rolling(20, min_periods=5).mean() + 1e-9)
        return df

    def _add_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        log_ret = np.log(df["close"] / df["close"].shift(1))
        df["vol_5d"]  = log_ret.rolling(5,  min_periods=3).std()  * np.sqrt(252)
        df["vol_20d"] = log_ret.rolling(20, min_periods=10).std() * np.sqrt(252)
        df["vol_ratio"] = df["vol_5d"] / (df["vol_20d"] + 1e-9)

        high_low  = df["high"] - df["low"]
        high_prev = (df["high"] - df["close"].shift()).abs()
        low_prev  = (df["low"]  - df["close"].shift()).abs()
        tr = pd.concat([high_low, high_prev, low_prev], axis=1).max(axis=1)
        df["atr_ratio"] = tr.rolling(14, min_periods=7).mean() / (df["close"] + 1e-9)
        return df

    def _add_price_position(self, df: pd.DataFrame) -> pd.DataFrame:
        # min_periods를 낮춰서 데이터 부족 문제 완화
        df["high_52w"] = df["high"].rolling(252, min_periods=20).max()
        df["low_52w"]  = df["low"].rolling(252,  min_periods=20).min()
        df["pos_52w"]  = (df["close"] - df["low_52w"]) / \
                         (df["high_52w"] - df["low_52w"] + 1e-9)

        df["high_20d"] = df["high"].rolling(20, min_periods=10).max()
        df["low_20d"]  = df["low"].rolling(20,  min_periods=10).min()
        df["pos_20d"]  = (df["close"] - df["low_20d"]) / \
                         (df["high_20d"] - df["low_20d"] + 1e-9)
        return df

    def feature_importance_df(self, importances: np.ndarray) -> pd.DataFrame:
        df = pd.DataFrame({
            "feature"    : self.feature_cols,
            "importance" : importances,
        }).sort_values("importance", ascending=False).reset_index(drop=True)
        df["cumulative"] = df["importance"].cumsum() / df["importance"].sum()
        return df


# ─────────────────────────────────────────────
# 싱글턴 인스턴스
# ─────────────────────────────────────────────
feature_engineer = FeatureEngineer()