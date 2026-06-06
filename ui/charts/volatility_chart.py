"""
ui/charts/volatility_chart.py
변동성 시각화 차트 모듈
"""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from config.settings import UIConfig, RiskConfig
from core.volatility import volatility
from data.preprocessor import preprocessor

logger_name = "ui"


def plot_volatility(
    df: pd.DataFrame,
    ticker: str = "",
    window: int = RiskConfig.ROLLING_WINDOW,
) -> go.Figure:
    """
    변동성 시각화 차트.
    - 상단: 종가 + 이동평균선
    - 하단: 롤링 변동성 + EWMA 변동성

    Args:
        df     : OHLCV DataFrame
        ticker : 종목코드 (차트 제목용)
        window : 롤링 윈도우 (기본: 20 거래일)

    Returns:
        go.Figure: Plotly Figure 객체
    """
    df      = preprocessor.clean(df)
    df      = preprocessor.add_technical_columns(df)
    returns = preprocessor.calc_log_returns(df)
    close   = df["close"]

    # 지표 계산
    roll_vol  = volatility.rolling(returns, window)
    ewma_vol  = volatility.ewma_series(returns)
    hist_vol  = volatility.historical(returns)

    # 2행 서브플롯
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=(
            f"{ticker} 종가 및 이동평균",
            f"변동성 (롤링{window}일 / EWMA)",
        ),
        row_heights=[0.6, 0.4],
    )

    # ── 종가 ────────────────────────────────────
    fig.add_trace(
        go.Scatter(
            x=close.index, y=close,
            name="종가",
            line=dict(color="#2962FF", width=1.5),
        ),
        row=1, col=1,
    )

    # ── 이동평균선 ───────────────────────────────
    for ma_col, color, label in [
        ("ma_5",  "#FF6D00", "MA5"),
        ("ma_20", "#00BFA5", "MA20"),
        ("ma_60", "#AA00FF", "MA60"),
    ]:
        if ma_col in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df.index, y=df[ma_col],
                    name=label,
                    line=dict(color=color, width=1, dash="dot"),
                    opacity=0.8,
                ),
                row=1, col=1,
            )

    # ── 롤링 변동성 ─────────────────────────────
    fig.add_trace(
        go.Scatter(
            x=roll_vol.index, y=roll_vol,
            name=f"롤링 변동성({window}일)",
            line=dict(color="#F44336", width=1.5),
            fill="tozeroy",
            fillcolor="rgba(244, 67, 54, 0.1)",
        ),
        row=2, col=1,
    )

    # ── EWMA 변동성 ─────────────────────────────
    fig.add_trace(
        go.Scatter(
            x=ewma_vol.index, y=ewma_vol,
            name="EWMA 변동성",
            line=dict(color="#FF6D00", width=1.5, dash="dash"),
        ),
        row=2, col=1,
    )

    # ── 역사적 변동성 기준선 ─────────────────────
    fig.add_hline(
        y=hist_vol,
        line=dict(color="gray", width=1, dash="dot"),
        annotation_text=f"역사적 변동성 {hist_vol:.1%}",
        annotation_position="top right",
        row=2, col=1,
    )

    # ── 위험 등급 기준선 ─────────────────────────
    thresholds = UIConfig.RISK_THRESHOLDS
    colors     = ["#4CAF50", "#FFC107", "#FF5722"]
    labels     = ["낮음(10%)", "보통(20%)", "높음(30%)"]
    for val, color, label in zip([0.10, 0.20, 0.30], colors, labels):
        fig.add_hline(
            y=val,
            line=dict(color=color, width=0.8, dash="dot"),
            annotation_text=label,
            annotation_position="top left",
            row=2, col=1,
        )

    # ── 레이아웃 ────────────────────────────────
    fig.update_layout(
        title=dict(
            text=f"{ticker} 변동성 분석",
            font=dict(size=16),
        ),
        template=UIConfig.CHART_TEMPLATE,
        height=UIConfig.CHART_HEIGHT * 2,
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        margin=dict(l=60, r=40, t=80, b=40),
    )

    fig.update_yaxes(title_text="가격 (원)",      row=1, col=1)
    fig.update_yaxes(title_text="변동성 (연율화)", row=2, col=1,
                     tickformat=".1%")
    fig.update_xaxes(title_text="날짜", row=2, col=1)

    return fig


def plot_volatility_ratio(
    df: pd.DataFrame,
    ticker: str = "",
    short_window: int = 20,
    long_window: int  = 60,
) -> go.Figure:
    """
    단기/장기 변동성 비율 차트.
    1 초과 = 변동성 확대 구간 (위험 신호).

    Args:
        df          : OHLCV DataFrame
        ticker      : 종목코드
        short_window: 단기 윈도우
        long_window : 장기 윈도우

    Returns:
        go.Figure
    """
    df      = preprocessor.clean(df)
    returns = preprocessor.calc_log_returns(df)

    # 롤링 단기/장기 변동성 비율 계산
    short_vol = returns.rolling(short_window).std() * (RiskConfig.ANNUALIZE_FACTOR ** 0.5)
    long_vol  = returns.rolling(long_window).std()  * (RiskConfig.ANNUALIZE_FACTOR ** 0.5)
    ratio     = (short_vol / long_vol).dropna()

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=ratio.index, y=ratio,
            name=f"변동성 비율({short_window}일/{long_window}일)",
            line=dict(color="#2962FF", width=1.5),
            fill="tozeroy",
            fillcolor="rgba(41, 98, 255, 0.1)",
        )
    )

    # 기준선 (1.0)
    fig.add_hline(
        y=1.0,
        line=dict(color="#F44336", width=1.5, dash="dash"),
        annotation_text="기준선 (1.0)",
        annotation_position="top right",
    )

    fig.update_layout(
        title=f"{ticker} 변동성 비율 ({short_window}일/{long_window}일)",
        template=UIConfig.CHART_TEMPLATE,
        height=UIConfig.CHART_HEIGHT,
        hovermode="x unified",
        xaxis_title="날짜",
        yaxis_title="변동성 비율",
        margin=dict(l=60, r=40, t=60, b=40),
    )

    return fig