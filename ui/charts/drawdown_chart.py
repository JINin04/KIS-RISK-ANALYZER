"""
ui/charts/drawdown_chart.py
최대 낙폭(MDD) 시각화 차트 모듈
"""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from config.settings import UIConfig, RiskConfig
from core.drawdown import drawdown
from data.preprocessor import preprocessor


def plot_drawdown(
    df: pd.DataFrame,
    ticker: str = "",
    window: int = RiskConfig.MDD_WINDOW,
) -> go.Figure:
    """
    낙폭 시각화 차트.
    - 상단: 종가 + MDD 고점/저점 표시
    - 하단: 수중 곡선 (Underwater Curve)

    Args:
        df     : OHLCV DataFrame
        ticker : 종목코드
        window : 롤링 MDD 윈도우

    Returns:
        go.Figure
    """
    df    = preprocessor.clean(df)
    close = df["close"]

    # 지표 계산
    underwater  = drawdown.underwater_series(close)
    rolling_mdd = drawdown.rolling_mdd(close, window)
    mdd_info    = drawdown.mdd_period(close)

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=(
            f"{ticker} 종가 및 MDD 구간",
            "수중 곡선 (Underwater Curve)",
        ),
        row_heights=[0.55, 0.45],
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

    # ── MDD 구간 음영 ────────────────────────────
    peak_date   = pd.Timestamp(mdd_info["peak_date"])
    trough_date = pd.Timestamp(mdd_info["trough_date"])

    fig.add_vrect(
        x0=peak_date, x1=trough_date,
        fillcolor="rgba(244, 67, 54, 0.15)",
        line_width=0,
        annotation_text=f"MDD 구간 ({mdd_info['mdd']:.1%})",
        annotation_position="top left",
        row=1, col=1,
    )

    # ── 고점 마커 ───────────────────────────────
    fig.add_trace(
        go.Scatter(
            x=[peak_date],
            y=[mdd_info["peak_price"]],
            name="고점",
            mode="markers",
            marker=dict(color="#4CAF50", size=10, symbol="triangle-up"),
        ),
        row=1, col=1,
    )

    # ── 저점 마커 ───────────────────────────────
    fig.add_trace(
        go.Scatter(
            x=[trough_date],
            y=[mdd_info["trough_price"]],
            name="저점",
            mode="markers",
            marker=dict(color="#F44336", size=10, symbol="triangle-down"),
        ),
        row=1, col=1,
    )

    # ── 수중 곡선 ───────────────────────────────
    fig.add_trace(
        go.Scatter(
            x=underwater.index, y=underwater,
            name="낙폭",
            line=dict(color="#F44336", width=1.5),
            fill="tozeroy",
            fillcolor="rgba(244, 67, 54, 0.2)",
        ),
        row=2, col=1,
    )

    # ── 롤링 MDD ────────────────────────────────
    fig.add_trace(
        go.Scatter(
            x=rolling_mdd.index, y=rolling_mdd,
            name=f"롤링 MDD({window}일)",
            line=dict(color="#FF6D00", width=1.2, dash="dash"),
        ),
        row=2, col=1,
    )

    # ── MDD 기준선 ──────────────────────────────
    mdd_val = mdd_info["mdd"]
    fig.add_hline(
        y=mdd_val,
        line=dict(color="gray", width=1, dash="dot"),
        annotation_text=f"MDD {mdd_val:.1%}",
        annotation_position="bottom right",
        row=2, col=1,
    )

    # ── 레이아웃 ────────────────────────────────
    # 회복 여부 표시
    recovery = mdd_info.get("recovery_days")
    subtitle = (
        f"낙폭기간: {mdd_info['drawdown_days']}일 | "
        f"회복기간: {recovery}일" if recovery
        else f"낙폭기간: {mdd_info['drawdown_days']}일 | 미회복"
    )

    fig.update_layout(
        title=dict(
            text=f"{ticker} 최대 낙폭(MDD) 분석<br><sup>{subtitle}</sup>",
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
        margin=dict(l=60, r=40, t=100, b=40),
    )

    fig.update_yaxes(title_text="가격 (원)", row=1, col=1)
    fig.update_yaxes(title_text="낙폭",      row=2, col=1,
                     tickformat=".1%")
    fig.update_xaxes(title_text="날짜",      row=2, col=1)

    return fig


def plot_mdd_comparison(
    dfs: dict[str, pd.DataFrame],
) -> go.Figure:
    """
    복수 종목 수중 곡선 비교 차트.

    Args:
        dfs: {ticker: OHLCV DataFrame}

    Returns:
        go.Figure
    """
    colors = [
        "#2962FF", "#F44336", "#00BFA5",
        "#FF6D00", "#AA00FF", "#FFC400",
    ]

    fig = go.Figure()

    for i, (ticker, df) in enumerate(dfs.items()):
        df_clean   = preprocessor.clean(df)
        close      = df_clean["close"]
        underwater = drawdown.underwater_series(close)
        mdd_val    = drawdown.mdd(close)

        color = colors[i % len(colors)]

        fig.add_trace(
            go.Scatter(
                x=underwater.index,
                y=underwater,
                name=f"{ticker} (MDD: {mdd_val:.1%})",
                line=dict(color=color, width=1.5),
                opacity=0.8,
            )
        )

    fig.add_hline(
        y=0,
        line=dict(color="gray", width=0.8),
    )

    fig.update_layout(
        title="종목별 낙폭 비교",
        template=UIConfig.CHART_TEMPLATE,
        height=UIConfig.CHART_HEIGHT,
        hovermode="x unified",
        xaxis_title="날짜",
        yaxis_title="낙폭",
        yaxis_tickformat=".1%",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        margin=dict(l=60, r=40, t=80, b=40),
    )

    return fig