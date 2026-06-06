"""
ui/charts/correlation_heatmap.py
상관관계 히트맵 시각화 차트 모듈
"""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from config.settings import UIConfig, RiskConfig
from core.beta_correlation import beta_correlation
from data.preprocessor import preprocessor


def plot_correlation(
    dfs: dict[str, pd.DataFrame],
    method: str = RiskConfig.CORRELATION_METHOD,
) -> go.Figure:
    """
    종목 간 상관관계 히트맵.

    Args:
        dfs   : {ticker: OHLCV DataFrame}
        method: 상관관계 방법 ("pearson" | "spearman" | "kendall")

    Returns:
        go.Figure
    """
    # 종가 DataFrame 생성
    close_dict = {}
    for ticker, df in dfs.items():
        df_clean = preprocessor.clean(df)
        if not df_clean.empty:
            close_dict[ticker] = df_clean["close"]

    close_df       = pd.DataFrame(close_dict).dropna()
    returns_matrix = preprocessor.calc_returns_matrix(close_df)
    corr_matrix    = beta_correlation.correlation_matrix(returns_matrix, method)

    tickers = list(corr_matrix.columns)
    values  = corr_matrix.values.round(3)

    # 텍스트 주석 (상관계수 값)
    text = [[f"{v:.2f}" for v in row] for row in values]

    fig = go.Figure(
        data=go.Heatmap(
            z=values,
            x=tickers,
            y=tickers,
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=12),
            colorscale=[
                [0.0,  "#1565C0"],   # 강한 음의 상관 (파랑)
                [0.5,  "#FFFFFF"],   # 무상관 (흰색)
                [1.0,  "#B71C1C"],   # 강한 양의 상관 (빨강)
            ],
            zmin=-1, zmax=1,
            colorbar=dict(
                title="상관계수",
                tickvals=[-1, -0.5, 0, 0.5, 1],
                ticktext=["-1.0", "-0.5", "0.0", "0.5", "1.0"],
            ),
            hoverongaps=False,
            hovertemplate=(
                "%{y} vs %{x}<br>"
                "상관계수: %{z:.3f}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title=dict(
            text=f"종목 간 상관관계 히트맵 ({method})",
            font=dict(size=16),
        ),
        template=UIConfig.CHART_TEMPLATE,
        height=max(UIConfig.CHART_HEIGHT, len(tickers) * 80),
        margin=dict(l=80, r=40, t=80, b=80),
        xaxis=dict(side="bottom"),
    )

    return fig


def plot_rolling_correlation(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    ticker_a: str = "A",
    ticker_b: str = "B",
    window: int = RiskConfig.ROLLING_WINDOW,
) -> go.Figure:
    """
    두 종목 간 롤링 상관계수 시계열 차트.

    Args:
        df_a    : 종목 A OHLCV DataFrame
        df_b    : 종목 B OHLCV DataFrame
        ticker_a: 종목 A 코드
        ticker_b: 종목 B 코드
        window  : 롤링 윈도우 (기본: 20 거래일)

    Returns:
        go.Figure
    """
    df_a_clean = preprocessor.clean(df_a)
    df_b_clean = preprocessor.clean(df_b)

    returns_a = preprocessor.calc_log_returns(df_a_clean)
    returns_b = preprocessor.calc_log_returns(df_b_clean)

    roll_corr = beta_correlation.rolling_correlation(returns_a, returns_b, window)

    fig = go.Figure()

    # ── 롤링 상관계수 ────────────────────────────
    fig.add_trace(
        go.Scatter(
            x=roll_corr.index,
            y=roll_corr,
            name=f"롤링 상관계수({window}일)",
            line=dict(color="#2962FF", width=1.5),
            fill="tozeroy",
            fillcolor="rgba(41, 98, 255, 0.1)",
        )
    )

    # ── 기준선 ──────────────────────────────────
    for y_val, color, label in [
        ( 1.0, "#B71C1C", "완전 양의 상관"),
        ( 0.5, "#F44336", "강한 양의 상관"),
        ( 0.0, "gray",    "무상관"),
        (-0.5, "#1565C0", "강한 음의 상관"),
        (-1.0, "#0D47A1", "완전 음의 상관"),
    ]:
        fig.add_hline(
            y=y_val,
            line=dict(color=color, width=0.8, dash="dot"),
            annotation_text=label,
            annotation_position="top right" if y_val >= 0 else "bottom right",
        )

    fig.update_layout(
        title=f"{ticker_a} vs {ticker_b} 롤링 상관계수 ({window}일)",
        template=UIConfig.CHART_TEMPLATE,
        height=UIConfig.CHART_HEIGHT,
        hovermode="x unified",
        xaxis_title="날짜",
        yaxis_title="상관계수",
        yaxis=dict(range=[-1.1, 1.1]),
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


def plot_scatter_matrix(
    dfs: dict[str, pd.DataFrame],
) -> go.Figure:
    """
    종목 간 수익률 산점도 행렬 (Scatter Matrix).
    종목 쌍 간의 수익률 분포와 상관관계를 한눈에 파악.

    Args:
        dfs: {ticker: OHLCV DataFrame}

    Returns:
        go.Figure
    """
    close_dict = {}
    for ticker, df in dfs.items():
        df_clean = preprocessor.clean(df)
        if not df_clean.empty:
            close_dict[ticker] = df_clean["close"]

    close_df       = pd.DataFrame(close_dict).dropna()
    returns_matrix = preprocessor.calc_returns_matrix(close_df)

    tickers = list(returns_matrix.columns)
    n       = len(tickers)

    fig = make_subplots(
        rows=n, cols=n,
        shared_xaxes=False,
        shared_yaxes=False,
        vertical_spacing=0.05,
        horizontal_spacing=0.05,
    )

    colors = [
        "#2962FF", "#F44336", "#00BFA5",
        "#FF6D00", "#AA00FF", "#FFC400",
    ]

    for i, ticker_i in enumerate(tickers):
        for j, ticker_j in enumerate(tickers):
            if i == j:
                # 대각선: 수익률 히스토그램
                fig.add_trace(
                    go.Histogram(
                        x=returns_matrix[ticker_i],
                        name=ticker_i,
                        marker_color=colors[i % len(colors)],
                        showlegend=(j == 0),
                        nbinsx=30,
                        opacity=0.7,
                    ),
                    row=i + 1, col=j + 1,
                )
            else:
                # 비대각선: 산점도
                corr_val = float(
                    returns_matrix[ticker_i].corr(returns_matrix[ticker_j])
                )
                fig.add_trace(
                    go.Scatter(
                        x=returns_matrix[ticker_j],
                        y=returns_matrix[ticker_i],
                        mode="markers",
                        marker=dict(
                            color=colors[i % len(colors)],
                            size=3,
                            opacity=0.5,
                        ),
                        name=f"{ticker_i} vs {ticker_j}",
                        showlegend=False,
                        hovertemplate=(
                            f"상관계수: {corr_val:.3f}<br>"
                            f"{ticker_j}: %{{x:.4f}}<br>"
                            f"{ticker_i}: %{{y:.4f}}<extra></extra>"
                        ),
                    ),
                    row=i + 1, col=j + 1,
                )

    # 축 레이블 (대각선 기준)
    for i, ticker in enumerate(tickers):
        fig.update_xaxes(title_text=ticker, row=n, col=i + 1)
        fig.update_yaxes(title_text=ticker, row=i + 1, col=1)

    fig.update_layout(
        title="종목 간 수익률 산점도 행렬",
        template=UIConfig.CHART_TEMPLATE,
        height=200 * n,
        showlegend=False,
        margin=dict(l=60, r=40, t=80, b=60),
    )

    return fig