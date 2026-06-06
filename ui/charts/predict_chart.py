"""
ui/charts/predict_chart.py
예측 결과 시각화 차트 모듈
"""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from config.settings import UIConfig


def plot_prediction_probability(
    pred_series: pd.DataFrame,
    close      : pd.Series,
    ticker     : str = "",
) -> go.Figure:
    """
    상승/하락 예측 확률 시계열 차트.
    - 상단: 종가
    - 하단: 상승/하락 확률

    Args:
        pred_series: risk_predictor.predict_series() 반환값
        close      : 종가 시계열
        ticker     : 종목코드

    Returns:
        go.Figure
    """
    common_idx  = close.index.intersection(pred_series.index)
    close       = close.loc[common_idx]
    pred_series = pred_series.loc[common_idx]

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=(
            f"{ticker} 종가",
            "상승 / 하락 예측 확률",
        ),
        row_heights=[0.5, 0.5],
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

    # 상승 예측 구간 배경
    up_mask   = pred_series["direction"] == "상승"
    down_mask = pred_series["direction"] == "하락"

    if up_mask.any():
        fig.add_trace(
            go.Scatter(
                x=close[up_mask].index,
                y=close[up_mask],
                mode="markers",
                name="상승 예측",
                marker=dict(color="#4CAF50", size=4, symbol="circle"),
                opacity=0.6,
            ),
            row=1, col=1,
        )

    if down_mask.any():
        fig.add_trace(
            go.Scatter(
                x=close[down_mask].index,
                y=close[down_mask],
                mode="markers",
                name="하락 예측",
                marker=dict(color="#F44336", size=4, symbol="circle"),
                opacity=0.6,
            ),
            row=1, col=1,
        )

    # ── 상승 확률 ────────────────────────────────
    fig.add_trace(
        go.Scatter(
            x=pred_series.index,
            y=pred_series["rise_prob"],
            name="상승 확률",
            line=dict(color="#4CAF50", width=1.5),
            fill="tozeroy",
            fillcolor="rgba(76, 175, 80, 0.15)",
        ),
        row=2, col=1,
    )

    # ── 하락 확률 ────────────────────────────────
    fig.add_trace(
        go.Scatter(
            x=pred_series.index,
            y=pred_series["fall_prob"],
            name="하락 확률",
            line=dict(color="#F44336", width=1.5),
            fill="tozeroy",
            fillcolor="rgba(244, 67, 54, 0.15)",
        ),
        row=2, col=1,
    )

    # 기준선 0.5
    fig.add_hline(
        y=0.5,
        line=dict(color="gray", width=1, dash="dot"),
        annotation_text="기준선 (0.5)",
        annotation_position="top right",
        row=2, col=1,
    )

    fig.update_layout(
        title=f"{ticker} 위험 수준 예측",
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

    fig.update_yaxes(title_text="가격 (원)", row=1, col=1)
    fig.update_yaxes(title_text="확률", row=2, col=1,
                     tickformat=".0%", range=[0, 1])
    fig.update_xaxes(title_text="날짜", row=2, col=1)

    return fig


def plot_backtest(bt_result: dict, ticker: str = "") -> go.Figure:
    """
    백테스트 결과 시각화.
    - 상단: 전략 vs Buy & Hold 누적 수익률
    - 하단: 낙폭 (Drawdown)

    Args:
        bt_result: evaluator.backtest() 반환값
        ticker   : 종목코드

    Returns:
        go.Figure
    """
    strategy_cum  = bt_result.get("strategy_cum")
    bnh_cum       = bt_result.get("bnh_cum")
    drawdown      = bt_result.get("drawdown_series")

    if strategy_cum is None:
        return go.Figure()

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=(
            "누적 수익률: 예측 전략 vs Buy & Hold",
            "전략 낙폭 (Drawdown)",
        ),
        row_heights=[0.6, 0.4],
    )

    # ── 전략 누적 수익률 ─────────────────────────
    fig.add_trace(
        go.Scatter(
            x=strategy_cum.index,
            y=(strategy_cum - 1) * 100,
            name="예측 전략",
            line=dict(color="#2962FF", width=2),
        ),
        row=1, col=1,
    )

    # ── Buy & Hold ───────────────────────────────
    fig.add_trace(
        go.Scatter(
            x=bnh_cum.index,
            y=(bnh_cum - 1) * 100,
            name="Buy & Hold",
            line=dict(color="#FF6D00", width=1.5, dash="dash"),
        ),
        row=1, col=1,
    )

    fig.add_hline(
        y=0,
        line=dict(color="gray", width=1),
        row=1, col=1,
    )

    # ── 낙폭 ────────────────────────────────────
    if drawdown is not None:
        fig.add_trace(
            go.Scatter(
                x=drawdown.index,
                y=drawdown * 100,
                name="낙폭",
                line=dict(color="#F44336", width=1.2),
                fill="tozeroy",
                fillcolor="rgba(244, 67, 54, 0.2)",
            ),
            row=2, col=1,
        )

    # 성과 지표 주석
    total_ret = bt_result.get("전략_누적수익률", 0)
    bnh_ret   = bt_result.get("BnH_누적수익률", 0)
    sharpe    = bt_result.get("전략_샤프비율", 0)
    mdd       = bt_result.get("전략_MDD", 0)

    subtitle = (
        f"전략: {total_ret:.1%} | BnH: {bnh_ret:.1%} | "
        f"샤프: {sharpe:.2f} | MDD: {mdd:.1%}"
    )

    fig.update_layout(
        title=dict(
            text=f"{ticker} 백테스트 결과<br><sup>{subtitle}</sup>",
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

    fig.update_yaxes(title_text="수익률 (%)", row=1, col=1)
    fig.update_yaxes(title_text="낙폭 (%)",   row=2, col=1)
    fig.update_xaxes(title_text="날짜",       row=2, col=1)

    return fig


def plot_feature_importance(fi_df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """
    피처 중요도 가로 막대 차트.

    Args:
        fi_df : feature_engineer.feature_importance_df() 반환값
        top_n : 상위 N개 표시

    Returns:
        go.Figure
    """
    df = fi_df.head(top_n).sort_values("importance")

    fig = go.Figure(
        go.Bar(
            x=df["importance"],
            y=df["feature"],
            orientation="h",
            marker=dict(
                color=df["importance"],
                colorscale="Blues",
            ),
        )
    )

    fig.update_layout(
        title=f"피처 중요도 Top {top_n}",
        template=UIConfig.CHART_TEMPLATE,
        height=max(300, top_n * 28),
        margin=dict(l=150, r=40, t=60, b=40),
        xaxis_title="중요도",
        yaxis_title="피처",
    )

    return fig


def plot_risk_level_timeline(
    pred_series: pd.DataFrame,
    ticker     : str = "",
) -> go.Figure:
    """
    위험 수준 타임라인 차트.
    각 시점의 위험 수준(낮음/보통/높음)을 색상으로 표시.

    Args:
        pred_series: risk_predictor.predict_series() 반환값
        ticker     : 종목코드

    Returns:
        go.Figure
    """
    risk_color = {"낮음": "#4CAF50", "보통": "#FFC107", "높음": "#F44336"}
    risk_value = {"낮음": 1, "보통": 2, "높음": 3}

    y_vals  = pred_series["risk_level"].map(risk_value)
    colors  = pred_series["risk_level"].map(risk_color)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=pred_series.index,
            y=y_vals,
            mode="markers",
            marker=dict(
                color=colors,
                size=6,
            ),
            name="위험 수준",
            text=pred_series["risk_level"],
            hovertemplate="%{x}<br>위험 수준: %{text}<extra></extra>",
        )
    )

    fig.update_layout(
        title=f"{ticker} 위험 수준 타임라인",
        template=UIConfig.CHART_TEMPLATE,
        height=250,
        margin=dict(l=60, r=40, t=60, b=40),
        yaxis=dict(
            tickvals=[1, 2, 3],
            ticktext=["낮음", "보통", "높음"],
        ),
        xaxis_title="날짜",
    )

    return fig