"""
ui/charts/risk_dashboard.py
위험 지표 통합 대시보드 차트 모듈
Plotly subplots 대신 개별 Figure로 분리
"""

import pandas as pd
import plotly.graph_objects as go
from config.settings import UIConfig, RiskConfig
from core.report import report
from data.preprocessor import preprocessor


def plot_close_chart(close: pd.Series, ticker: str = "") -> go.Figure:
    """종가 차트"""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=close.index, y=close,
            name="종가",
            line=dict(color="#2962FF", width=1.5),
            fill="tozeroy",
            fillcolor="rgba(41, 98, 255, 0.05)",
        )
    )
    fig.update_layout(
        title=f"{ticker} 종가",
        template=UIConfig.CHART_TEMPLATE,
        height=300,
        margin=dict(l=60, r=20, t=50, b=40),
        hovermode="x unified",
        xaxis_title="날짜",
        yaxis_title="가격 (원)",
    )
    return fig


def plot_underwater_chart(underwater: pd.Series, mdd_val: float, ticker: str = "") -> go.Figure:
    """수중 곡선 차트"""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=underwater.index, y=underwater,
            name="낙폭",
            line=dict(color="#F44336", width=1.5),
            fill="tozeroy",
            fillcolor="rgba(244, 67, 54, 0.2)",
        )
    )
    if mdd_val:
        fig.add_shape(
            type="line",
            x0=underwater.index.min(), x1=underwater.index.max(),
            y0=mdd_val, y1=mdd_val,
            line=dict(color="gray", width=1, dash="dot"),
        )
        fig.add_annotation(
            x=underwater.index.max(), y=mdd_val,
            text=f"MDD {mdd_val:.1%}",
            showarrow=False,
            font=dict(size=10, color="gray"),
            xanchor="right",
        )
    fig.update_layout(
        title="수중 곡선 (MDD)",
        template=UIConfig.CHART_TEMPLATE,
        height=300,
        margin=dict(l=60, r=20, t=50, b=40),
        hovermode="x unified",
        xaxis_title="날짜",
        yaxis=dict(tickformat=".1%"),
    )
    return fig


def plot_returns_histogram(returns: pd.Series, var_95: float, var_99: float, ticker: str = "") -> go.Figure:
    """수익률 분포 히스토그램"""
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=returns,
            name="수익률",
            marker_color="#2962FF",
            opacity=0.7,
            nbinsx=50,
        )
    )
    for val, color, label in [
        (var_95, "#FF6D00", f"VaR 95% {var_95:.2%}"),
        (var_99, "#F44336", f"VaR 99% {var_99:.2%}"),
    ]:
        if val:
            fig.add_vline(
                x=val,
                line=dict(color=color, width=2, dash="dash"),
                annotation_text=label,
                annotation_position="top left",
            )
    fig.update_layout(
        title="일간 수익률 분포",
        template=UIConfig.CHART_TEMPLATE,
        height=300,
        margin=dict(l=60, r=20, t=50, b=40),
        xaxis=dict(tickformat=".1%"),
        xaxis_title="수익률",
        yaxis_title="빈도",
    )
    return fig


def plot_risk_gauge(
    report_data: dict,
    ticker: str = "",
) -> go.Figure:
    """위험 등급 게이지 차트"""
    grade_score = {"낮음": 1, "보통": 2, "높음": 3, "매우높음": 4}
    grade = report_data.get("종합_위험등급", "보통")
    score = grade_score.get(grade, 2)

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            domain=dict(x=[0, 1], y=[0, 1]),
            title=dict(
                text=f"{ticker} 종합 위험 등급<br>"
                     f"<span style='font-size:0.8em'>{grade}</span>",
                font=dict(size=14),
            ),
            gauge=dict(
                axis=dict(
                    range=[0, 4],
                    tickvals=[1, 2, 3, 4],
                    ticktext=["낮음", "보통", "높음", "매우높음"],
                ),
                bar=dict(color="#2962FF"),
                steps=[
                    dict(range=[0, 1], color="#E8F5E9"),
                    dict(range=[1, 2], color="#FFF9C4"),
                    dict(range=[2, 3], color="#FFE0B2"),
                    dict(range=[3, 4], color="#FFEBEE"),
                ],
                threshold=dict(
                    line=dict(color="#F44336", width=3),
                    thickness=0.75,
                    value=score,
                ),
            ),
        )
    )
    fig.update_layout(
        template=UIConfig.CHART_TEMPLATE,
        height=280,
        margin=dict(l=30, r=30, t=80, b=20),
    )
    return fig


def plot_dashboard(
    df: pd.DataFrame,
    ticker: str = "",
    market_df: pd.DataFrame | None = None,
) -> dict:
    """
    대시보드용 차트 딕셔너리 반환.
    각 차트를 개별 Figure로 분리.

    Returns:
        dict: {
            "result"     : 리포트 데이터,
            "close"      : 종가 차트,
            "underwater" : 수중 곡선 차트,
            "histogram"  : 수익률 분포 차트,
            "gauge"      : 위험 등급 게이지,
        }
    """
    result  = report.single(df, ticker, market_df)
    df      = preprocessor.clean(df)
    close   = df["close"]
    returns = preprocessor.calc_log_returns(df)

    from core.drawdown import drawdown
    underwater = drawdown.underwater_series(close)

    mdd_data = result.get("최대낙폭") or {}
    vc_data  = result.get("VaR_CVaR") or {}

    mdd_val = mdd_data.get("mdd")
    var_95  = vc_data.get("VaR_95")
    var_99  = vc_data.get("VaR_99")

    return {
        "result"     : result,
        "close"      : plot_close_chart(close, ticker),
        "underwater" : plot_underwater_chart(underwater, mdd_val, ticker),
        "histogram"  : plot_returns_histogram(returns, var_95, var_99, ticker),
        "gauge"      : plot_risk_gauge(result, ticker),
    }