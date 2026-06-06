"""
ui/app.py
Streamlit 메인 애플리케이션
실행: streamlit run ui/app.py
"""

import streamlit as st
import pandas as pd
from config.settings import UIConfig, DataConfig
from data.loader import loader
from data.preprocessor import preprocessor
from core.report import report
from ui.charts.volatility_chart import plot_volatility, plot_volatility_ratio
from ui.charts.drawdown_chart import plot_drawdown, plot_mdd_comparison
from ui.charts.correlation_heatmap import plot_correlation, plot_rolling_correlation
from ui.charts.risk_dashboard import plot_dashboard, plot_risk_gauge
from ui.charts.predict_chart import (
    plot_prediction_probability,
    plot_backtest,
    plot_feature_importance,
    plot_risk_level_timeline,
)


# ─────────────────────────────────────────────
# 데이터 로드 (캐시)
# ─────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner="데이터 로드 중...")
def load_data(tickers: tuple, period_days: int) -> dict[str, pd.DataFrame]:
    from datetime import datetime, timedelta
    end_date   = datetime.today().strftime("%Y%m%d")
    start_date = (datetime.today() - timedelta(days=period_days * 1.5)).strftime("%Y%m%d")
    return loader.load_multiple(*tickers, start_date=start_date, end_date=end_date)


@st.cache_data(ttl=3600, show_spinner="벤치마크 로드 중...")
def load_benchmark(benchmark: str, period_days: int) -> pd.DataFrame:
    from datetime import datetime, timedelta
    end_date   = datetime.today().strftime("%Y%m%d")
    start_date = (datetime.today() - timedelta(days=period_days * 1.5)).strftime("%Y%m%d")
    return loader.load_daily_price(benchmark, start_date, end_date)


# ─────────────────────────────────────────────
# 사이드바
# ─────────────────────────────────────────────
def render_sidebar() -> dict:
    st.sidebar.title("⚙️ 분석 설정")

    st.sidebar.subheader("📌 종목 선택")
    ticker_input = st.sidebar.text_input(
        "종목코드 (쉼표로 구분)",
        value="005930, 000660, 035420",
        help="KIS API 종목코드. 예: 005930 (삼성전자)",
    )
    tickers = [t.strip() for t in ticker_input.split(",") if t.strip()]

    benchmark = st.sidebar.text_input(
        "벤치마크 종목코드",
        value="069500",
        help="기본값: KODEX 200 (069500)",
    )

    st.sidebar.subheader("📅 조회 기간")
    period = st.sidebar.selectbox(
        "기간 선택",
        options=["3개월", "6개월", "1년", "2년", "3년"],
        index=2,
    )
    period_days = {
        "3개월": 63, "6개월": 126,
        "1년": 252, "2년": 504, "3년": 756,
    }[period]

    st.sidebar.subheader("⚖️ 포트폴리오 비중")
    equal_weight = st.sidebar.checkbox("동일 비중", value=True)
    weights = None
    if not equal_weight and len(tickers) > 0:
        weights = []
        total = 0.0
        for ticker in tickers:
            w = st.sidebar.slider(
                f"{ticker} 비중 (%)",
                min_value=0, max_value=100,
                value=int(100 / len(tickers)),
            )
            weights.append(w / 100)
            total += w
        if abs(total - 100) > 1:
            st.sidebar.warning(f"비중 합계: {total:.0f}% (100%가 되어야 합니다)")

    st.sidebar.subheader("📐 VaR 방법론")
    var_method = st.sidebar.radio(
        "계산 방법",
        options=["historical", "parametric", "monte_carlo"],
        format_func=lambda x: {
            "historical"  : "역사적 시뮬레이션",
            "parametric"  : "모수적 (정규분포)",
            "monte_carlo" : "몬테카를로",
        }[x],
    )

    return {
        "tickers"     : tickers,
        "benchmark"   : benchmark,
        "period_days" : period_days,
        "weights"     : weights,
        "var_method"  : var_method,
    }


# ─────────────────────────────────────────────
# 탭별 렌더링
# ─────────────────────────────────────────────
def render_dashboard_tab(dfs: dict, settings: dict, market_df: pd.DataFrame) -> None:
    st.subheader("📊 종합 위험 대시보드")
    tickers  = list(dfs.keys())
    selected = st.selectbox("종목 선택", tickers)
    df       = dfs.get(selected)

    if df is None or df.empty:
        st.warning(f"{selected} 데이터가 없습니다.")
        return

    with st.spinner("분석 중..."):
        charts = plot_dashboard(df, selected, market_df)

    result   = charts["result"]
    grade    = result.get("종합_위험등급", "보통")
    grade_emoji = {"낮음": "🟢", "보통": "🟡", "높음": "🟠", "매우높음": "🔴"}
    emoji    = grade_emoji.get(grade, "⚪")

    st.markdown(f"### {emoji} {selected} 위험 등급: **{grade}**")
    st.divider()

    col1, col2 = st.columns([3, 1])
    with col1:
        st.plotly_chart(charts["close"], use_container_width=True)
    with col2:
        st.plotly_chart(charts["gauge"], use_container_width=True)

    vol_data = result.get("변동성")      or {}
    mdd_data = result.get("최대낙폭")    or {}
    vc_data  = result.get("VaR_CVaR")   or {}
    ri_data  = result.get("수익률_지표") or {}

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("📊 역사적 변동성",
                  f"{vol_data.get('역사적_변동성', 0):.2%}" if vol_data.get('역사적_변동성') else "-",
                  help="연율화 표준편차")
        st.metric("📊 EWMA 변동성",
                  f"{vol_data.get('EWMA_변동성', 0):.2%}" if vol_data.get('EWMA_변동성') else "-")
    with c2:
        st.metric("📉 최대 낙폭(MDD)",
                  f"{mdd_data.get('mdd', 0):.2%}" if mdd_data.get('mdd') else "-",
                  help="전체 기간 최대 손실")
        st.metric("📅 낙폭 기간",
                  f"{mdd_data.get('drawdown_days', '-')}일" if mdd_data.get('drawdown_days') else "-")
    with c3:
        st.metric("⚠️ VaR 95%",
                  f"{vc_data.get('VaR_95', 0):.2%}" if vc_data.get('VaR_95') else "-",
                  help="95% 신뢰 수준 최대 손실")
        st.metric("⚠️ CVaR 95%",
                  f"{vc_data.get('CVaR_95', 0):.2%}" if vc_data.get('CVaR_95') else "-")
    with c4:
        st.metric("📈 샤프 비율",
                  f"{ri_data.get('샤프_비율', 0):.2f}" if ri_data.get('샤프_비율') else "-",
                  help="위험 대비 수익")
        st.metric("📈 소르티노 비율",
                  f"{ri_data.get('소르티노_비율', 0):.2f}" if ri_data.get('소르티노_비율') else "-")

    st.divider()
    col3, col4 = st.columns(2)
    with col3:
        st.plotly_chart(charts["underwater"], use_container_width=True)
    with col4:
        st.plotly_chart(charts["histogram"], use_container_width=True)

    with st.expander("📋 기초 통계 보기"):
        stats = result.get("기초_통계", {})
        sc1, sc2, sc3, sc4 = st.columns(4)
        cols = [sc1, sc2, sc3, sc4]
        for i, (k, v) in enumerate(stats.items()):
            with cols[i % 4]:
                if isinstance(v, float):
                    st.metric(k, f"{v:.4f}")
                else:
                    st.metric(k, f"{v:,}")


def render_volatility_tab(dfs: dict, settings: dict) -> None:
    st.subheader("📉 변동성 분석")
    tickers  = list(dfs.keys())
    selected = st.selectbox("종목 선택", tickers, key="vol_select")
    df       = dfs.get(selected)

    if df is None or df.empty:
        st.warning(f"{selected} 데이터가 없습니다.")
        return

    fig = plot_volatility(df, selected)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("**단기/장기 변동성 비율**")
    fig_ratio = plot_volatility_ratio(df, selected)
    st.plotly_chart(fig_ratio, use_container_width=True)


def render_drawdown_tab(dfs: dict) -> None:
    st.subheader("🕳️ 최대 낙폭(MDD) 분석")
    tickers  = list(dfs.keys())
    selected = st.selectbox("종목 선택", tickers, key="mdd_select")
    df       = dfs.get(selected)

    if df is None or df.empty:
        st.warning(f"{selected} 데이터가 없습니다.")
        return

    fig = plot_drawdown(df, selected)
    st.plotly_chart(fig, use_container_width=True)

    if len(dfs) > 1:
        st.markdown("---")
        st.markdown("**종목별 낙폭 비교**")
        valid_dfs = {t: d for t, d in dfs.items() if not d.empty}
        fig_cmp   = plot_mdd_comparison(valid_dfs)
        st.plotly_chart(fig_cmp, use_container_width=True)


def render_correlation_tab(dfs: dict) -> None:
    st.subheader("🔗 상관관계 분석")
    valid_dfs = {t: d for t, d in dfs.items() if not d.empty}

    if len(valid_dfs) < 2:
        st.warning("상관관계 분석은 최소 2개 종목이 필요합니다.")
        return

    method = st.radio(
        "상관관계 방법",
        ["pearson", "spearman", "kendall"],
        horizontal=True,
    )
    fig = plot_correlation(valid_dfs, method)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("**롤링 상관계수**")
    tickers = list(valid_dfs.keys())
    col1, col2 = st.columns(2)
    with col1:
        ticker_a = st.selectbox("종목 A", tickers, index=0)
    with col2:
        ticker_b = st.selectbox("종목 B", tickers, index=1)

    if ticker_a != ticker_b:
        fig_roll = plot_rolling_correlation(
            valid_dfs[ticker_a], valid_dfs[ticker_b],
            ticker_a, ticker_b,
        )
        st.plotly_chart(fig_roll, use_container_width=True)


def render_predict_tab(dfs: dict) -> None:
    """예측 탭 (2차 목표)"""
    st.subheader("🤖 위험 수준 예측 (XGBoost)")

    tickers  = list(dfs.keys())
    selected = st.selectbox("종목 선택", tickers, key="pred_select")
    df       = dfs.get(selected)

    if df is None or df.empty:
        st.warning(f"{selected} 데이터가 없습니다.")
        return

    if len(df) < 100:
        st.warning("예측 모델 학습을 위해 최소 100일 이상의 데이터가 필요합니다. 조회 기간을 늘려주세요.")
        return

    # 예측 기간 설정
    col1, col2 = st.columns(2)
    with col1:
        horizon = st.selectbox(
            "예측 기간",
            options=[3, 5, 10, 20],
            index=1,
            format_func=lambda x: f"{x}일 후",
        )
    with col2:
        run_backtest = st.checkbox("백테스트 실행", value=True)

    if st.button("🚀 예측 모델 학습 및 예측 시작", type="primary"):
        from predict.model import risk_predictor
        from predict.evaluator import evaluator

        # ── 학습 ──────────────────────────────────
        with st.spinner("모델 학습 중... (약 10~30초 소요)"):
            try:
                train_result = risk_predictor.train(df, selected, horizon)
            except Exception as e:
                st.error(f"학습 실패: {e}")
                return

        # ── 최신 예측 ─────────────────────────────
        try:
            pred_now = risk_predictor.predict(df)
        except Exception as e:
            st.error(f"예측 실패: {e}")
            return

        # ── 결과 카드 ─────────────────────────────
        st.divider()
        st.markdown(f"### 📅 향후 {horizon}일 예측 결과")

        direction = pred_now["direction"]
        rise_prob = pred_now["rise_prob"]
        fall_prob = pred_now["fall_prob"]
        risk_lvl  = pred_now["risk_level"]
        conf      = pred_now["confidence"]

        dir_emoji  = "📈" if direction == "상승" else "📉"
        risk_emoji = {"낮음": "🟢", "보통": "🟡", "높음": "🔴"}.get(risk_lvl, "⚪")

        mc1, mc2, mc3, mc4 = st.columns(4)
        with mc1:
            st.metric(f"{dir_emoji} 예측 방향", direction)
        with mc2:
            st.metric("📈 상승 확률", f"{rise_prob:.1%}")
        with mc3:
            st.metric("📉 하락 확률", f"{fall_prob:.1%}")
        with mc4:
            st.metric(f"{risk_emoji} 위험 수준", risk_lvl,
                      help=f"예측 신뢰도: {conf}")

        # ── 모델 성능 ─────────────────────────────
        st.divider()
        st.markdown("### 📊 모델 성능")

        eval_result = evaluator.evaluate(
            train_result["y_test"],
            train_result["y_pred"],
            train_result["y_prob"],
        )

        ec1, ec2, ec3, ec4 = st.columns(4)
        with ec1:
            st.metric("정확도", f"{eval_result['정확도']:.1%}")
        with ec2:
            st.metric("AUC",   f"{eval_result['AUC']:.4f}")
        with ec3:
            st.metric("상승 예측 정확도", f"{eval_result['상승_예측_정확도']:.1%}")
        with ec4:
            st.metric("하락 예측 정확도", f"{eval_result['하락_예측_정확도']:.1%}")

        # ── 예측 확률 시계열 차트 ──────────────────
        st.divider()
        try:
            pred_series = risk_predictor.predict_series(df)
            close       = preprocessor.clean(df)["close"]

            fig_prob = plot_prediction_probability(pred_series, close, selected)
            st.plotly_chart(fig_prob, use_container_width=True)

            # 위험 수준 타임라인
            fig_timeline = plot_risk_level_timeline(pred_series, selected)
            st.plotly_chart(fig_timeline, use_container_width=True)

        except Exception as e:
            st.warning(f"예측 시계열 차트 생성 실패: {e}")

        # ── 피처 중요도 ───────────────────────────
        st.divider()
        st.markdown("### 🔍 피처 중요도 Top 15")
        fi_df = train_result.get("feature_importance")
        if fi_df is not None:
            fig_fi = plot_feature_importance(fi_df)
            st.plotly_chart(fig_fi, use_container_width=True)

        # ── 백테스트 ──────────────────────────────
        if run_backtest:
            st.divider()
            st.markdown("### 💰 백테스트 결과")
            try:
                pred_series = risk_predictor.predict_series(df)
                bt_result   = evaluator.backtest(df, pred_series)

                if bt_result:
                    bc1, bc2, bc3, bc4 = st.columns(4)
                    with bc1:
                        st.metric("전략 수익률",
                                  f"{bt_result['전략_누적수익률']:.2%}")
                    with bc2:
                        st.metric("Buy & Hold",
                                  f"{bt_result['BnH_누적수익률']:.2%}")
                    with bc3:
                        st.metric("초과 수익률",
                                  f"{bt_result['초과수익률']:.2%}")
                    with bc4:
                        st.metric("샤프 비율",
                                  f"{bt_result['전략_샤프비율']:.2f}")

                    fig_bt = plot_backtest(bt_result, selected)
                    st.plotly_chart(fig_bt, use_container_width=True)

            except Exception as e:
                st.warning(f"백테스트 실패: {e}")


def render_report_tab(dfs: dict, settings: dict, market_df: pd.DataFrame) -> None:
    st.subheader("📋 위험 지표 리포트")
    tickers  = list(dfs.keys())
    selected = st.selectbox("종목 선택", tickers, key="report_select")
    df       = dfs.get(selected)

    if df is None or df.empty:
        st.warning(f"{selected} 데이터가 없습니다.")
        return

    with st.spinner("리포트 생성 중..."):
        result    = report.single(df, selected, market_df)
        df_report = report.to_dataframe(result)

    df_report["값"] = df_report["값"].astype(str)
    st.dataframe(df_report, use_container_width=True, hide_index=True)

    csv = df_report.to_csv(index=False, encoding="utf-8-sig")
    st.download_button(
        label="📥 CSV 다운로드",
        data=csv,
        file_name=f"{selected}_risk_report.csv",
        mime="text/csv",
    )


# ─────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────
def main() -> None:
    st.set_page_config(
        page_title=UIConfig.STREAMLIT_TITLE,
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title(f"📊 {UIConfig.STREAMLIT_TITLE}")

    settings = render_sidebar()
    tickers  = settings["tickers"]

    if not tickers:
        st.info("👈 사이드바에서 종목코드를 입력하세요.")
        return

    with st.spinner("데이터 로드 중..."):
        dfs       = load_data(tuple(tickers), settings["period_days"])
        market_df = load_benchmark(settings["benchmark"], settings["period_days"])

    valid = {t: d for t, d in dfs.items() if not d.empty}
    if not valid:
        st.error("데이터를 불러오지 못했습니다. 종목코드를 확인해주세요.")
        return

    st.success(f"✅ {len(valid)}개 종목 데이터 로드 완료")

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📊 대시보드",
        "📉 변동성",
        "🕳️ 낙폭(MDD)",
        "🔗 상관관계",
        "🤖 예측",
        "📋 리포트",
    ])

    with tab1:
        render_dashboard_tab(dfs, settings, market_df)
    with tab2:
        render_volatility_tab(dfs, settings)
    with tab3:
        render_drawdown_tab(dfs)
    with tab4:
        render_correlation_tab(dfs)
    with tab5:
        render_predict_tab(dfs)
    with tab6:
        render_report_tab(dfs, settings, market_df)


if __name__ == "__main__":
    main()