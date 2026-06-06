"""
core/report.py
위험 지표 통합 리포트 생성 모듈

core/ 의 모든 지표를 하나로 집계하여
단일 종목 또는 포트폴리오 전체 리포트를 반환합니다.
"""

import logging
import pandas as pd
from data.preprocessor import preprocessor
from core.volatility import volatility
from core.drawdown import drawdown
from core.var_cvar import var_cvar
from core.sharpe_sortino import sharpe_sortino
from core.beta_correlation import beta_correlation
from core.portfolio import portfolio
from config.settings import RiskConfig

logger = logging.getLogger("core")


class Report:
    """
    위험 지표 통합 리포트 클래스

    사용 예:
        from core.report import report

        # 단일 종목 리포트
        result = report.single(df, ticker="005930")

        # 포트폴리오 리포트
        result = report.portfolio_report(
            dfs={"005930": df1, "000660": df2},
            weights=[0.6, 0.4],
            market_df=market_df,
        )
    """

    # ─────────────────────────────────────────────
    # 단일 종목 리포트
    # ─────────────────────────────────────────────

    def single(
        self,
        df: pd.DataFrame,
        ticker: str = "",
        market_df: pd.DataFrame | None = None,
    ) -> dict:
        """
        단일 종목 전체 위험 지표 리포트.

        Args:
            df       : OHLCV DataFrame
            ticker   : 종목코드 (로그용)
            market_df: 벤치마크 OHLCV DataFrame (베타 계산용, 선택)

        Returns:
            dict: 전체 위험 지표 딕셔너리
        """
        logger.info("[%s] 단일 종목 리포트 생성 시작", ticker)

        # 전처리
        df      = preprocessor.clean(df)
        close   = df["close"]
        returns = preprocessor.calc_log_returns(df)

        result: dict = {
            "ticker"   : ticker,
            "기간"     : {
                "시작일" : close.index.min().strftime("%Y-%m-%d"),
                "종료일" : close.index.max().strftime("%Y-%m-%d"),
                "거래일" : len(close),
            },
            "기초_통계" : self._basic_stats(returns, close),
        }

        # ── 변동성 ──────────────────────────────
        try:
            result["변동성"] = volatility.summary(returns, ticker)
        except Exception as e:
            logger.error("[%s] 변동성 계산 실패: %s", ticker, e)
            result["변동성"] = None

        # ── 최대 낙폭 ───────────────────────────
        try:
            result["최대낙폭"] = drawdown.summary(close, ticker)
        except Exception as e:
            logger.error("[%s] MDD 계산 실패: %s", ticker, e)
            result["최대낙폭"] = None

        # ── VaR / CVaR ──────────────────────────
        try:
            result["VaR_CVaR"] = var_cvar.summary(returns, ticker)
        except Exception as e:
            logger.error("[%s] VaR/CVaR 계산 실패: %s", ticker, e)
            result["VaR_CVaR"] = None

        # ── 샤프 / 소르티노 / 칼마 ─────────────
        try:
            result["수익률_지표"] = sharpe_sortino.summary(returns, close, ticker)
        except Exception as e:
            logger.error("[%s] 수익률 지표 계산 실패: %s", ticker, e)
            result["수익률_지표"] = None

        # ── 베타 / 상관관계 (벤치마크 있을 때) ──
        if market_df is not None:
            try:
                market_df      = preprocessor.clean(market_df)
                market_returns = preprocessor.calc_log_returns(market_df)
                result["베타_상관관계"] = beta_correlation.summary(
                    returns, market_returns, ticker
                )
            except Exception as e:
                logger.error("[%s] 베타 계산 실패: %s", ticker, e)
                result["베타_상관관계"] = None
        else:
            result["베타_상관관계"] = None

        # ── 종합 위험 등급 ──────────────────────
        result["종합_위험등급"] = self._overall_grade(result)

        logger.info("[%s] 단일 종목 리포트 생성 완료", ticker)
        return result

    # ─────────────────────────────────────────────
    # 포트폴리오 리포트
    # ─────────────────────────────────────────────

    def portfolio_report(
        self,
        dfs: dict[str, pd.DataFrame],
        weights: list | None = None,
        market_df: pd.DataFrame | None = None,
    ) -> dict:
        """
        포트폴리오 전체 위험 지표 리포트.

        Args:
            dfs      : {ticker: OHLCV DataFrame}
            weights  : 종목 비중 (None 이면 동일 비중)
            market_df: 벤치마크 OHLCV DataFrame (선택)

        Returns:
            dict: 포트폴리오 전체 위험 지표
        """
        logger.info("포트폴리오 리포트 생성 시작: %s", list(dfs.keys()))

        # 종가 DataFrame 생성
        close_dict = {}
        for ticker, df in dfs.items():
            df_clean = preprocessor.clean(df)
            if not df_clean.empty:
                close_dict[ticker] = df_clean["close"]

        if len(close_dict) < 2:
            raise ValueError("포트폴리오 리포트는 최소 2개 종목이 필요합니다.")

        close_df      = pd.DataFrame(close_dict).dropna()
        returns_matrix = preprocessor.calc_returns_matrix(close_df)

        result: dict = {
            "종목"       : list(dfs.keys()),
            "비중"       : weights,
            "기간"       : {
                "시작일" : close_df.index.min().strftime("%Y-%m-%d"),
                "종료일" : close_df.index.max().strftime("%Y-%m-%d"),
                "거래일" : len(close_df),
            },
        }

        # ── 포트폴리오 위험 ─────────────────────
        try:
            result["포트폴리오"] = portfolio.summary(returns_matrix, weights)
        except Exception as e:
            logger.error("포트폴리오 위험 계산 실패: %s", e)
            result["포트폴리오"] = None

        # ── 상관관계 행렬 ───────────────────────
        try:
            corr_matrix = beta_correlation.correlation_matrix(returns_matrix)
            result["상관관계_행렬"] = corr_matrix.round(4).to_dict()
        except Exception as e:
            logger.error("상관관계 행렬 계산 실패: %s", e)
            result["상관관계_행렬"] = None

        # ── 종목별 개별 요약 ────────────────────
        result["종목별_요약"] = {}
        for ticker, df in dfs.items():
            try:
                result["종목별_요약"][ticker] = self.single(
                    df, ticker, market_df
                )
            except Exception as e:
                logger.error("[%s] 개별 요약 실패: %s", ticker, e)
                result["종목별_요약"][ticker] = None

        logger.info("포트폴리오 리포트 생성 완료")
        return result

    # ─────────────────────────────────────────────
    # DataFrame 변환 (UI 출력용)
    # ─────────────────────────────────────────────

    def to_dataframe(self, single_report: dict) -> pd.DataFrame:
        """
        단일 종목 리포트 → 보기 좋은 DataFrame 변환.

        Args:
            single_report: report.single() 반환값

        Returns:
            pd.DataFrame: 지표명 / 값 / 설명 컬럼
        """
        rows = []

        ticker = single_report.get("ticker", "")
        period = single_report.get("기간", {})

        rows.append(("기간", f"{period.get('시작일')} ~ {period.get('종료일')}", ""))
        rows.append(("거래일수", period.get("거래일", ""), "영업일 기준"))

        # 기초 통계
        stats_ = single_report.get("기초_통계", {})
        for k, v in stats_.items():
            rows.append((k, v, ""))

        # 변동성
        vol = single_report.get("변동성") or {}
        rows.append(("역사적_변동성", vol.get("역사적_변동성", ""), "연율화 표준편차"))
        rows.append(("EWMA_변동성",   vol.get("EWMA_변동성",   ""), "지수가중 변동성"))
        rows.append(("변동성_등급",   vol.get("변동성_등급",   ""), ""))

        # MDD
        mdd = single_report.get("최대낙폭") or {}
        rows.append(("MDD",          mdd.get("mdd",           ""), "최대 낙폭"))
        rows.append(("MDD_고점일",   mdd.get("peak_date",     ""), ""))
        rows.append(("MDD_저점일",   mdd.get("trough_date",   ""), ""))
        rows.append(("낙폭_기간",    mdd.get("drawdown_days", ""), "거래일"))
        rows.append(("회복_기간",    mdd.get("recovery_days", "미회복"), "거래일"))

        # VaR / CVaR
        vc = single_report.get("VaR_CVaR") or {}
        rows.append(("VaR_95",  vc.get("VaR_95",  ""), "95% 신뢰 수준"))
        rows.append(("VaR_99",  vc.get("VaR_99",  ""), "99% 신뢰 수준"))
        rows.append(("CVaR_95", vc.get("CVaR_95", ""), "95% 조건부 위험"))
        rows.append(("CVaR_99", vc.get("CVaR_99", ""), "99% 조건부 위험"))

        # 수익률 지표
        ri = single_report.get("수익률_지표") or {}
        rows.append(("샤프_비율",    ri.get("샤프_비율",    ""), "위험 대비 수익"))
        rows.append(("소르티노_비율", ri.get("소르티노_비율", ""), "하방 위험 대비 수익"))
        rows.append(("칼마_비율",    ri.get("칼마_비율",    ""), "MDD 대비 수익"))
        rows.append(("연간_수익률",  ri.get("연간_수익률",  ""), "연율화"))

        # 베타
        bc = single_report.get("베타_상관관계") or {}
        if bc:
            rows.append(("베타",   bc.get("베타",   ""), bc.get("베타_해석", "")))
            rows.append(("알파",   bc.get("알파",   ""), "초과 수익률"))
            rows.append(("상관계수", bc.get("상관계수", ""), "vs 벤치마크"))

        # 종합 등급
        rows.append(("종합_위험등급", single_report.get("종합_위험등급", ""), ""))

        df = pd.DataFrame(rows, columns=["지표", "값", "설명"])
        df.insert(0, "종목", ticker)
        return df

    # ─────────────────────────────────────────────
    # 내부 메서드
    # ─────────────────────────────────────────────

    @staticmethod
    def _basic_stats(returns: pd.Series, close: pd.Series) -> dict:
        """기초 통계 계산"""
        return {
            "현재가"     : int(close.iloc[-1]),
            "시작가"     : int(close.iloc[0]),
            "최고가"     : int(close.max()),
            "최저가"     : int(close.min()),
            "평균_일수익률" : round(float(returns.mean()), 6),
            "수익률_왜도" : round(float(returns.skew()), 4),
            "수익률_첨도" : round(float(returns.kurt()), 4),
        }

    @staticmethod
    def _overall_grade(result: dict) -> str:
        """
        변동성 등급 + MDD 기준 종합 위험 등급 산출.
        """
        grade_map = {"낮음": 1, "보통": 2, "높음": 3, "매우높음": 4}

        scores = []

        # 변동성 등급
        vol_grade = (result.get("변동성") or {}).get("변동성_등급")
        if vol_grade and vol_grade in grade_map:
            scores.append(grade_map[vol_grade])

        # MDD 기준 점수
        mdd_val = (result.get("최대낙폭") or {}).get("mdd")
        if mdd_val is not None:
            abs_mdd = abs(mdd_val)
            if abs_mdd < 0.10:
                scores.append(1)
            elif abs_mdd < 0.20:
                scores.append(2)
            elif abs_mdd < 0.35:
                scores.append(3)
            else:
                scores.append(4)

        if not scores:
            return "산출불가"

        avg_score  = sum(scores) / len(scores)
        grade_list = ["낮음", "보통", "높음", "매우높음"]
        return grade_list[min(round(avg_score) - 1, 3)]


# ─────────────────────────────────────────────
# 싱글턴 인스턴스
# ─────────────────────────────────────────────
report = Report()