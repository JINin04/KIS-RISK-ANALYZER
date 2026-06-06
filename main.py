"""
main.py
KIS 금융 위험 분석 프로그램 CLI 진입점

사용법:
    # 대시보드 실행
    python main.py

    # 단일 종목 리포트 출력
    python main.py --ticker 005930

    # 복수 종목 리포트
    python main.py --ticker 005930 000660 035420

    # 포트폴리오 리포트
    python main.py --ticker 005930 000660 --weights 0.6 0.4
"""

import argparse
import sys
import subprocess
import logging
import logging.config
import yaml
from pathlib import Path
from config.settings import KISConfig, LogConfig, DEBUG


# ─────────────────────────────────────────────
# 로깅 초기화
# ─────────────────────────────────────────────
def init_logging() -> None:
    """logging.yaml 기반 로거 초기화"""
    log_dir = LogConfig.LOG_DIR
    log_dir.mkdir(parents=True, exist_ok=True)

    yaml_path = Path(__file__).parent / "config" / "logging.yaml"

    if yaml_path.exists():
        with open(yaml_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        logging.config.dictConfig(config)
    else:
        logging.basicConfig(
            level=LogConfig.LOG_LEVEL,
            format=LogConfig.LOG_FORMAT,
            datefmt=LogConfig.DATE_FORMAT,
        )

    logger = logging.getLogger(__name__)
    logger.info("로깅 초기화 완료 (DEBUG=%s)", DEBUG)


# ─────────────────────────────────────────────
# CLI 인자 파서
# ─────────────────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kis-risk-analyzer",
        description="KIS Open API 기반 금융 위험 지표 분석 프로그램",
    )

    subparsers = parser.add_subparsers(dest="command")

    # ── dashboard ──────────────────────────────
    subparsers.add_parser(
        "dashboard",
        help="Streamlit 대시보드 실행 (기본값)",
    )

    # ── report ─────────────────────────────────
    report_parser = subparsers.add_parser(
        "report",
        help="CLI 리포트 출력",
    )
    report_parser.add_argument(
        "--ticker", "-t",
        nargs="+",
        required=True,
        help="종목코드 (예: 005930 또는 005930 000660)",
    )
    report_parser.add_argument(
        "--weights", "-w",
        nargs="+",
        type=float,
        default=None,
        help="포트폴리오 비중 (예: 0.6 0.4)",
    )
    report_parser.add_argument(
        "--period", "-p",
        type=int,
        default=252,
        help="조회 기간 (거래일, 기본: 252)",
    )
    report_parser.add_argument(
        "--benchmark", "-b",
        type=str,
        default="069500",
        help="벤치마크 종목코드 (기본: 069500 KODEX 200)",
    )
    report_parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="결과 CSV 저장 경로 (예: report.csv)",
    )

    # ── validate ───────────────────────────────
    subparsers.add_parser(
        "validate",
        help="환경변수 및 API 연결 검증",
    )

    return parser


# ─────────────────────────────────────────────
# 커맨드 핸들러
# ─────────────────────────────────────────────
def run_dashboard() -> None:
    """Streamlit 대시보드 실행"""
    logger = logging.getLogger(__name__)
    logger.info("Streamlit 대시보드 시작")

    cmd = [sys.executable, "-m", "streamlit", "run", "ui/app.py"]
    subprocess.run(cmd)


def run_report(args: argparse.Namespace) -> None:
    """CLI 리포트 출력"""
    logger = logging.getLogger(__name__)

    from datetime import datetime, timedelta
    from data.loader import loader
    from core.report import report

    tickers = args.ticker
    weights = args.weights
    period  = args.period

    logger.info("리포트 생성 시작: %s", tickers)

    # 날짜 계산
    end_date   = datetime.today().strftime("%Y%m%d")
    start_date = (datetime.today() - timedelta(days=period * 1.5)).strftime("%Y%m%d")

    # 데이터 로드
    print(f"\n📥 데이터 로드 중: {tickers}")
    dfs        = loader.load_multiple(*tickers, start_date=start_date, end_date=end_date)
    market_df  = loader.load_daily_price(args.benchmark, start_date, end_date)

    if len(tickers) == 1:
        # 단일 종목 리포트
        ticker = tickers[0]
        df     = dfs.get(ticker)

        if df is None or df.empty:
            print(f"❌ {ticker} 데이터를 불러오지 못했습니다.")
            return

        result    = report.single(df, ticker, market_df)
        df_report = report.to_dataframe(result)

        print(f"\n{'='*60}")
        print(f"  {ticker} 위험 분석 리포트")
        print(f"{'='*60}")
        print(df_report.to_string(index=False))

    else:
        # 포트폴리오 리포트
        result = report.portfolio_report(dfs, weights, market_df)

        print(f"\n{'='*60}")
        print(f"  포트폴리오 위험 분석 리포트: {tickers}")
        print(f"{'='*60}")

        port = result.get("포트폴리오") or {}
        print(f"\n📊 포트폴리오 요약")
        print(f"  변동성    : {port.get('포트폴리오_변동성', '-'):.2%}"
              if port.get('포트폴리오_변동성') else "  변동성    : -")
        print(f"  수익률    : {port.get('포트폴리오_수익률', '-'):.2%}"
              if port.get('포트폴리오_수익률') else "  수익률    : -")
        print(f"  분산효과  : {port.get('분산_효과_비율', '-'):.2f}"
              if port.get('분산_효과_비율') else "  분산효과  : -")

        print(f"\n📌 종목별 위험 기여도")
        for t, rc in (port.get("위험_기여도") or {}).items():
            print(f"  {t}: {rc:.2%}")

    # CSV 저장
    if args.output and len(tickers) == 1:
        df_report["값"] = df_report["값"].astype(str)
        df_report.to_csv(args.output, index=False, encoding="utf-8-sig")
        print(f"\n💾 CSV 저장 완료: {args.output}")

    print(f"\n✅ 리포트 생성 완료")


def run_validate() -> None:
    """환경변수 및 API 연결 검증"""
    print("\n🔍 환경 검증 시작...\n")

    # 환경변수 체크
    try:
        KISConfig.validate()
        print("✅ 환경변수: 정상")
    except EnvironmentError as e:
        print(f"❌ 환경변수 오류: {e}")
        return

    # 모드 확인
    mode = "실전" if KISConfig.IS_REAL else "모의"
    print(f"✅ 투자 모드: {mode}")
    print(f"✅ API URL  : {KISConfig.base_url()}")

    # 토큰 발급 테스트
    if not DEBUG:
        try:
            from api.kis_auth import auth
            token = auth.get_token()
            print(f"✅ 토큰 발급: 성공")
            print(f"   {auth.token_info()}")
        except Exception as e:
            print(f"❌ 토큰 발급 실패: {e}")
    else:
        print("ℹ️  개발 모드: 실제 API 연결 생략 (mock 사용)")

    print("\n✅ 환경 검증 완료")


# ─────────────────────────────────────────────
# 진입점
# ─────────────────────────────────────────────
def main() -> None:
    init_logging()

    parser = build_parser()
    args   = parser.parse_args()

    # 기본값: dashboard
    if args.command is None or args.command == "dashboard":
        run_dashboard()
    elif args.command == "report":
        run_report(args)
    elif args.command == "validate":
        run_validate()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()