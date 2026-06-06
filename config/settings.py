"""
config/settings.py
프로젝트 전역 설정 상수 관리
민감 정보(.env)는 이 파일에 직접 작성하지 않습니다.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# ─────────────────────────────────────────────
# 경로 설정
# ─────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent  # 프로젝트 루트
ENV_FILE  = BASE_DIR / "config" / ".env"

load_dotenv(ENV_FILE)


# ─────────────────────────────────────────────
# KIS Open API 인증 정보 (.env 에서 로드)
# ─────────────────────────────────────────────
class KISConfig:
    APP_KEY    : str = os.getenv("KIS_APP_KEY",    "")
    APP_SECRET : str = os.getenv("KIS_APP_SECRET", "")
    ACCOUNT_NO : str = os.getenv("KIS_ACCOUNT_NO", "")   # 계좌번호 (하이픈 제외)

    # 실전 / 모의 전환
    IS_REAL : bool = os.getenv("KIS_IS_REAL", "false").lower() == "true"

    BASE_URL_REAL    : str = "https://openapi.koreainvestment.com:9443"
    BASE_URL_VIRTUAL : str = "https://openapivts.koreainvestment.com:29443"

    @classmethod
    def base_url(cls) -> str:
        return cls.BASE_URL_REAL if cls.IS_REAL else cls.BASE_URL_VIRTUAL

    @classmethod
    def validate(cls) -> None:
        """앱 시작 시 필수 환경변수 누락 여부 체크"""
        missing = [k for k, v in {
            "KIS_APP_KEY":    cls.APP_KEY,
            "KIS_APP_SECRET": cls.APP_SECRET,
            "KIS_ACCOUNT_NO": cls.ACCOUNT_NO,
        }.items() if not v]
        if missing:
            raise EnvironmentError(f"[settings] 누락된 환경변수: {', '.join(missing)}")


# ─────────────────────────────────────────────
# API 요청 설정
# ─────────────────────────────────────────────
class APIConfig:
    TIMEOUT          : int   = 10    # 요청 타임아웃 (초)
    RETRY_COUNT      : int   = 3     # 실패 시 재시도 횟수
    RETRY_DELAY      : float = 1.0   # 재시도 대기 시간 (초)
    RATE_LIMIT_DELAY : float = 0.5   # API 호출 간격 (초) — 초당 20건 제한


# ─────────────────────────────────────────────
# 데이터 수집 기본값
# ─────────────────────────────────────────────
class DataConfig:
    DEFAULT_PERIOD_DAYS  : int  = 252        # 기본 조회 기간 (영업일 1년)
    MAX_PERIOD_DAYS      : int  = 252 * 3    # 최대 조회 기간 (영업일 3년)

    CACHE_ENABLED        : bool = True
    CACHE_EXPIRE_SECONDS : int  = 3600       # 캐시 유효 시간 (1시간)

    DB_PATH : Path = BASE_DIR / "data" / "storage" / "market_data.db"

    # KIS API 시장 구분 코드
    MARKET_CODE : dict = {
        "KOSPI"  : "J",
        "KOSDAQ" : "Q",
        "ETF"    : "W",
    }


# ─────────────────────────────────────────────
# 위험 지표 계산 파라미터 (1차 목표)
# ─────────────────────────────────────────────
class RiskConfig:
    # 변동성
    ANNUALIZE_FACTOR : int   = 252    # 연율화 계수 (영업일)
    EWMA_LAMBDA      : float = 0.94   # EWMA 감쇠 계수 (RiskMetrics 표준)
    ROLLING_WINDOW   : int   = 20     # 단기 변동성 롤링 윈도우

    # VaR / CVaR
    VAR_CONFIDENCE_LEVELS   : list = [0.95, 0.99]
    VAR_METHOD              : str  = "historical"   # historical | parametric | monte_carlo
    MONTE_CARLO_SIMULATIONS : int  = 10_000

    # 최대 낙폭 (MDD)
    MDD_WINDOW : int = 252

    # 포트폴리오
    RISK_FREE_RATE   : float = 0.035      # 무위험 수익률 (연 3.5%)
    BENCHMARK_TICKER : str   = "069500"   # KODEX 200 ETF

    # 상관관계
    CORRELATION_METHOD     : str = "pearson"   # pearson | spearman | kendall
    MIN_CORRELATION_PERIOD : int = 60


# ─────────────────────────────────────────────
# 시각화 설정 (1차 목표)
# ─────────────────────────────────────────────
class UIConfig:
    STREAMLIT_TITLE : str = "KIS 금융 위험 분석 대시보드"
    CHART_HEIGHT    : int = 400
    CHART_TEMPLATE  : str = "plotly_white"

    # 위험 등급 임계값 (연율화 변동성 기준)
    RISK_THRESHOLDS : dict = {
        "낮음"    : 0.10,
        "보통"    : 0.20,
        "높음"    : 0.30,
        "매우높음" : float("inf"),
    }


# ─────────────────────────────────────────────
# 예측 모델 설정 (2차 목표)
# ─────────────────────────────────────────────
class PredictConfig:
    MODEL_TYPE       : str   = "xgboost"   # xgboost | lstm | random_forest
    LOOKBACK_WINDOW  : int   = 20          # 입력 시퀀스 길이 (영업일)
    FORECAST_HORIZON : int   = 5           # 예측 기간 (영업일)
    TRAIN_RATIO      : float = 0.8
    MODEL_SAVE_DIR   : Path  = BASE_DIR / "predict" / "saved_models"


# ─────────────────────────────────────────────
# 로깅 설정
# ─────────────────────────────────────────────
class LogConfig:
    LOG_LEVEL    : str  = os.getenv("LOG_LEVEL", "INFO")
    LOG_DIR      : Path = BASE_DIR / "logs"
    LOG_FILE     : Path = BASE_DIR / "logs" / "app.log"
    LOG_FORMAT   : str  = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    DATE_FORMAT  : str  = "%Y-%m-%d %H:%M:%S"
    MAX_BYTES    : int  = 5 * 1024 * 1024   # 5 MB
    BACKUP_COUNT : int  = 3


# ─────────────────────────────────────────────
# 환경 구분
# ─────────────────────────────────────────────
ENV   : str  = os.getenv("APP_ENV", "development")
DEBUG : bool = ENV == "development"
