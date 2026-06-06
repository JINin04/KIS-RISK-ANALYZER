"""
data/cache.py
API 호출 결과 캐싱 (인메모리 + 파일 캐시)
불필요한 API 재호출을 방지합니다.
"""

import logging
import pickle
import hashlib
from pathlib import Path
from datetime import datetime, timedelta
from typing import Any
import pandas as pd
from config.settings import DataConfig

logger = logging.getLogger("data")

# 파일 캐시 저장 경로
CACHE_DIR = DataConfig.DB_PATH.parent / "cache"


class Cache:
    """
    인메모리 + 파일 기반 캐시 클래스

    사용 예:
        from data.cache import cache

        # 저장
        cache.set("005930_daily", df)

        # 조회
        df = cache.get("005930_daily")

        # 삭제
        cache.delete("005930_daily")

        # 전체 초기화
        cache.clear()
    """

    def __init__(
        self,
        expire_seconds: int = DataConfig.CACHE_EXPIRE_SECONDS,
        use_file_cache: bool = True,
    ):
        self._store: dict[str, dict] = {}       # 인메모리 캐시
        self._expire_seconds = expire_seconds
        self._use_file_cache = use_file_cache

        if use_file_cache:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            logger.debug("파일 캐시 디렉토리: %s", CACHE_DIR)

    # ─────────────────────────────────────────────
    # 기본 캐시 조작
    # ─────────────────────────────────────────────

    def get(self, key: str) -> Any | None:
        """
        캐시에서 값 조회.
        인메모리 → 파일 캐시 순서로 탐색.

        Args:
            key: 캐시 키

        Returns:
            캐시된 값 또는 None (미존재/만료 시)
        """
        # 1. 인메모리 캐시 탐색
        result = self._get_from_memory(key)
        if result is not None:
            logger.debug("[캐시 HIT] 인메모리: %s", key)
            return result

        # 2. 파일 캐시 탐색
        if self._use_file_cache:
            result = self._get_from_file(key)
            if result is not None:
                # 파일 캐시 → 인메모리에도 저장
                self._set_to_memory(key, result)
                logger.debug("[캐시 HIT] 파일: %s", key)
                return result

        logger.debug("[캐시 MISS] %s", key)
        return None

    def set(self, key: str, value: Any) -> None:
        """
        캐시에 값 저장 (인메모리 + 파일).

        Args:
            key   : 캐시 키
            value : 저장할 값
        """
        self._set_to_memory(key, value)

        if self._use_file_cache:
            self._set_to_file(key, value)

        logger.debug("[캐시 SET] %s", key)

    def delete(self, key: str) -> None:
        """캐시에서 특정 키 삭제"""
        # 인메모리 삭제
        self._store.pop(key, None)

        # 파일 삭제
        if self._use_file_cache:
            path = self._file_path(key)
            if path.exists():
                path.unlink()

        logger.debug("[캐시 DELETE] %s", key)

    def clear(self) -> None:
        """전체 캐시 초기화"""
        self._store.clear()

        if self._use_file_cache:
            for path in CACHE_DIR.glob("*.pkl"):
                path.unlink()

        logger.info("캐시 전체 초기화 완료")

    def exists(self, key: str) -> bool:
        """캐시 키 존재 여부 확인"""
        return self.get(key) is not None

    # ─────────────────────────────────────────────
    # DataFrame 전용 캐시 (종목 데이터)
    # ─────────────────────────────────────────────

    def get_price(
        self,
        ticker: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame | None:
        """
        종목 가격 데이터 캐시 조회.

        Args:
            ticker     : 종목코드
            start_date : 시작일
            end_date   : 종료일

        Returns:
            캐시된 DataFrame 또는 None
        """
        key = self._price_key(ticker, start_date, end_date)
        return self.get(key)

    def set_price(
        self,
        ticker: str,
        df: pd.DataFrame,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> None:
        """
        종목 가격 데이터 캐시 저장.

        Args:
            ticker     : 종목코드
            df         : 저장할 DataFrame
            start_date : 시작일
            end_date   : 종료일
        """
        key = self._price_key(ticker, start_date, end_date)
        self.set(key, df)

    # ─────────────────────────────────────────────
    # 캐시 상태
    # ─────────────────────────────────────────────

    def info(self) -> dict:
        """캐시 상태 정보 반환"""
        memory_keys   = list(self._store.keys())
        file_count    = len(list(CACHE_DIR.glob("*.pkl"))) if self._use_file_cache else 0

        return {
            "메모리_캐시_수"  : len(memory_keys),
            "파일_캐시_수"   : file_count,
            "만료_시간(초)"  : self._expire_seconds,
            "파일_캐시_경로" : str(CACHE_DIR),
        }

    # ─────────────────────────────────────────────
    # 내부 메서드
    # ─────────────────────────────────────────────

    def _get_from_memory(self, key: str) -> Any | None:
        """인메모리 캐시 조회 (만료 검사 포함)"""
        entry = self._store.get(key)
        if entry is None:
            return None

        if datetime.now() > entry["expired_at"]:
            del self._store[key]
            logger.debug("[캐시 만료] 인메모리: %s", key)
            return None

        return entry["value"]

    def _set_to_memory(self, key: str, value: Any) -> None:
        """인메모리 캐시 저장"""
        self._store[key] = {
            "value"      : value,
            "created_at" : datetime.now(),
            "expired_at" : datetime.now() + timedelta(seconds=self._expire_seconds),
        }

    def _get_from_file(self, key: str) -> Any | None:
        """파일 캐시 조회 (만료 검사 포함)"""
        path = self._file_path(key)
        if not path.exists():
            return None

        try:
            with open(path, "rb") as f:
                entry = pickle.load(f)

            if datetime.now() > entry["expired_at"]:
                path.unlink()
                logger.debug("[캐시 만료] 파일: %s", key)
                return None

            return entry["value"]

        except Exception as e:
            logger.warning("파일 캐시 읽기 실패 (%s): %s", key, e)
            return None

    def _set_to_file(self, key: str, value: Any) -> None:
        """파일 캐시 저장"""
        path = self._file_path(key)
        try:
            entry = {
                "value"      : value,
                "created_at" : datetime.now(),
                "expired_at" : datetime.now() + timedelta(seconds=self._expire_seconds),
            }
            with open(path, "wb") as f:
                pickle.dump(entry, f)

        except Exception as e:
            logger.warning("파일 캐시 저장 실패 (%s): %s", key, e)

    def _file_path(self, key: str) -> Path:
        """캐시 키 → 파일 경로 변환 (해시 사용)"""
        hashed = hashlib.md5(key.encode()).hexdigest()
        return CACHE_DIR / f"{hashed}.pkl"

    @staticmethod
    def _price_key(
        ticker: str,
        start_date: str | None,
        end_date: str | None,
    ) -> str:
        """종목 가격 캐시 키 생성"""
        return f"price_{ticker}_{start_date or 'none'}_{end_date or 'none'}"


# ─────────────────────────────────────────────
# 싱글턴 인스턴스
# ─────────────────────────────────────────────
cache = Cache()