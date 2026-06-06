"""
api/kis_auth.py
한국투자증권 Open API - OAuth 2.0 액세스 토큰 발급 및 관리
"""

import logging
import httpx
from datetime import datetime, timedelta
from config.settings import KISConfig, APIConfig

logger = logging.getLogger("api")


class KISAuth:
    """
    KIS Open API 토큰 발급 및 자동 갱신 관리 클래스

    사용 예:
        auth = KISAuth()
        token = auth.get_token()
    """

    def __init__(self):
        self._access_token: str = ""
        self._token_expired_at: datetime = datetime.min
        self._headers_cache: dict = {}

    # ─────────────────────────────────────────────
    # 퍼블릭 메서드
    # ─────────────────────────────────────────────

    def get_token(self) -> str:
        """
        유효한 액세스 토큰 반환.
        만료됐거나 없으면 자동으로 재발급.
        """
        if self._is_token_valid():
            logger.debug("기존 토큰 재사용 (만료까지 %.0f분 남음)",
                         (self._token_expired_at - datetime.now()).seconds / 60)
            return self._access_token

        return self._issue_token()

    def get_headers(self, tr_id: str, extra: dict | None = None) -> dict:
        """
        API 요청에 필요한 공통 헤더 반환.

        Args:
            tr_id : KIS API TR ID (예: "VTTC8434R")
            extra : 추가 헤더 (선택)

        Returns:
            dict: 요청 헤더
        """
        headers = {
            "content-type"  : "application/json; charset=utf-8",
            "authorization" : f"Bearer {self.get_token()}",
            "appkey"        : KISConfig.APP_KEY,
            "appsecret"     : KISConfig.APP_SECRET,
            "tr_id"         : tr_id,
            "custtype"      : "P",   # P: 개인, B: 법인
        }
        if extra:
            headers.update(extra)
        return headers

    def revoke_token(self) -> bool:
        """
        액세스 토큰 폐기 (앱 종료 시 호출 권장).

        Returns:
            bool: 폐기 성공 여부
        """
        if not self._access_token:
            logger.warning("폐기할 토큰이 없습니다.")
            return False

        url = f"{KISConfig.base_url()}/oauth2/revokeP"
        payload = {
            "appkey"      : KISConfig.APP_KEY,
            "appsecret"   : KISConfig.APP_SECRET,
            "token"       : self._access_token,
        }

        try:
            with httpx.Client(timeout=APIConfig.TIMEOUT) as client:
                response = client.post(url, json=payload)
                response.raise_for_status()

            self._clear_token()
            logger.info("토큰 폐기 완료")
            return True

        except httpx.HTTPStatusError as e:
            logger.error("토큰 폐기 실패 (HTTP %d): %s", e.response.status_code, e)
            return False
        except httpx.RequestError as e:
            logger.error("토큰 폐기 중 네트워크 오류: %s", e)
            return False

    # ─────────────────────────────────────────────
    # 프라이빗 메서드
    # ─────────────────────────────────────────────

    def _is_token_valid(self) -> bool:
        """토큰이 존재하고 만료 5분 전까지 유효한지 확인"""
        if not self._access_token:
            return False
        return datetime.now() < self._token_expired_at - timedelta(minutes=5)

    def _issue_token(self) -> str:
        """
        KIS API 서버에 액세스 토큰 발급 요청.

        Returns:
            str: 발급된 액세스 토큰

        Raises:
            RuntimeError: 토큰 발급 실패 시
        """
        url = f"{KISConfig.base_url()}/oauth2/tokenP"
        payload = {
            "grant_type" : "client_credentials",
            "appkey"     : KISConfig.APP_KEY,
            "appsecret"  : KISConfig.APP_SECRET,
        }

        logger.info("액세스 토큰 발급 요청 중... (모의: %s)", not KISConfig.IS_REAL)

        try:
            with httpx.Client(timeout=APIConfig.TIMEOUT) as client:
                response = client.post(url, json=payload)
                response.raise_for_status()

            data = response.json()
            self._save_token(data)

            logger.info("토큰 발급 성공 (만료: %s)",
                        self._token_expired_at.strftime("%Y-%m-%d %H:%M:%S"))
            return self._access_token

        except httpx.HTTPStatusError as e:
            logger.error("토큰 발급 실패 (HTTP %d): %s", e.response.status_code, e.response.text)
            raise RuntimeError(f"KIS 토큰 발급 실패: HTTP {e.response.status_code}") from e

        except httpx.RequestError as e:
            logger.error("토큰 발급 중 네트워크 오류: %s", e)
            raise RuntimeError(f"KIS 토큰 발급 중 네트워크 오류: {e}") from e

    def _save_token(self, data: dict) -> None:
        """
        발급받은 토큰 데이터 저장.

        KIS API 응답 예:
            {
                "access_token": "eyJ...",
                "token_type": "Bearer",
                "expires_in": 86400
            }
        """
        self._access_token = data.get("access_token", "")
        expires_in = int(data.get("expires_in", 86400))  # 기본 24시간
        self._token_expired_at = datetime.now() + timedelta(seconds=expires_in)

        if not self._access_token:
            raise RuntimeError("발급된 토큰이 비어 있습니다. 응답 데이터를 확인하세요.")

    def _clear_token(self) -> None:
        """토큰 초기화"""
        self._access_token = ""
        self._token_expired_at = datetime.min
        self._headers_cache = {}

    # ─────────────────────────────────────────────
    # 디버그용
    # ─────────────────────────────────────────────

    def token_info(self) -> dict:
        """현재 토큰 상태 반환 (디버그용)"""
        return {
            "has_token"  : bool(self._access_token),
            "is_valid"   : self._is_token_valid(),
            "expired_at" : self._token_expired_at.strftime("%Y-%m-%d %H:%M:%S")
                           if self._access_token else "없음",
            "mode"       : "실전" if KISConfig.IS_REAL else "모의",
        }


# ─────────────────────────────────────────────
# 싱글턴 인스턴스 (프로젝트 전역 공유)
# ─────────────────────────────────────────────
auth = KISAuth()