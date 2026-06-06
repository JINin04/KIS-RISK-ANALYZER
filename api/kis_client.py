"""
api/kis_client.py
한국투자증권 Open API - REST 요청 공통 래퍼
모든 API 호출은 이 클라이언트를 통해 이루어집니다.
"""

import time
import logging
import httpx
from typing import Any
from config.settings import KISConfig, APIConfig
from api.kis_auth import auth

logger = logging.getLogger("api")


class KISClient:
    """
    KIS Open API HTTP 클라이언트

    사용 예:
        client = KISClient()
        data = client.get("/uapi/domestic-stock/v1/quotations/inquire-price",
                          tr_id="FHKST01010100",
                          params={"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": "005930"})
    """

    def __init__(self):
        self._base_url = KISConfig.base_url()

    # ─────────────────────────────────────────────
    # 퍼블릭 메서드
    # ─────────────────────────────────────────────

    def get(
        self,
        path: str,
        tr_id: str,
        params: dict | None = None,
        extra_headers: dict | None = None,
    ) -> dict:
        """
        GET 요청

        Args:
            path          : API 경로 (예: "/uapi/domestic-stock/v1/...")
            tr_id         : KIS TR ID
            params        : 쿼리 파라미터
            extra_headers : 추가 헤더 (선택)

        Returns:
            dict: API 응답 JSON

        Raises:
            RuntimeError: API 오류 또는 네트워크 오류 시
        """
        headers = auth.get_headers(tr_id, extra_headers)
        url = f"{self._base_url}{path}"

        return self._request_with_retry("GET", url, headers=headers, params=params)

    def post(
        self,
        path: str,
        tr_id: str,
        body: dict | None = None,
        extra_headers: dict | None = None,
    ) -> dict:
        """
        POST 요청

        Args:
            path          : API 경로
            tr_id         : KIS TR ID
            body          : 요청 바디
            extra_headers : 추가 헤더 (선택)

        Returns:
            dict: API 응답 JSON

        Raises:
            RuntimeError: API 오류 또는 네트워크 오류 시
        """
        headers = auth.get_headers(tr_id, extra_headers)
        url = f"{self._base_url}{path}"

        return self._request_with_retry("POST", url, headers=headers, json=body)

    # ─────────────────────────────────────────────
    # 프라이빗 메서드
    # ─────────────────────────────────────────────

    def _request_with_retry(
        self,
        method: str,
        url: str,
        **kwargs: Any,
    ) -> dict:
        """
        재시도 로직이 포함된 HTTP 요청 실행.

        - APIConfig.RETRY_COUNT 횟수만큼 재시도
        - 호출 간격 APIConfig.RATE_LIMIT_DELAY 초 유지
        """
        last_error: Exception | None = None

        for attempt in range(1, APIConfig.RETRY_COUNT + 1):
            try:
                # Rate limit 준수
                time.sleep(APIConfig.RATE_LIMIT_DELAY)

                logger.debug("[%s] %s (시도 %d/%d)",
                             method, url, attempt, APIConfig.RETRY_COUNT)

                with httpx.Client(timeout=APIConfig.TIMEOUT) as client:
                    response = client.request(method, url, **kwargs)

                return self._handle_response(response)

            except httpx.HTTPStatusError as e:
                last_error = e
                status = e.response.status_code

                # 401 → 토큰 만료, 헤더 갱신 후 재시도
                if status == 401:
                    logger.warning("토큰 만료 감지, 재발급 후 재시도...")
                    # headers 키가 있으면 갱신
                    if "headers" in kwargs:
                        tr_id = kwargs["headers"].get("tr_id", "")
                        kwargs["headers"] = auth.get_headers(tr_id)
                    continue

                # 429 → Rate limit 초과, 대기 후 재시도
                if status == 429:
                    wait = APIConfig.RETRY_DELAY * attempt
                    logger.warning("Rate limit 초과, %.1f초 대기 후 재시도...", wait)
                    time.sleep(wait)
                    continue

                # 그 외 HTTP 오류는 즉시 중단
                logger.error("HTTP 오류 %d: %s", status, e.response.text)
                raise RuntimeError(f"KIS API 오류 (HTTP {status}): {e.response.text}") from e

            except httpx.RequestError as e:
                last_error = e
                logger.warning("네트워크 오류 (시도 %d/%d): %s",
                               attempt, APIConfig.RETRY_COUNT, e)
                time.sleep(APIConfig.RETRY_DELAY * attempt)

        raise RuntimeError(
            f"KIS API 요청 실패 ({APIConfig.RETRY_COUNT}회 재시도 초과): {last_error}"
        )

    def _handle_response(self, response: httpx.Response) -> dict:
        """
        API 응답 파싱 및 KIS 비즈니스 오류 처리.

        KIS API는 HTTP 200이어도 rt_cd != "0" 이면 오류.
        """
        response.raise_for_status()
        data: dict = response.json()

        rt_cd  = data.get("rt_cd",  "")
        msg_cd = data.get("msg_cd", "")
        msg1   = data.get("msg1",   "")

        if rt_cd != "0":
            logger.error("KIS 비즈니스 오류 [%s] %s", msg_cd, msg1)
            raise RuntimeError(f"KIS API 비즈니스 오류 [{msg_cd}]: {msg1}")

        logger.debug("응답 성공 [%s] %s", msg_cd, msg1)
        return data


# ─────────────────────────────────────────────
# 싱글턴 인스턴스 (프로젝트 전역 공유)
# ─────────────────────────────────────────────
client = KISClient()