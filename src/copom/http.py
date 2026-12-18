"""Cliente HTTP com novas tentativas para as APIs públicas."""

from __future__ import annotations

import time

import requests

from copom.config import HTTP_TIMEOUT, USER_AGENT

_session = requests.Session()
_session.headers["User-Agent"] = USER_AGENT


def get(url: str, params: dict | None = None, retries: int = 4) -> requests.Response:
    """GET com backoff exponencial; levanta erro após esgotar as tentativas."""
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = _session.get(url, params=params, timeout=HTTP_TIMEOUT)
            if resp.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
            resp.raise_for_status()
            return resp
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
            last_exc = exc
            time.sleep(2**attempt)
    raise RuntimeError(f"Falha ao acessar {url}: {last_exc}") from last_exc
