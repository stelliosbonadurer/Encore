"""Evaluation-only cache of successful MusicBrainz reads.

On and off runs of one ablation then see the same MusicBrainz data, and an outage cannot
spoil a read that already worked. Failures are never saved. The application itself never
uses this; only the evaluation runner passes it to ``ApiClient``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import requests

from encore.api_client import MB_API


class MusicBrainzReadCache:
    """Stand-in for ``requests.request`` that keeps successful MusicBrainz GETs."""

    def __init__(
        self, directory: Path, request: Callable[..., Any] = requests.request
    ) -> None:
        self._directory = directory
        self._request = request
        self.hits = 0
        self.misses = 0

    def __call__(self, method: str, url: str, **kwargs: Any) -> Any:
        if method != "GET" or not url.startswith(MB_API):
            return self._request(method, url, **kwargs)
        # Only what identifies the read; headers never enter the key or the file.
        key = json.dumps([url, sorted((kwargs.get("params") or {}).items())])
        path = self._directory / f"{hashlib.sha256(key.encode()).hexdigest()}.json"
        if path.exists():
            self.hits += 1
            response = requests.Response()
            response.status_code = 200
            response._content = path.read_bytes()
            response.encoding = "utf-8"
            return response
        self.misses += 1
        response = self._request(method, url, **kwargs)
        if response.status_code == 200:
            try:
                body = json.dumps(response.json(), ensure_ascii=False)
            except ValueError:
                return response
            self._directory.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(body, encoding="utf-8")
            temporary.replace(path)
        return response
