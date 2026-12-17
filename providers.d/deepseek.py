"""DeepSeek Search provider for Web Search Plus, routed through office apigate.

The adapter posts to apigate's /v1/tools/search passthrough, which forwards the
body to DeepSeek's native Search API. Source results only: no model call, no
answer text. The gate key already configured for Hermes' office provider is
reused, so the official DeepSeek key never leaves apigate.
"""

from __future__ import annotations

import json
import socket
from collections.abc import Mapping
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from wsp_sdk import (
    ProviderConfigError,
    ProviderRequestError,
    ProviderSpec,
    register_provider,
    search_result,
    source_result,
)

_DEFAULT_BASE_URL = "https://office.byonce.net"
_MAX_RESPONSE_BYTES = 4 * 1024 * 1024
_MAX_QUERY_CHARS = 128
_TRANSIENT_STATUS = {408, 429, 500, 502, 503, 504}


class _NoRedirectHandler(HTTPRedirectHandler):
    """Keep the gate key on the configured apigate origin."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_OPENER = build_opener(_NoRedirectHandler())


def _section(config: Mapping[str, Any]) -> Mapping[str, Any]:
    section = config.get("deepseek", {})
    return section if isinstance(section, Mapping) else {}


def _base_url(config: Mapping[str, Any]) -> str:
    raw = _section(config).get("base_url", _DEFAULT_BASE_URL)
    value = str(raw or _DEFAULT_BASE_URL).rstrip("/")
    if not value.startswith("https://"):
        raise ProviderConfigError("deepseek_base_url_must_be_https")
    return value


def _timeout(config: Mapping[str, Any]) -> int:
    raw = _section(config).get("timeout", 30)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ProviderConfigError("deepseek_timeout_invalid") from None
    if not 1 <= value <= 120:
        raise ProviderConfigError("deepseek_timeout_invalid")
    return value


def _request(payload: dict[str, Any], key: str, base_url: str, timeout: int) -> dict[str, Any]:
    request = Request(
        f"{base_url}/v1/tools/search",
        data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            body = response.read(_MAX_RESPONSE_BYTES + 1)
    except HTTPError as error:
        raise ProviderRequestError(
            f"deepseek_http_{error.code}", transient=error.code in _TRANSIENT_STATUS
        ) from None
    except (URLError, socket.timeout, TimeoutError):
        raise ProviderRequestError("deepseek_unreachable", transient=True) from None
    if len(body) > _MAX_RESPONSE_BYTES:
        raise ProviderRequestError("deepseek_response_too_large", transient=False)
    try:
        parsed = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise ProviderRequestError("deepseek_invalid_json", transient=True) from None
    if not isinstance(parsed, Mapping):
        raise ProviderRequestError("deepseek_invalid_response", transient=True)
    return dict(parsed)


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def execute_search(search_module, prov, args, key, config, routing_info):
    query = _text(getattr(args, "query", ""))
    if not query:
        return search_result(prov, query, [], metadata={"deepseek": "empty query"})
    if len(query) > _MAX_QUERY_CHARS:
        query = query[:_MAX_QUERY_CHARS]
    try:
        count = int(getattr(args, "max_results", None) or getattr(args, "count", 5) or 5)
    except (TypeError, ValueError):
        count = 5
    count = max(1, min(50, count))

    payload = _request(
        {"query": query, "count": count}, key.strip(), _base_url(config), _timeout(config)
    )
    raw_results = payload.get("results")
    if not isinstance(raw_results, list):
        raise ProviderRequestError("deepseek_invalid_response", transient=True)

    projected = []
    for item in raw_results[:count]:
        if not isinstance(item, Mapping):
            continue
        url = _text(item.get("url"))
        if not url.startswith(("https://", "http://")):
            continue
        fields: dict[str, Any] = {
            "title": _text(item.get("title")),
            "snippet": _text(item.get("summary")) or _text(item.get("snippet")),
        }
        date = _text(item.get("date"))
        if date:
            fields["date"] = date
        icon = _text(item.get("site_icon"))
        if icon.startswith(("https://", "http://")):
            fields["favicon"] = icon
        projected.append(source_result(url, **fields))

    return search_result(
        prov,
        query,
        projected,
        metadata={"endpoint": "apigate /v1/tools/search", "returned": len(projected)},
    )


PROVIDER = register_provider(
    ProviderSpec(
        id="deepseek",
        kind="search",
        env_var="HERMES_CUSTOM_OFFICE_BYONCE_NET_9000_API_KEY",
        display_name="DeepSeek Search (office apigate)",
        description="DeepSeek's native search engine through the office apigate passthrough; ranked source results with site, date and authority signals.",
        config_section="deepseek",
        capability_labels=("search", "authority"),
        upstream_capabilities=("search", "site-filter", "language-filter", "date-filter"),
        auto_allowed_by_default=True,
        recommended=False,
        free_tier="Billed per successful request by DeepSeek; free until 2026-11-01",
        signup_url="https://api-docs.deepseek.com/guides/search/",
        execute_search=execute_search,
    )
)
