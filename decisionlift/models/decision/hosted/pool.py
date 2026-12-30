"""An opt-in HTTPS transport for repeated calls to one reviewed provider."""

from __future__ import annotations

from threading import Lock


class PooledHttp:
    """Reuse direct TLS connections across workers without following redirects.

    Only TCP/TLS connection setup can be retried here. Once the HTTP request
    is in flight, the campaign ledger owns every timeout, response and retry.
    The transport interface avoids cookies, environment proxies and hooks.
    """

    def __init__(self, *, ipv4=False, timeout=60):
        import httpx

        if type(ipv4) is not bool:
            raise TypeError("ipv4 must be a boolean")
        self._http = httpx.HTTPTransport(
            trust_env=False,
            local_address="0.0.0.0" if ipv4 else None,
            retries=2,
        )
        self._timeout = httpx.Timeout(timeout).as_dict()
        self._lock = Lock()
        self._origin = None

    def request(self, method, url, headers, body=None):
        import httpx

        target = httpx.URL(url)
        if target.scheme != "https" or not target.host or target.userinfo or target.fragment:
            raise ValueError("Hosted credentials require a direct HTTPS endpoint")
        origin = target.host, target.port
        with self._lock:
            if self._origin is None:
                self._origin = origin
            elif origin != self._origin:
                raise ValueError("A connection pool must belong to one provider origin")
        request = httpx.Request(method, target, headers=headers, content=body,
                                extensions={"timeout": dict(self._timeout)})
        response = self._http.handle_request(request)
        try:
            return response.status_code, dict(response.headers), response.read()
        finally:
            response.close()

    def close(self):
        self._http.close()
