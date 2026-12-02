"""Shared-secret authentication helpers for the TSE server.

Kept separate from `server.py` so the token logic can be unit-tested without
importing torch, the model adapter, or aiohttp's application stack.
"""
import hmac
import logging
import re


class RedactTokenFilter(logging.Filter):
    """Keep ?token=... out of aiohttp access logs."""

    _token_re = re.compile(r"(token=)[^&\s\"]+")

    def filter(self, record):
        try:
            msg = record.getMessage()
        except Exception:
            return True
        if "token=" in msg:
            record.msg = self._token_re.sub(r"\1***", msg)
            record.args = ()
        return True


def _expected_token(args) -> str:
    """Token configured on the CLI, or an empty string when auth is disabled."""
    return str(getattr(args, "token", "") or "")


def _token_match(supplied, expected: str) -> bool:
    # Encode so tokens containing non-ASCII characters are handled safely.
    return hmac.compare_digest(str(supplied).encode("utf-8"), expected.encode("utf-8"))


def _ws_token_ok(request, args) -> bool:
    expected = _expected_token(args)
    if not expected:
        return True
    supplied = request.query.get("token", "")
    return _token_match(supplied, expected)


def _enroll_token_ok(request, args) -> bool:
    expected = _expected_token(args)
    if not expected:
        return True
    auth = request.headers.get("Authorization", "")
    supplied = auth[7:].strip() if auth[:7].lower() == "bearer " else ""
    if not supplied:
        supplied = request.headers.get("X-TSE-Token", "").strip()
    return _token_match(supplied, expected)
