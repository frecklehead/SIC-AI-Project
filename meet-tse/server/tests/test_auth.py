import logging
import types

import pytest
from aiohttp.test_utils import make_mocked_request

from auth import (
    RedactTokenFilter,
    _enroll_token_ok,
    _expected_token,
    _token_match,
    _ws_token_ok,
)

TOKEN = "correct horse battery staple"


def make_args(token=TOKEN):
    return types.SimpleNamespace(token=token)


def ws_request(query=""):
    return make_mocked_request("GET", f"/ws{query}")


def enroll_request(headers):
    return make_mocked_request("POST", "/enroll", headers=headers)


def test_token_match_requires_an_exact_match():
    assert _token_match(TOKEN, TOKEN)
    assert not _token_match(TOKEN + "x", TOKEN)
    assert not _token_match("", TOKEN)
    assert not _token_match("nope", TOKEN)


def test_token_match_handles_non_ascii_tokens():
    token = "pässwörd-✓"
    assert _token_match(token, token)
    assert not _token_match(token + "✓", token)


def test_expected_token_treats_missing_or_empty_as_disabled():
    assert _expected_token(types.SimpleNamespace()) == ""
    assert _expected_token(make_args(None)) == ""
    assert _expected_token(make_args("")) == ""
    assert _expected_token(make_args(TOKEN)) == TOKEN


def test_websocket_token_checks_the_query_string():
    args = make_args()
    assert _ws_token_ok(ws_request(f"?token={TOKEN}"), args)
    assert not _ws_token_ok(ws_request("?token=nope"), args)
    assert not _ws_token_ok(ws_request(""), args)


def test_websocket_auth_is_disabled_without_a_configured_token():
    assert _ws_token_ok(ws_request(""), make_args(""))


def test_enrollment_accepts_bearer_or_x_header():
    args = make_args()
    assert _enroll_token_ok(enroll_request({"Authorization": f"Bearer {TOKEN}"}), args)
    assert _enroll_token_ok(enroll_request({"Authorization": f"bearer {TOKEN}"}), args)
    assert _enroll_token_ok(enroll_request({"X-TSE-Token": TOKEN}), args)


def test_enrollment_rejects_missing_or_wrong_credentials():
    args = make_args()
    assert not _enroll_token_ok(enroll_request({}), args)
    assert not _enroll_token_ok(enroll_request({"Authorization": "Bearer nope"}), args)
    assert not _enroll_token_ok(enroll_request({"X-TSE-Token": "nope"}), args)


def test_enrollment_does_not_fall_back_when_the_bearer_token_is_wrong():
    args = make_args()
    headers = {"Authorization": "Bearer nope", "X-TSE-Token": TOKEN}
    assert not _enroll_token_ok(enroll_request(headers), args)


def test_enrollment_auth_is_disabled_without_a_configured_token():
    assert _enroll_token_ok(enroll_request({}), make_args(""))


def make_record(msg, args=()):
    return logging.LogRecord("aiohttp.access", logging.INFO, __file__, 0, msg, args, None)


def test_access_log_filter_redacts_the_token():
    record = make_record("GET /ws?token=secret-value HTTP/1.1")
    RedactTokenFilter().filter(record)
    message = record.getMessage()
    assert "secret-value" not in message
    assert "token=***" in message


def test_access_log_filter_redacts_format_arguments():
    record = make_record("GET /ws?token=%s&x=1", ("secret-value",))
    RedactTokenFilter().filter(record)
    assert "secret-value" not in record.getMessage()
    assert "token=***&x=1" in record.getMessage()


def test_access_log_filter_leaves_other_lines_alone():
    record = make_record("GET /status HTTP/1.1")
    assert RedactTokenFilter().filter(record)
    assert record.getMessage() == "GET /status HTTP/1.1"


def test_access_log_filter_survives_bad_format_arguments():
    record = make_record("GET /ws?token=%d", ("not-a-number",))
    assert RedactTokenFilter().filter(record)
