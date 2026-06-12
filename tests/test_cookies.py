import json

from deepseek4free.cookies import (
    CallableCookieProvider,
    EnvCookieProvider,
    FileCookieProvider,
    StaticCookieProvider,
    resolve_cookie_provider,
)


def test_static_provider():
    p = StaticCookieProvider({"cf_clearance": "abc"})
    assert p.get_cookies() == {"cf_clearance": "abc"}
    assert p.refresh() is False  # core never spawns a browser


def test_callable_provider_caches_and_refreshes():
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        return {"cf_clearance": str(calls["n"])}

    p = CallableCookieProvider(fn)
    assert p.get_cookies() == {"cf_clearance": "1"}
    assert p.get_cookies() == {"cf_clearance": "1"}  # cached
    assert p.refresh() is True
    assert p.get_cookies() == {"cf_clearance": "2"}


def test_env_provider_bare_and_envelope(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_COOKIES", json.dumps({"cf_clearance": "x"}))
    assert EnvCookieProvider().get_cookies() == {"cf_clearance": "x"}

    monkeypatch.setenv("DEEPSEEK_COOKIES", json.dumps({"cookies": {"cf_clearance": "y"}}))
    assert EnvCookieProvider().get_cookies() == {"cf_clearance": "y"}


def test_file_provider(tmp_path):
    f = tmp_path / "cookies.json"
    f.write_text(json.dumps({"cookies": {"cf_clearance": "z"}, "user_agent": "UA"}))
    assert FileCookieProvider(f).get_cookies() == {"cf_clearance": "z"}


def test_resolve_coerces_types():
    assert isinstance(resolve_cookie_provider({"a": "b"}), StaticCookieProvider)
    assert isinstance(resolve_cookie_provider(lambda: {}), CallableCookieProvider)
    assert resolve_cookie_provider({"a": "b"}).get_cookies() == {"a": "b"}


def test_resolve_default_is_empty(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_COOKIES", raising=False)
    monkeypatch.delenv("DEEPSEEK_COOKIES_FILE", raising=False)
    assert resolve_cookie_provider(None).get_cookies() == {}
