"""Validation of the `proxy_auth_*` settings and the startup check for proxy sign-in."""

import pytest
from pydantic import ValidationError

from invokeai.app.api.proxy_identity import ProxyAuthConfigError, check_proxy_auth_config
from invokeai.app.services.config.config_default import InvokeAIAppConfig


def test_defaults_leave_proxy_sign_in_disabled():
    cfg = InvokeAIAppConfig()
    assert cfg.proxy_auth_user_header is None
    assert cfg.proxy_auth_email_header is None
    assert cfg.proxy_auth_name_header is None
    assert cfg.proxy_auth_trusted_networks == []
    assert cfg.proxy_auth_auto_create is True
    assert cfg.proxy_auth_logout_url is None


def test_valid_values_are_accepted_and_headers_lowercased():
    cfg = InvokeAIAppConfig(
        proxy_auth_user_header="Remote-User",
        proxy_auth_email_header="X-Auth-Email",
        proxy_auth_name_header="Remote-Name",
        proxy_auth_trusted_networks=["10.0.0.5", "172.18.0.0/16", "fd00::/8", "::1"],
        proxy_auth_logout_url="https://auth.example.org/logout?rd=/",
    )
    assert cfg.proxy_auth_user_header == "remote-user"
    assert cfg.proxy_auth_email_header == "x-auth-email"
    assert cfg.proxy_auth_trusted_networks == ["10.0.0.5", "172.18.0.0/16", "fd00::/8", "::1"]


@pytest.mark.parametrize(
    "name",
    [
        "Authorization",
        "cookie",
        "Host",
        "x-forwarded-for",
        "X-Forwarded-Proto",
        "x-forwarded-host",
        "x-forwarded-port",
        "x-forwarded-prefix",
        "x-forwarded-server",
        "x-forwarded-ssl",
        "x-forwarded-scheme",
        "x-forwarded-uri",
        "x-forwarded-method",
        "X-Real-IP",
        "Sec-Fetch-Site",
        "Origin",
        "forwarded",
        "bad header",
        "bad:header",
        "ünï",
    ],
)
def test_reserved_or_invalid_header_names_are_refused(name):
    with pytest.raises(ValidationError):
        InvokeAIAppConfig(proxy_auth_user_header=name)


@pytest.mark.parametrize("name", ["X-Forwarded-User", "X-Forwarded-Email", "X-Forwarded-Preferred-Username"])
def test_oauth2_proxy_identity_headers_are_accepted(name):
    assert InvokeAIAppConfig(proxy_auth_user_header=name).proxy_auth_user_header == name.lower()


def test_user_and_email_header_may_be_the_same_header():
    cfg = InvokeAIAppConfig(
        proxy_auth_user_header="Tailscale-User-Login", proxy_auth_email_header="tailscale-user-login"
    )
    assert cfg.proxy_auth_user_header == cfg.proxy_auth_email_header == "tailscale-user-login"


def test_trusted_networks_default_is_a_plain_empty_list():
    field = InvokeAIAppConfig.model_fields["proxy_auth_trusted_networks"]
    assert field.default == [] and field.default_factory is None


@pytest.mark.parametrize(
    ("entry", "suggestion"),
    [("::ffff:10.0.0.5", "'10.0.0.5'"), ("::ffff:10.0.0.0/120", "'10.0.0.0/24'")],
)
def test_ipv4_mapped_networks_are_refused_naming_the_ipv4_form(entry, suggestion):
    with pytest.raises(ValidationError, match="IPv4") as error:
        InvokeAIAppConfig(proxy_auth_trusted_networks=[entry])
    assert suggestion in str(error.value)


def test_the_whole_mapped_range_is_refused_without_suggesting_a_slash_zero():
    with pytest.raises(ValidationError, match="would trust every address") as error:
        InvokeAIAppConfig(proxy_auth_trusted_networks=["::ffff:0:0/96"])
    assert "0.0.0.0/0" not in str(error.value)


@pytest.mark.parametrize("entry", ["*", "proxy.local", "0.0.0.0/0", "::/0", "10.0.0.0/33", ""])
def test_bad_trusted_networks_are_refused(entry):
    with pytest.raises(ValidationError):
        InvokeAIAppConfig(proxy_auth_trusted_networks=["10.0.0.5", entry])


@pytest.mark.parametrize(
    "url", ["ftp://x/logout", "javascript:alert(1)", "logout", "//evil.example/x", "https://", "/a\\b"]
)
def test_bad_logout_urls_are_refused(url):
    with pytest.raises(ValidationError):
        InvokeAIAppConfig(proxy_auth_logout_url=url)


@pytest.mark.parametrize("url", ["/oauth2/sign_out", "http://auth.local/logout", "https://auth.example.org/x?y=1"])
def test_good_logout_urls_are_accepted(url):
    assert InvokeAIAppConfig(proxy_auth_logout_url=url).proxy_auth_logout_url == url


def test_startup_check_passes_when_disabled_even_without_networks():
    check_proxy_auth_config(InvokeAIAppConfig(multiuser=False))


def test_startup_check_refuses_enabled_without_trusted_networks():
    with pytest.raises(ProxyAuthConfigError, match="proxy_auth_trusted_networks"):
        check_proxy_auth_config(InvokeAIAppConfig(proxy_auth_email_header="x-email"))


def test_startup_check_refuses_single_user_mode():
    cfg = InvokeAIAppConfig(proxy_auth_user_header="x-user", proxy_auth_trusted_networks=["10.0.0.5"], multiuser=False)
    with pytest.raises(ProxyAuthConfigError, match="multiuser"):
        check_proxy_auth_config(cfg)


def test_startup_check_logs_mode_once(caplog):
    cfg = InvokeAIAppConfig(proxy_auth_user_header="x-user", proxy_auth_trusted_networks=["10.0.0.5"], multiuser=True)
    with caplog.at_level("INFO", logger="InvokeAI"):
        check_proxy_auth_config(cfg)
    assert len(caplog.records) == 1
    assert "ID mode" in caplog.text and "x-user" in caplog.text and "10.0.0.5" in caplog.text
