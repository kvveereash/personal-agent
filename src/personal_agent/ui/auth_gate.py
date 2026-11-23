"""G3.1: Streamlit's sign-in, in front of a page (docs/g3-authentication.md).

`require_user(settings)` is called first thing on every page run:
- sign-in off (the default): returns None, and the page works exactly as it does today;
- sign-in on: reads the verified claims Streamlit got from the identity provider (`st.user`), checks them
  (auth.identify), ties this tab's state to that person (auth.bind_session) and returns the AuthUser. Anyone not signed
  in, or whose sign-in is refused or expired, sees only the sign-in view: the page stops before any protected view,
  worker or storage is created.

Nothing here reads an identity from the browser: no query parameter, form field, header or session-state value is
ever used to decide who someone is.
"""

from __future__ import annotations

import importlib.util

import streamlit as st

from personal_agent.auth import AuthError, AuthSettings, AuthUser, bind_session, identify

REQUIRED_AUTH_SECRETS = ("redirect_uri", "cookie_secret")
REQUIRED_PROVIDER_SECRETS = ("client_id", "client_secret", "server_metadata_url")
# Sign-in problems that come from a signed-in identity we won't accept: the person is signed out at the provider's
# cookie level (st.logout) so they can sign in again cleanly.
SIGN_OUT_CODES = {"expired", "issued_in_future", "issuer_not_allowed", "missing_claims", "no_issue_time",
                  "email_not_verified"}


class SignInRequired(Exception):
    """The page was stopped for sign-in where st.stop() can't stop it (outside a Streamlit script run, e.g. the page
    module imported directly): nothing protected may run, so this is raised instead of carrying on."""


def _stop() -> None:
    """st.stop(), and never carry on: st.stop() only stops inside a script run and simply returns anywhere else."""
    st.stop()
    raise SignInRequired("sign-in is required, and the page could not be stopped")


def readiness_problems(secrets=None) -> list[str]:
    """What must be in place before sign-in can be turned on: Authlib (streamlit[auth]) and the [auth] secrets. Names
    only, never values."""
    problems = []
    if importlib.util.find_spec("authlib") is None:
        problems.append("Authlib is not installed (pip install streamlit[auth]; needs approval)")
    try:
        auth = (secrets if secrets is not None else st.secrets).get("auth")
    except Exception:  # no secrets file at all
        auth = None
    if not auth:
        problems.append("the [auth] secrets section is missing")
        return problems
    for key in REQUIRED_AUTH_SECRETS:
        if not auth.get(key):
            problems.append(f"[auth] {key} is missing")
    providers = [auth] + [v for v in auth.values() if hasattr(v, "get")]
    if not any(all(p.get(k) for k in REQUIRED_PROVIDER_SECRETS) for p in providers):
        problems.append("no provider with client_id, client_secret and server_metadata_url in [auth]")
    return problems


def read_claims() -> dict:
    """The claims Streamlit verified with the identity provider. Only this function touches st.user."""
    user = st.user
    if not getattr(user, "is_logged_in", False):
        return {"is_logged_in": False}
    return user.to_dict()


def sign_out() -> None:
    bind_session(st.session_state, None)  # drop everything of this person from the tab first
    st.logout()


def sign_in_view(title: str, message: str = "") -> None:
    st.title(title)
    st.write("Sign in to use your own private assistant: your chats, memories, notes and tasks are yours alone.")
    if message:
        st.info(message)
    st.button("Sign in", key="auth_sign_in", icon=":material/login:", on_click=st.login)


def require_user(settings: AuthSettings, title: str = "Personal Agent") -> AuthUser | None:
    """None when sign-in is off. Otherwise the verified AuthUser, or the sign-in view and st.stop()."""
    if not settings.enabled:
        return None
    problems = readiness_problems()
    if problems:
        bind_session(st.session_state, None)
        st.error("Sign-in is turned on but not configured, so the app is stopped: " + "; ".join(problems) + ".")
        _stop()
    claims = read_claims()
    try:
        user = identify(claims, settings)
    except AuthError as exc:
        bind_session(st.session_state, None)
        if claims.get("is_logged_in") and exc.code in SIGN_OUT_CODES:
            if exc.code == "expired":
                st.logout()  # Streamlit's 30-day cookie outlives our session: end it now
            sign_in_view(title, str(exc))
            st.button("Sign out", key="auth_sign_out_refused", on_click=sign_out)
        else:
            sign_in_view(title)
        _stop()
    bind_session(st.session_state, user)
    return user


ENDED = "This sign-in ended when the account was deleted. Sign in again to start afresh."
UNCHECKED = "Your sign-in can't be checked right now, so the app is stopped. Please try again shortly."


def refuse_if_ended(user: AuthUser, ended, title: str = "Personal Agent") -> None:
    """W8f: stop here when this person's session was ended by an account deletion (in this app or the API, on any
    server): `ended(user)` says so, from the shared database. When it can't be checked, the page stops too (fail
    closed). Nothing of the person stays in the tab either way."""
    try:
        gone = bool(ended(user))
    except Exception:
        bind_session(st.session_state, None)
        st.error(UNCHECKED)
        _stop()
    if gone:
        bind_session(st.session_state, None)
        st.logout()  # Streamlit's own identity cookie ends too
        sign_in_view(title, ENDED)
        _stop()


def account_panel(user: AuthUser) -> None:
    """Who is signed in, and the sign-out button: for a page's settings panel."""
    st.caption(f"Signed in as {user.display_name}" + (f" ({user.email})" if user.email and user.email !=
                                                       user.display_name else ""))
    st.button("Sign out", key="auth_sign_out", icon=":material/logout:", on_click=sign_out)
