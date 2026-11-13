# G3.1: authentication for the existing Streamlit app

Date 2026-11-11. Committed to `main` on 2026-11-11.

| Status | |
|---|---|
| Implemented | `src/personal_agent/auth.py`, `src/personal_agent/ui/auth_gate.py`, the hosted app's sign-in gate |
| Tested offline | yes: 41 tests in `tests/test_auth.py` (synthetic identities, the real page through Streamlit's AppTest) |
| Tested against a real service | **no**: no identity provider is set up |
| Integrated | into the hosted app, **off by default** (`PA_AUTH_MODE` unset means exactly today's anonymous demo). Not in the private local app, which stays single-user on `127.0.0.1`. |
| Requires approval | installing Authlib (`streamlit[auth]`); creating an OIDC client at an identity provider; the `[auth]` secrets on Streamlit Community Cloud; turning it on |

## 1. The choice: Streamlit's built-in OIDC sign-in

- **What it is.** Streamlit 1.66.1 (already installed) has `st.login`, `st.user` and `st.logout`. They implement
  **OpenID Connect (OIDC)**, the standard "Sign in with Google/Microsoft/…" protocol. Streamlit does the redirect,
  the token exchange and the signature checks; we receive the verified claims.
- **Why it's the simplest safe option:**
  - We store no passwords and build no password system.
  - It's Streamlit's own feature, so there's no hosting change.
  - It works with any OIDC provider.
- **Recommended provider: Google.** Free, no new account type, and Streamlit's private-app viewers already sign in
  with Google. Alternatives:
  - **Microsoft Entra ID**, for work accounts.
  - **Auth0**, free tier, if email-and-password sign-up without Google is wanted. Auth0 stores the passwords, not us.
- **Facts that shaped the design** (Streamlit docs, read 2026-11-11):
  - The identity cookie lasts 30 days, can't be changed, and Streamlit doesn't check token expiry. So we enforce our
    own session age.
  - `st.logout` doesn't end the provider's own session unless the provider supports it (Google doesn't).
  - OIDC gives authentication ("who you are"), not authorization ("what you may do"). Authorization stays in our code.
  - **An app with sign-in uses the workspace's single private Community Cloud app.**
  - The docs conflict on whether XSRF protection is on for Community Cloud. This must be checked on staging.

## 2. How it works

On **every** page run of the hosted app, in `DemoProfile.setup`: after the app's own configuration checks (limits,
backup mode, demo folder, model key, which still come first and fail closed) and before any per-person worker, storage
or chat is created:

1. `load_auth_settings()` reads `PA_AUTH_MODE` (`off` or `oidc`), `PA_AUTH_ISSUERS` (the trusted issuers),
   `PA_AUTH_MAX_SESSION_HOURS` (default 12, at most 72) and `PA_AUTH_REQUIRE_VERIFIED_EMAIL`. A bad value stops the
   app rather than weakening a check.
2. **Off:** nothing changes. Anonymous visitors get a temporary folder, as today.
3. **On:** `auth_gate.require_user` runs:
   - It checks the setup: Authlib is installed and the `[auth]` secrets are complete. If not, the app stops with the
     missing names, never their values.
   - It reads the claims Streamlit verified (`st.user`). This is the **only** place an identity is read.
   - `auth.identify` accepts them only if:
     - `is_logged_in` is `True`;
     - `iss` and `sub` are non-empty;
     - `iss` is on the allow-list (exact match, https only);
     - `iat` (when the provider issued the token) is present, not more than 5 minutes in the future, and no older
       than the maximum session age;
     - the email is verified, if that's required.
   - **Tenant = SHA-256 of `iss` + `sub`** (`Tenant.from_claims`). Names and emails are for display only. Extra keys
     in the claims, such as a `tenant_id`, are ignored.
   - `auth.bind_session` ties the tab's state to that tenant. If the person changes (signed out, or someone else
     signs in in the same tab), every per-person item is dropped first (worker stopped, folder, chats, task service).
   - **Refused or not signed in:** the sign-in view only, then `st.stop()`. Nothing protected is shown or created.
     G3.5: if `st.stop()` can't stop the page (it only stops inside a Streamlit script run), the gate raises
     `SignInRequired` instead of carrying on (`docs/g3.5-streamlit-application.md` §2).
   - **Expired:** `st.logout()` ends the Streamlit cookie, and the person signs in again.
4. **Signed in:** the person's space is `<demo root>/tenants/<tenant id>/` (`tenancy.LocalStore` layout). Their tasks
   are owned by the tenant id, never by a folder name. The anonymous-visitor sweep and "Reset demo data" can't touch
   it, and the reset button is hidden for accounts. The settings panel shows "Signed in as …" and **Sign out**.

**Never trusted:** query parameters, form fields, headers, `st.session_state` values, or anything else from the
browser as an identity.

## 3. Tests (`tests/test_auth.py`, 41, offline)

- **Valid identity:** maps to `Tenant.from_claims`; display details and injected keys never change the tenant.
- **Missing identity:** none; not signed in; `is_logged_in` as a string; missing or empty `sub` or `iss`; a non-text
  `sub`.
- **Forged identity:** a foreign issuer; a look-alike issuer (`accounts.google.com.evil.example`); `http://`; an `iat`
  in the future; `iat` missing or not a number.
- **Expired:** just past the limit is refused and just inside is accepted; small clock skew is accepted.
- **Unverified email** when required.
- **Configuration:** off unless turned on; unsafe settings stop the app; the readiness check names what's missing,
  never values.
- **Session binding:** the same person keeps their state; logout drops it and stops the worker; a new person in the
  same tab starts clean; four people at once stay separate.
- **The hosted page** (AppTest):
  - nothing protected is shown or created before sign-in;
  - a signed-in person gets their own tenant folder;
  - two people at once never share storage;
  - signing out ends access;
  - a new person in the same tab starts clean;
  - an expired session is signed out;
  - a refused issuer sees nothing protected;
  - on-but-not-configured stops the app;
  - with sign-in off, the demo is unchanged.

## 4. External setup still needed (requires your approval; nothing has been created)

| Step | Provider | Payment | Data sent | Security notes |
|---|---|---|---|---|
| 1. Install Authlib: add `streamlit[auth]` (Authlib ≥ 1.3.2) to `demo/requirements.txt` and the dev environment | PyPI | free | none | a new dependency in the hosted app |
| 2. Create an OAuth client for a "web application" in a Google Cloud project; set the redirect URI to `https://<app>.streamlit.app/oauth2callback` | Google Cloud | free | the app's name and redirect URI; at sign-in, Google sends us the person's id, name, email and picture | the client secret goes only in Streamlit secrets |
| 3. Add `[auth]` to the app's Streamlit secrets: `redirect_uri`, `cookie_secret` (a long random string), `client_id`, `client_secret`, `server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"` | Streamlit Community Cloud | free | | uses the workspace's single private app |
| 4. Set `PA_AUTH_MODE = "oidc"` and `PA_AUTH_ISSUERS = "https://accounts.google.com"` in the secrets, **on a staging app first** | Streamlit Community Cloud | free | | XSRF to be checked on staging |

## 5. Known limits

- **Signed-in data isn't durable yet.** Community Cloud may delete local files. Durable storage needs the shared
  database (G3.2c) and the storage wiring (G3.3 integration).
- **Provider sign-out.** Signing out of the app doesn't sign the person out of Google.
- **Usage limits** are still per browser session, not per account (G3.4).
- **No account deletion page yet** (G3.5). `TenantStore.delete_account` exists and is tested.
