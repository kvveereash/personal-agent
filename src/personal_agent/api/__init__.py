"""W2: the FastAPI backend for the React client (docs/react-fastapi-architecture.md).

It serves the hosted, multi-user app's data to a signed-in person, reusing the engine unchanged: `auth.identify` and
`Tenant.from_claims` decide who the person is (the browser never supplies a tenant id), and `SqlStore` reads only that
person's rows. W2 is read-only: health, the signed-in person, to-dos, notes, memory, usage and account. Real sign-in
(OIDC) arrives in W3; until then the identity source is injected by the caller, and the default is none (every
protected route answers 401).
"""

from personal_agent.api.app import create_app

__all__ = ["create_app"]
