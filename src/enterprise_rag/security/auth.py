"""Authentication: turn a bearer token into a User (name + groups).

Two token types:
  1. JWTs from an identity provider (OIDC). The signature is checked against the IdP's JWKS
     (RS256/ES256) - or, for local development only, a shared HS256 secret. exp, sub and,
     when configured, iss/aud are required. Groups come from a claim.
  2. Demo tokens listed in config/access_policy.yaml (local only; disable with
     RAG_AUTH_DEMO_TOKENS=false).

Security notes
  - The accepted algorithms are pinned per key type. Accepting HS256 while also holding an
    RSA public key enables "algorithm confusion" (an attacker signs with the PUBLIC key as an
    HMAC secret), so JWKS mode and secret mode are mutually exclusive.
  - IdP groups are mapped onto the groups the access policy knows about; anything unknown is
    dropped. A typo or a new IdP group can never create an ACL by accident.
  - Every failure returns None - the caller answers 401 without saying why.
"""

import jwt

from ..config import Settings
from .access import AccessPolicy, User

JWKS_ALGORITHMS = ["RS256", "ES256"]
SECRET_ALGORITHMS = ["HS256"]


class AuthConfigError(ValueError):
    pass


class Authenticator:
    def __init__(self, settings: Settings, policy: AccessPolicy, jwks_client=None):
        self.policy = policy
        self.demo_tokens = settings.auth_demo_tokens
        self.secret = settings.jwt_secret.get_secret_value() if settings.jwt_secret else None
        self.issuer, self.audience = settings.jwt_issuer, settings.jwt_audience
        self.groups_claim, self.username_claim = settings.jwt_groups_claim, settings.jwt_username_claim
        self.default_groups = frozenset(settings.jwt_default_groups)
        self.jwks = jwks_client
        if settings.jwt_jwks_url and self.jwks is None:
            self.jwks = jwt.PyJWKClient(settings.jwt_jwks_url, cache_keys=True, lifespan=3600)
        if self.jwks and self.secret:
            raise AuthConfigError("Configure RAG_JWT_JWKS_URL or RAG_JWT_SECRET, not both")
        if self.jwks and not (self.issuer and self.audience):
            raise AuthConfigError("OIDC mode needs RAG_JWT_ISSUER and RAG_JWT_AUDIENCE")
        if self.secret and len(self.secret) < 32:
            raise AuthConfigError("RAG_JWT_SECRET must be at least 32 characters")
        if not (self.jwks or self.secret or self.demo_tokens):
            raise AuthConfigError("No authentication method enabled")

    @property
    def jwt_enabled(self) -> bool:
        return bool(self.jwks or self.secret)

    def authenticate(self, token: str) -> User | None:
        if not token:
            return None
        if self.jwt_enabled and token.count(".") == 2:
            return self._from_jwt(token)
        return self.policy.user_for_token(token) if self.demo_tokens else None

    def _from_jwt(self, token: str) -> User | None:
        required = ["exp", "sub"] + (["iss"] if self.issuer else []) + (["aud"] if self.audience else [])
        try:
            if self.jwks:
                key, algorithms = self.jwks.get_signing_key_from_jwt(token).key, JWKS_ALGORITHMS
            else:
                key, algorithms = self.secret, SECRET_ALGORITHMS
            claims = jwt.decode(token, key, algorithms=algorithms, issuer=self.issuer, audience=self.audience,
                                leeway=30, options={"require": required})
        except jwt.PyJWTError:   # bad signature, expired, wrong iss/aud, unknown kid, JWKS unreachable
            return None
        name = claims.get(self.username_claim) or claims["sub"]
        raw = claims.get(self.groups_claim) or []
        if not isinstance(raw, list):
            return None
        groups = {self.policy.map_idp_group(g) for g in raw if isinstance(g, str)}
        groups = {g for g in groups if g in self.policy.known_groups} | self.default_groups
        return User(f"sso:{name}", frozenset(groups))   # prefix: can never collide with a demo user
