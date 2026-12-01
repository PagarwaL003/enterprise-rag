"""Mint a development JWT signed with RAG_JWT_SECRET (stands in for an identity provider).

    $env:RAG_JWT_SECRET = "<32+ random characters>"
    python scripts/mint_token.py --sub bob --groups gitlab-team-members finance-team

In production the IdP issues tokens and the API verifies them against its JWKS endpoint
(RAG_JWT_JWKS_URL); no secret is shared with the API.
"""

import argparse
import sys
import time

import jwt

from enterprise_rag.config import settings


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sub", required=True, help="user id")
    ap.add_argument("--groups", nargs="*", default=[], help="IdP group names")
    ap.add_argument("--ttl", type=int, default=3600, help="lifetime in seconds")
    args = ap.parse_args()
    if not settings.jwt_secret:
        sys.exit("Set RAG_JWT_SECRET first (dev only).")
    now = int(time.time())
    claims = {"sub": args.sub, settings.jwt_groups_claim: args.groups, "iat": now, "exp": now + args.ttl}
    if settings.jwt_issuer:
        claims["iss"] = settings.jwt_issuer
    if settings.jwt_audience:
        claims["aud"] = settings.jwt_audience
    print(jwt.encode(claims, settings.jwt_secret.get_secret_value(), algorithm="HS256"))


if __name__ == "__main__":
    main()
