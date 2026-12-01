"""Who can read what: maps departments -> groups (document ACLs) and tokens -> users."""

import hmac
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class User:
    name: str
    groups: frozenset[str]


class AccessPolicy:
    def __init__(self, path: Path):
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        self.default_groups: list[str] = list(data.get("default_groups", []))
        self.department_groups: dict[str, list[str]] = {
            dept: list(cfg["groups"]) for dept, cfg in (data.get("departments") or {}).items()
        }
        self._users: dict[str, User] = {}
        self._tokens: list[tuple[str, str]] = []
        for name, cfg in (data.get("users") or {}).items():
            self._users[name] = User(name, frozenset(cfg["groups"]))
            if cfg.get("token"):
                self._tokens.append((cfg["token"], name))
        # IdP group name -> policy group (e.g. "okta-finance-team" -> finance)
        self.idp_group_map: dict[str, str] = dict(data.get("idp_group_map") or {})
        # Every group that appears in an ACL; tokens can only grant these.
        self.known_groups: frozenset[str] = frozenset(self.default_groups).union(
            *self.department_groups.values())

    def map_idp_group(self, idp_group: str) -> str:
        return self.idp_group_map.get(idp_group, idp_group)

    def acl_for(self, department: str) -> list[str]:
        """Groups allowed to read documents of this department."""
        return self.department_groups.get(department, self.default_groups)

    def get_user(self, name: str) -> User | None:
        return self._users.get(name)

    def user_for_token(self, token: str) -> User | None:
        # constant-time comparison so response timing doesn't leak valid tokens
        for known, name in self._tokens:
            if hmac.compare_digest(known.encode(), token.encode()):
                return self._users[name]
        return None
