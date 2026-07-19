"""JWT + API Key authentication."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional


@dataclass
class User:
    user_id: str
    department: str = "default"
    priority: int = 0  # 0=normal, 1=high, 2=critical
    monthly_budget_usd: float = 100.0
    remaining_budget_usd: float = 100.0


class AuthManager:
    """Handles JWT creation/verification and API key validation."""

    def __init__(
        self,
        jwt_secret: str,
        jwt_algorithm: str = "HS256",
        jwt_expire_minutes: int = 60,
        api_key_header: str = "X-API-Key",
    ) -> None:
        self.jwt_secret = jwt_secret
        self.jwt_algorithm = jwt_algorithm
        self.jwt_expire_minutes = jwt_expire_minutes
        self.api_key_header = api_key_header
        # Simple in-memory API key store (use DB in production)
        self._api_keys: dict[str, User] = {}

    def register_api_key(self, key: str, user: User) -> None:
        self._api_keys[key] = user

    def validate_api_key(self, key: str) -> Optional[User]:
        return self._api_keys.get(key)

    def create_jwt(self, user: User) -> str:
        from jose import jwt
        now = int(time.time())
        claims = {
            "sub": user.user_id,
            "department": user.department,
            "priority": user.priority,
            "monthly_budget_usd": user.monthly_budget_usd,
            "iat": now,
            "exp": now + self.jwt_expire_minutes * 60,
        }
        return jwt.encode(claims, self.jwt_secret, algorithm=self.jwt_algorithm)

    def verify_jwt(self, token: str) -> Optional[User]:
        from jose import jwt, JWTError
        try:
            claims = jwt.decode(token, self.jwt_secret, algorithms=[self.jwt_algorithm])
            return User(
                user_id=claims["sub"],
                department=claims.get("department", "default"),
                priority=claims.get("priority", 0),
                monthly_budget_usd=claims.get("monthly_budget_usd", 100.0),
                remaining_budget_usd=claims.get("monthly_budget_usd", 100.0),
            )
        except JWTError:
            return None
