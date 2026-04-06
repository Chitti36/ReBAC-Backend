"""
JWT-based API key authentication for the ReBAC backend.
Every request to protected endpoints must include:
    Authorization: Bearer <token>

Token is obtained from POST /auth/token with username + password.
"""

import os
from datetime import datetime, timedelta
from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from jose import JWTError, jwt
from passlib.context import CryptContext
from pydantic import BaseModel

# ─── Config ──────────────────────────────────────────────────────────────────
SECRET_KEY = os.getenv("SECRET_KEY", "rebac-dev-secret-change-in-production")
ALGORITHM  = "HS256"
TOKEN_TTL_HOURS = 24

# Demo users — in production these would live in a database
USERS_DB = {
    "admin": {
        "username": "admin",
        "hashed_password": "$2b$12$KIX/zDfWI3qvM0xE6K6xLuJ.UqHc.7XAqX.EQgDtRSJE5WlxN5Qtu",  # "admin123"
        "role": "admin",
    },
    "analyst": {
        "username": "analyst",
        "hashed_password": "$2b$12$1VW1B7P5C1n9V2.JYqAzMO8MtB4vMLYOT/7T1c.l1P5eeAtVuqrSe",  # "analyst123"
        "role": "analyst",
    },
}

pwd_context   = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token")


class TokenResponse(BaseModel):
    access_token: str
    token_type:   str
    expires_in:   int


class User(BaseModel):
    username: str
    role:     str


def verify_password(plain: str, hashed: str) -> bool:
    return pwd_context.verify(plain, hashed)


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    to_encode = data.copy()
    expire    = datetime.utcnow() + (expires_delta or timedelta(hours=TOKEN_TTL_HOURS))
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


def get_current_user(token: str = Depends(oauth2_scheme)) -> User:
    credentials_exc = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired token",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload  = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username = payload.get("sub")
        if not username:
            raise credentials_exc
    except JWTError:
        raise credentials_exc

    user_data = USERS_DB.get(username)
    if not user_data:
        raise credentials_exc

    return User(username=username, role=user_data["role"])


def login(form_data: OAuth2PasswordRequestForm) -> TokenResponse:
    user_data = USERS_DB.get(form_data.username)
    if not user_data or not verify_password(form_data.password, user_data["hashed_password"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = create_access_token({"sub": form_data.username, "role": user_data["role"]})
    return TokenResponse(access_token=token, token_type="bearer", expires_in=TOKEN_TTL_HOURS * 3600)
