"""
安全认证模块（Security Layer）
=============================

职责：密码哈希 + JWT 签发/校验 + FastAPI 路由鉴权依赖。

依赖替换说明
------------
- `python-jose` → `PyJWT`
  python-jose 已多年未实质维护，且历史上出现过 CVE-2024-33663/33664
  （JWE 相关）等问题。PyJWT 是目前社区事实标准，被 Authlib、FastAPI
  官方安全教程推荐，维护活跃。

- `passlib` → 直接使用 `bcrypt`
  passlib 1.7.4 发布于 2019 年，已停止维护；它与 bcrypt >= 4.1 存在
  兼容性问题（passlib 内部访问了 bcrypt.__about__ 私有属性），
  在新环境里会打印难看的警告甚至报错。
  这里直接调用 bcrypt 官方 API，去掉这层不再有人维护的封装。

时区处理
--------
旧代码用 `datetime.utcnow()`，它在 Python 3.12 起被标记废弃（返回
naive datetime，容易与 tz-aware 时间比较出错）。
这里统一改用 `datetime.now(timezone.utc)`。

bcrypt 的 72 字节限制
--------------------
bcrypt 只取密码的前 72 字节。超长密码在 bcrypt >= 4.x 会直接抛
ValueError 而不是静默截断——与其让用户在注册时收到一个晦涩的异常，
不如在入口就给出明确提示。
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import bcrypt
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import settings

logger = logging.getLogger(__name__)

# bcrypt 只处理前 72 字节
_BCRYPT_MAX_BYTES = 72

# auto_error=False：允许匿名访问，由 get_current_user 自行决定是否要求鉴权，
# 这样 AUTH_ENABLED=False 时能免登录跑通全流程
bearer_scheme = HTTPBearer(auto_error=False, description="Bearer JWT 令牌")


# --------------------------------------------------------------------------- #
# 密码哈希
# --------------------------------------------------------------------------- #

def _prepare_password(password: str) -> bytes:
    """把密码编码为字节并做长度校验"""
    raw = password.encode("utf-8")
    if len(raw) > _BCRYPT_MAX_BYTES:
        raise ValueError(
            f"密码长度超过 bcrypt 上限（{_BCRYPT_MAX_BYTES} 字节），请使用更短的密码"
        )
    return raw


def get_password_hash(password: str) -> str:
    """
    生成 bcrypt 密码哈希

    Args:
        password: 明文密码

    Returns:
        哈希字符串（可直接存入数据库）

    Raises:
        ValueError: 密码超过 72 字节
    """
    hashed: bytes = bcrypt.hashpw(_prepare_password(password), bcrypt.gensalt())
    return hashed.decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """
    校验明文密码是否匹配哈希

    注意 bcrypt 5.x 对非法哈希串会抛 ValueError 而不是返回 False，
    这里统一兜底为 False，避免数据库里的脏数据导致登录接口 500。
    """
    try:
        return bcrypt.checkpw(
            _prepare_password(plain_password),
            hashed_password.encode("utf-8"),
        )
    except (ValueError, TypeError) as exc:
        logger.warning("密码哈希校验失败（哈希串可能已损坏）: %s", exc)
        return False


# --------------------------------------------------------------------------- #
# JWT
# --------------------------------------------------------------------------- #

def create_access_token(
    data: dict[str, Any],
    expires_delta: Optional[timedelta] = None,
) -> str:
    """
    签发 JWT 访问令牌

    Args:
        data: 需要编码进令牌的声明（至少包含 sub）
        expires_delta: 有效期；为 None 时用 settings.ACCESS_TOKEN_EXPIRE_HOURS

    Returns:
        JWT 字符串
    """
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + (
        expires_delta or timedelta(hours=settings.ACCESS_TOKEN_EXPIRE_HOURS)
    )
    # JWT 规范要求 exp 为 Unix 时间戳（数值），不能用 datetime 对象
    to_encode.update({"exp": expire})
    token: str = jwt.encode(
        to_encode,
        settings.SECRET_KEY,
        algorithm=settings.JWT_ALGORITHM,
    )
    return token


def decode_token(token: str) -> Optional[dict[str, Any]]:
    """
    解码并校验 JWT

    Returns:
        解码后的声明；令牌无效/过期/签名不符时返回 None
    """
    try:
        return jwt.decode(
            token,
            settings.SECRET_KEY,
            algorithms=[settings.JWT_ALGORITHM],
        )
    except jwt.PyJWTError as exc:
        # 过期、签名错误、格式错误都走这里，不向调用方暴露细节
        logger.debug("JWT 解码失败: %s", exc)
        return None


# --------------------------------------------------------------------------- #
# FastAPI 依赖
# --------------------------------------------------------------------------- #

async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
) -> dict[str, Any]:
    """
    路由鉴权依赖

    当 settings.AUTH_ENABLED 为 False 时跳过鉴权、返回匿名用户，
    便于本地开发与演示；为 True 时要求有效的 Bearer Token。

    Returns:
        令牌中的声明字典
    """
    if not settings.AUTH_ENABLED:
        return {"sub": "anonymous", "username": "anonymous"}

    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="缺少认证凭据",
            headers={"WWW-Authenticate": "Bearer"},
        )

    payload = decode_token(credentials.credentials)
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="令牌无效或已过期",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return payload


async def get_current_user_id(
    principal: dict[str, Any] = Depends(get_current_user),
) -> Optional[int]:
    """
    从鉴权主体解析出用户主键，供数据隔离使用

    鉴权关闭时是匿名主体（sub="anonymous"）→ 返回 None，表示不做归属过滤；
    鉴权开启时 sub 是用户主键的字符串形式 → 返回 int。

    这样「是否按用户隔离」完全由 AUTH_ENABLED 决定，业务层无需再写分支：
    传 None 即单租户语义，传 int 即多租户语义。
    """
    try:
        return int(principal.get("sub"))
    except (TypeError, ValueError):
        return None
