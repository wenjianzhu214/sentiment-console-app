# -*- coding: utf-8 -*-
"""账号管理：账号保存在本地 JSON 文件，密码以 PBKDF2 加盐哈希存储。

设计约束：
    1. 只有管理员录入的账号才能登录，页面不提供任何注册入口；
    2. 账号文件不记录邮箱、手机号等个人信息，只有用户名、角色与创建时间；
    3. 密码只存哈希，删除账号即失效。
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent


def _writable_data_dir() -> Path:
    """账号文件目录：优先放程序目录，云端仓库只读时退回临时目录。"""
    for candidate in (APP_DIR / "data", Path(tempfile.gettempdir()) / "sentiment_console"):
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / ".probe"
            probe.write_text("1", encoding="utf-8")
            probe.unlink()
            return candidate
        except OSError:
            continue
    return Path(tempfile.gettempdir())


ACCOUNTS_FILE = _writable_data_dir() / "accounts.json"
KEYS_DIR = APP_DIR / "keys"
PUBLIC_KEY_FILE = KEYS_DIR / "public_key.json"
PRIVATE_KEY_FILE = KEYS_DIR / "private_key.json"

_ITERATIONS = 120_000
_ROLES = ("admin", "user")


# ==================== 账号文件签名 ====================
# 管理机持有私钥，负责录入账号并签名；分发包只有公钥，只能验证。
# 学生改动或删除账号文件后验签失败，程序会拒绝启动，从而只能用管理员分配的账号。
def is_manager() -> bool:
    """本机是否为管理机（存在私钥即可录入账号）。"""
    return PRIVATE_KEY_FILE.exists()


def is_cloud() -> bool:
    """是否运行在云端（账号配置在 Streamlit Secrets 里，没有账号文件与私钥）。"""
    return bool(secret_users())


def can_manage() -> bool:
    """是否允许在网页里增删账号：管理机，或云端配置了 Secrets 的管理员。"""
    return is_manager() or is_cloud()


def _canonical(data: dict) -> bytes:
    users = [
        {k: u.get(k, "") for k in ("username", "salt", "hash", "password", "role", "created")}
        for u in data.get("users", [])
    ]
    users.sort(key=lambda u: u["username"])
    return json.dumps(users, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _digest(data: dict) -> int:
    return int.from_bytes(hashlib.sha256(_canonical(data)).digest(), "big")


def sign_accounts(data: dict) -> str | None:
    """用私钥对账号列表签名，返回签名串；无私钥时返回 None。"""
    if not is_manager():
        return None
    key = json.loads(PRIVATE_KEY_FILE.read_text(encoding="utf-8"))
    return format(pow(_digest(data), int(key["d"]), int(key["n"])), "x")


def verify_integrity() -> str | None:
    """校验账号文件是否由管理员签发；返回 None 表示通过，否则返回错误说明。"""
    if is_manager() or is_cloud():
        return None
    if not ACCOUNTS_FILE.exists():
        return "未找到账号文件"
    if not PUBLIC_KEY_FILE.exists():
        return "未找到账号校验文件"
    if not _load()["users"]:
        return "账号文件为空"
    signature = json.loads(ACCOUNTS_FILE.read_text(encoding="utf-8")).get("signature")
    if not signature:
        return "账号文件缺少授权签名"
    key = json.loads(PUBLIC_KEY_FILE.read_text(encoding="utf-8"))
    try:
        matched = pow(int(signature, 16), int(key["e"]), int(key["n"])) == _digest(_load())
    except (ValueError, TypeError):
        matched = False
    return None if matched else "账号文件被修改过，签名无效"


def _hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        _ITERATIONS,
    ).hex()


def _load() -> dict:
    if not ACCOUNTS_FILE.exists():
        return {"users": []}
    try:
        data = json.loads(ACCOUNTS_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"users": []}
    data.setdefault("users", [])
    return data


def _save(data: dict) -> str:
    """写入账号文件；仅管理机（私钥）或云端管理员可写入。

    云端写入的是临时目录里的账号文件，容器重建后会丢失，需要回填到 Secrets。
    """
    if not can_manage():
        return "本机无权修改账号，请联系管理员"
    signature = sign_accounts(data)  # 只有管理机有私钥，云端返回 None 不签名
    if signature:
        data["signature"] = signature
    ACCOUNTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    ACCOUNTS_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    try:  # 仅本人可读写（Windows 上该调用可能无效，忽略即可）
        os.chmod(ACCOUNTS_FILE, 0o600)
    except OSError:
        pass
    return ""


def secret_users() -> dict[str, dict]:
    """从 Streamlit secrets 读取账号（部署到云端时使用）。

    支持两种写法：
        [users]
        alice = "密码"
        bob = { password = "密码", role = "admin" }
    """
    try:
        import streamlit as st

        raw = st.secrets.get("users", {})
    except Exception:  # noqa: BLE001
        return {}

    result: dict[str, dict] = {}
    items = raw.items() if isinstance(raw, Mapping) else []
    for name, value in items:
        # Streamlit 把内联表解析成自定义映射类型，因此用 Mapping 判断而不是 dict
        if isinstance(value, Mapping):
            password = str(value.get("password", ""))
            role = str(value.get("role", "user"))
        else:
            password, role = str(value), "user"
        if password:
            result[str(name)] = {"password": password, "role": role if role in _ROLES else "user"}
    return result


def list_users(show_password: bool = False) -> list[dict]:
    """返回账号列表。

    show_password=True 时额外返回明文密码，仅用于管理员查看/分发账号；
    普通账号的页面不会调用这个参数。
    """
    users: list[dict] = []
    for u in _load()["users"]:
        item = {"username": u["username"], "role": u.get("role", "user"), "created": u.get("created", "")}
        if show_password:
            item["password"] = u.get("password") or "未记录（请重置一次密码）"
        users.append(item)
    known = {u["username"] for u in users}
    for name, info in secret_users().items():
        if name not in known:
            item = {"username": name, "role": info["role"], "created": "部署配置"}
            if show_password:
                item["password"] = info["password"]
            users.append(item)
    return users


def _same(left: str, right: str) -> bool:
    """恒定时间比较；先转字节，避免中文密码触发 compare_digest 的 ASCII 限制。"""
    return secrets.compare_digest(str(left).encode("utf-8"), str(right).encode("utf-8"))


def verify(username: str, password: str) -> dict | None:
    """校验账号密码，成功时返回账号信息，失败返回 None。"""
    username = (username or "").strip()
    if not username or not password:
        return None
    for user in _load()["users"]:
        if user["username"] == username:
            expected = _hash_password(password, user["salt"])
            if _same(expected, user["hash"]):
                return {"username": username, "role": user.get("role", "user")}
            return None
    cloud = secret_users().get(username)
    if cloud and _same(cloud["password"], password):
        return {"username": username, "role": cloud["role"]}
    return None


def add_user(username: str, password: str, role: str = "user") -> str:
    """新增账号；返回空字符串表示成功，否则返回错误提示。"""
    username = (username or "").strip()
    if not (2 <= len(username) <= 20):
        return "用户名长度需在 2～20 个字符之间"
    if len(password or "") < 6:
        return "密码至少 6 位"
    if role not in _ROLES:
        return "角色只能是 admin 或 user"
    if not can_manage():
        return "本机无权修改账号，请联系管理员"

    data = _load()
    if any(u["username"] == username for u in data["users"]):
        return "该用户名已存在"

    salt = secrets.token_hex(16)
    data["users"].append(
        {
            "username": username,
            "salt": salt,
            "hash": _hash_password(password, salt),
            "password": password,  # 明文只留在管理员本机，打包时会剔除
            "role": role,
            "created": time.strftime("%Y-%m-%d %H:%M"),
        }
    )
    return _save(data)


def delete_user(username: str) -> str:
    """删除账号；管理员账号不允许删除，避免无人可管理。"""
    if not can_manage():
        return "本机无权修改账号，请联系管理员"
    data = _load()
    target = next((u for u in data["users"] if u["username"] == username), None)
    if target is None:
        return "账号不存在"
    if target.get("role") == "admin":
        return "管理员账号不能删除"
    data["users"] = [u for u in data["users"] if u["username"] != username]
    return _save(data)


def change_password(username: str, password: str) -> str:
    """重置指定账号的密码。"""
    if len(password or "") < 6:
        return "密码至少 6 位"
    if not can_manage():
        return "本机无权修改账号，请联系管理员"
    data = _load()
    target = next((u for u in data["users"] if u["username"] == username), None)
    if target is None:
        return "账号不存在"
    salt = secrets.token_hex(16)
    target["salt"] = salt
    target["hash"] = _hash_password(password, salt)
    target["password"] = password  # 管理员可在页面上看到重置后的密码，便于告知本人
    return _save(data)


def ensure_admin(username: str = "admin", password: str = "123456") -> None:
    """首次运行时写入默认管理员账号（仅管理机、且没有任何账号时执行）。"""
    if not is_manager():
        return
    data = _load()
    if data["users"]:
        return
    salt = secrets.token_hex(16)
    data["users"].append(
        {
            "username": username,
            "salt": salt,
            "hash": _hash_password(password, salt),
            "password": password,
            "role": "admin",
            "created": time.strftime("%Y-%m-%d %H:%M"),
        }
    )
    _save(data)


if __name__ == "__main__":
    import sys

    args = sys.argv[1:]
    mode = "管理机（可录入账号）" if is_manager() else "使用机（只能登录，账号由管理员签发）"
    if not args or args[0] == "list":
        ensure_admin()
        print(f"当前模式：{mode}")
        print(f"完整性校验：{verify_integrity() or '通过'}")
        for item in list_users():
            print(item)
    elif args[0] == "add" and len(args) >= 3:
        print(add_user(args[1], args[2], args[3] if len(args) > 3 else "user") or "已添加")
    elif args[0] == "passwd" and len(args) >= 3:
        print(change_password(args[1], args[2]) or "密码已更新")
    elif args[0] == "del" and len(args) >= 2:
        print(delete_user(args[1]) or "已删除")
    elif args[0] == "sign":
        data = _load()
        print(_save(data) or "已重新签名")
    elif args[0] == "mode":
        print(f"当前模式：{mode}")
        print(f"完整性校验：{verify_integrity() or '通过'}")
    else:
        print("用法：python auth.py [list | mode | sign | add 用户名 密码 [角色] | passwd 用户名 新密码 | del 用户名]")
