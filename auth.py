# auth.py
# 用户认证模块：MySQL 存储 + bcrypt 密码哈希 + JWT 会话令牌
# 安全特性：参数化查询防SQL注入、bcrypt加盐哈希、JWT过期机制、登录失败限流

import mysql.connector
from mysql.connector import Error
import bcrypt
import jwt
import datetime
import re
import os
import secrets
from typing import Optional

# ========== MySQL 配置 ==========
# 全部通过环境变量注入，仓库中不含任何真实账号密码
MYSQL_CONFIG = {
    "host": os.environ.get("MYSQL_HOST", "localhost"),
    "port": int(os.environ.get("MYSQL_PORT", "3306")),
    "user": os.environ.get("MYSQL_USER", "root"),
    "password": os.environ.get("MYSQL_PASSWORD", ""),
    "database": os.environ.get("MYSQL_DATABASE", "fraud_system"),
    "charset": "utf8mb4",
}

# JWT 密钥：必须通过环境变量设置。缺失时生成一次性随机密钥（服务重启后旧 token 失效）
JWT_SECRET = os.environ.get("JWT_SECRET", "")
if not JWT_SECRET:
    JWT_SECRET = secrets.token_urlsafe(48)
    print("[Auth] JWT_SECRET not set, generated an ephemeral key; tokens will be invalid after restart. "
          "Set the JWT_SECRET environment variable before deployment.")
JWT_ALGORITHM = "HS256"
JWT_EXPIRE_HOURS = 24  # token 24小时过期

# 登录失败限流
MAX_LOGIN_ATTEMPTS = 5
LOCKOUT_MINUTES = 15

# 内存中的登录失败记录（生产环境建议用Redis）
_login_attempts = {}  # {username: {"count": int, "lock_until": datetime}}


# ========== 数据库连接 ==========

def get_db_connection():
    """获取 MySQL 连接，自动创建数据库和表"""
    try:
        # 先连接 MySQL 服务器（不指定数据库），创建数据库
        conn = mysql.connector.connect(
            host=MYSQL_CONFIG["host"],
            port=MYSQL_CONFIG["port"],
            user=MYSQL_CONFIG["user"],
            password=MYSQL_CONFIG["password"],
            charset="utf8mb4",
        )
        cursor = conn.cursor()
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS {MYSQL_CONFIG['database']} CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
        cursor.execute(f"USE {MYSQL_CONFIG['database']}")
        cursor.close()
        conn.close()

        # 重新连接到指定数据库
        conn = mysql.connector.connect(**MYSQL_CONFIG)
        _create_tables(conn)
        return conn
    except Error as e:
        raise Exception(f"MySQL connection failed: {e}. Please ensure MySQL is running and credentials are correct in auth.py")


def _create_tables(conn):
    """创建用户表和登录日志表"""
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INT AUTO_INCREMENT PRIMARY KEY,
            username VARCHAR(50) NOT NULL UNIQUE,
            email VARCHAR(100) NOT NULL UNIQUE,
            password_hash VARCHAR(255) NOT NULL,
            avatar TEXT NULL COMMENT 'base64 encoded avatar image',
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            last_login DATETIME NULL,
            is_active TINYINT DEFAULT 1,
            INDEX idx_username (username),
            INDEX idx_email (email)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS login_logs (
            id INT AUTO_INCREMENT PRIMARY KEY,
            user_id INT NULL,
            username VARCHAR(50) NOT NULL,
            login_time DATETIME DEFAULT CURRENT_TIMESTAMP,
            ip_address VARCHAR(45),
            success TINYINT DEFAULT 1
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)
    conn.commit()
    # 兼容已有数据库：添加 avatar 字段（如果不存在）
    try:
        cursor.execute("ALTER TABLE users ADD COLUMN avatar TEXT NULL COMMENT 'base64 encoded avatar image'")
        conn.commit()
    except Exception:
        pass  # 字段已存在
    cursor.close()


def update_avatar(user_id: int, avatar_base64: str) -> bool:
    """更新用户头像（base64格式）"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("UPDATE users SET avatar = %s WHERE id = %s", (avatar_base64, user_id))
        conn.commit()
        cursor.close()
        conn.close()
        return True
    except Exception:
        return False


def change_password(user_id: int, old_password: str, new_password: str) -> dict:
    """修改密码"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT password_hash FROM users WHERE id = %s", (user_id,))
        user = cursor.fetchone()
        if not user or not verify_password(old_password, user["password_hash"]):
            cursor.close()
            conn.close()
            return {"success": False, "message": "Current password is incorrect"}
        err = validate_password(new_password)
        if err:
            cursor.close()
            conn.close()
            return {"success": False, "message": err}
        new_hash = hash_password(new_password)
        cursor.execute("UPDATE users SET password_hash = %s WHERE id = %s", (new_hash, user_id))
        conn.commit()
        cursor.close()
        conn.close()
        return {"success": True, "message": "Password updated successfully"}
    except Exception as e:
        return {"success": False, "message": str(e)}


def check_mysql_available() -> bool:
    """检查 MySQL 是否可用"""
    try:
        conn = get_db_connection()
        conn.close()
        return True
    except Exception:
        return False


# ========== 密码哈希 ==========

def hash_password(password: str) -> str:
    """使用 bcrypt 哈希密码（自动加盐）"""
    salt = bcrypt.gensalt(rounds=12)
    hashed = bcrypt.hashpw(password.encode("utf-8"), salt)
    return hashed.decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    """验证密码"""
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except Exception:
        return False


# ========== 输入验证 ==========

def validate_username(username: str) -> Optional[str]:
    """验证用户名，返回错误信息或None"""
    if not username or len(username) < 3:
        return "Username must be at least 3 characters"
    if len(username) > 50:
        return "Username must be at most 50 characters"
    if not re.match(r"^[a-zA-Z0-9_]+$", username):
        return "Username can only contain letters, numbers, and underscores"
    return None


def validate_password(password: str) -> Optional[str]:
    """验证密码强度，返回错误信息或None"""
    if not password or len(password) < 8:
        return "Password must be at least 8 characters"
    if len(password) > 128:
        return "Password must be at most 128 characters"
    if not re.search(r"[A-Z]", password):
        return "Password must contain at least one uppercase letter"
    if not re.search(r"[a-z]", password):
        return "Password must contain at least one lowercase letter"
    if not re.search(r"\d", password):
        return "Password must contain at least one number"
    return None


def validate_email(email: str) -> Optional[str]:
    """验证邮箱格式"""
    if not email or len(email) > 100:
        return "Invalid email"
    if not re.match(r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$", email):
        return "Invalid email format"
    return None


# ========== JWT 令牌 ==========

def generate_token(user_id: int, username: str) -> str:
    """生成 JWT 令牌"""
    payload = {
        "user_id": user_id,
        "username": username,
        "exp": datetime.datetime.utcnow() + datetime.timedelta(hours=JWT_EXPIRE_HOURS),
        "iat": datetime.datetime.utcnow(),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def verify_token(token: str) -> Optional[dict]:
    """验证 JWT 令牌，返回 payload 或 None"""
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        return payload
    except jwt.ExpiredSignatureError:
        return None
    except jwt.InvalidTokenError:
        return None


# ========== 登录限流 ==========

def _is_locked(username: str) -> bool:
    """检查用户是否被锁定"""
    record = _login_attempts.get(username)
    if not record:
        return False
    if record["lock_until"] and datetime.datetime.now() < record["lock_until"]:
        return True
    # 锁定已过期，清除记录
    if record["lock_until"] and datetime.datetime.now() >= record["lock_until"]:
        del _login_attempts[username]
        return False
    return False


def _record_failed_attempt(username: str):
    """记录一次登录失败"""
    record = _login_attempts.get(username, {"count": 0, "lock_until": None})
    record["count"] += 1
    if record["count"] >= MAX_LOGIN_ATTEMPTS:
        record["lock_until"] = datetime.datetime.now() + datetime.timedelta(minutes=LOCKOUT_MINUTES)
        record["count"] = 0
    _login_attempts[username] = record


def _reset_attempts(username: str):
    """登录成功后重置失败计数"""
    if username in _login_attempts:
        del _login_attempts[username]


def get_lock_remaining(username: str) -> int:
    """获取剩余锁定时间（秒）"""
    record = _login_attempts.get(username)
    if record and record["lock_until"]:
        remaining = (record["lock_until"] - datetime.datetime.now()).total_seconds()
        return max(0, int(remaining))
    return 0


# ========== 用户注册 ==========

def register_user(username: str, email: str, password: str) -> dict:
    """
    注册新用户。
    返回 {"success": bool, "message": str, "user_id": int?}
    """
    # 输入验证
    err = validate_username(username)
    if err:
        return {"success": False, "message": err}
    err = validate_email(email)
    if err:
        return {"success": False, "message": err}
    err = validate_password(password)
    if err:
        return {"success": False, "message": err}

    try:
        conn = get_db_connection()
        cursor = conn.cursor()

        # 检查用户名是否已存在（参数化查询防SQL注入）
        cursor.execute("SELECT id FROM users WHERE username = %s", (username,))
        if cursor.fetchone():
            cursor.close()
            conn.close()
            return {"success": False, "message": "Username already exists"}

        # 检查邮箱是否已存在
        cursor.execute("SELECT id FROM users WHERE email = %s", (email,))
        if cursor.fetchone():
            cursor.close()
            conn.close()
            return {"success": False, "message": "Email already registered"}

        # 插入新用户
        password_hash = hash_password(password)
        cursor.execute(
            "INSERT INTO users (username, email, password_hash) VALUES (%s, %s, %s)",
            (username, email, password_hash)
        )
        conn.commit()
        user_id = cursor.lastrowid
        cursor.close()
        conn.close()

        return {"success": True, "message": "Registration successful", "user_id": user_id}
    except Exception as e:
        return {"success": False, "message": f"Registration failed: {str(e)}"}


# ========== 用户登录 ==========

def login_user(username: str, password: str, ip_address: str = "") -> dict:
    """
    用户登录。
    返回 {"success": bool, "message": str, "token": str?, "user": dict?}
    """
    # 检查是否被锁定
    if _is_locked(username):
        remaining = get_lock_remaining(username)
        return {
            "success": False,
            "message": f"Account locked due to too many failed attempts. Try again in {remaining} seconds.",
        }

    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)

        # 查询用户（参数化查询）
        cursor.execute(
            "SELECT id, username, email, password_hash, is_active FROM users WHERE username = %s",
            (username,)
        )
        user = cursor.fetchone()

        if not user or not verify_password(password, user["password_hash"]):
            _record_failed_attempt(username)
            # 仅当用户存在时记录失败日志
            if user:
                cursor.execute(
                    "INSERT INTO login_logs (user_id, username, ip_address, success) VALUES (%s, %s, %s, 0)",
                    (user["id"], username, ip_address)
                )
                conn.commit()
            cursor.close()
            conn.close()
            remaining_attempts = MAX_LOGIN_ATTEMPTS - _login_attempts.get(username, {}).get("count", 0)
            return {
                "success": False,
                "message": f"Invalid username or password. {remaining_attempts} attempts remaining."
            }

        if not user["is_active"]:
            cursor.close()
            conn.close()
            return {"success": False, "message": "Account is deactivated. Please contact administrator."}

        # 登录成功：更新最后登录时间
        cursor.execute(
            "UPDATE users SET last_login = CURRENT_TIMESTAMP WHERE id = %s",
            (user["id"],)
        )
        # 记录成功日志
        cursor.execute(
            "INSERT INTO login_logs (user_id, username, ip_address, success) VALUES (%s, %s, %s, 1)",
            (user["id"], username, ip_address)
        )
        conn.commit()
        cursor.close()
        conn.close()

        _reset_attempts(username)

        # 生成 JWT token
        token = generate_token(user["id"], user["username"])

        return {
            "success": True,
            "message": "Login successful",
            "token": token,
            "user": {
                "id": user["id"],
                "username": user["username"],
                "email": user["email"],
            }
        }
    except Exception as e:
        return {"success": False, "message": f"Login failed: {str(e)}"}


# ========== 获取用户信息 ==========

def get_user_by_id(user_id: int) -> Optional[dict]:
    """根据ID获取用户信息（不含密码哈希）"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            "SELECT id, username, email, avatar, created_at, last_login, is_active FROM users WHERE id = %s",
            (user_id,)
        )
        user = cursor.fetchone()
        cursor.close()
        conn.close()
        return user
    except Exception:
        return None


def get_login_stats(user_id: int) -> dict:
    """获取用户登录统计"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            "SELECT COUNT(*) as total_logins, "
            "SUM(CASE WHEN success=1 THEN 1 ELSE 0 END) as successful, "
            "SUM(CASE WHEN success=0 THEN 1 ELSE 0 END) as failed, "
            "MAX(login_time) as last_login "
            "FROM login_logs WHERE user_id = %s",
            (user_id,)
        )
        stats = cursor.fetchone()
        cursor.close()
        conn.close()
        return stats or {"total_logins": 0, "successful": 0, "failed": 0, "last_login": None}
    except Exception:
        return {"total_logins": 0, "successful": 0, "failed": 0, "last_login": None}


if __name__ == "__main__":
    # 测试 MySQL 连接
    print("Testing MySQL connection...")
    if check_mysql_available():
        print("MySQL is available!")
        # 测试注册
        result = register_user("testuser", "test@example.com", "Test123456")
        print(f"Register: {result}")
        # 测试登录
        result = login_user("testuser", "Test123456")
        print(f"Login: {result}")
    else:
        print("MySQL is NOT available. Please start MySQL service and configure auth.py")
