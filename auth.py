"""
MediVision AI - Kimlik doğrulama modülü.

- Parolalar PBKDF2-HMAC-SHA256 (600.000 iterasyon, kullanıcıya özel tuz) ile saklanır.
- Oturum tokenları veritabanında yalnızca SHA-256 özetleri olarak tutulur;
  düz token sadece kullanıcının tarayıcısındaki HttpOnly çerezde bulunur.
- Art arda hatalı girişlerde hesap/IP geçici olarak kilitlenir.
- Kod içinde sabit (varsayılan) kullanıcı veya parola bulunmaz; herkes kendi hesabını oluşturur.
"""
import os
import re
import sqlite3
import hashlib
import hmac
import secrets
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Optional, Dict, Any

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.environ.get("MEDIVISION_DB_PATH", os.path.join(BASE_DIR, "medivision_users.db"))

# PBKDF2 ayarları (OWASP 2023+ önerisi: SHA-256 için en az 600.000 iterasyon)
HASH_NAME = "sha256"
ITERATIONS = 600_000
LEGACY_ITERATIONS = 100_000  # Eski kayıtlar; ilk başarılı girişte yeni değere yükseltilir
SALT_SIZE = 16

# Oturum süreleri
SESSION_HOURS_DEFAULT = 12        # "Beni hatırla" seçilmezse
SESSION_DAYS_REMEMBER = 7         # "Beni hatırla" seçilirse

# Kaba kuvvet (brute force) koruması
MAX_FAILED_ATTEMPTS = 5
LOCKOUT_SECONDS = 15 * 60

# Parola politikası
MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_LENGTH = 128

# Kod deposunun eski sürümlerinde herkese açık yazılmış demo parolaları.
# Bu parolalarla hâlâ eşleşen hesaplar başlangıçta devre dışı bırakılır.
_PUBLIC_DEMO_CREDENTIALS = {"hekim": "medivision123", "hoca": "hoca123"}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


# ------------------------------------------------------------------ parola
def hash_password(password: str, salt_hex: Optional[str] = None,
                  iterations: int = ITERATIONS) -> tuple[str, str]:
    salt_bytes = secrets.token_bytes(SALT_SIZE) if salt_hex is None else bytes.fromhex(salt_hex)
    digest = hashlib.pbkdf2_hmac(HASH_NAME, password.encode("utf-8"), salt_bytes, iterations)
    return digest.hex(), salt_bytes.hex()


def verify_password(plain_password: str, password_hash: str, salt_hex: str,
                    iterations: int = ITERATIONS) -> bool:
    calculated, _ = hash_password(plain_password, salt_hex, iterations)
    return hmac.compare_digest(calculated, password_hash)


def validate_password_strength(password: str, username: str = "") -> None:
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"Parola en az {MIN_PASSWORD_LENGTH} karakter olmalıdır.")
    if len(password) > MAX_PASSWORD_LENGTH:
        raise ValueError(f"Parola en fazla {MAX_PASSWORD_LENGTH} karakter olabilir.")
    if not re.search(r"[A-Za-zÇĞİÖŞÜçğıöşü]", password) or not re.search(r"\d", password):
        raise ValueError("Parola en az bir harf ve bir rakam içermelidir.")
    if username and username.lower() in password.lower():
        raise ValueError("Parola kullanıcı adınızı içermemelidir.")


# Hesap mevcut olmasa da aynı sürede yanıt vermek için kullanılan sahte özet
_DUMMY_SALT = secrets.token_hex(SALT_SIZE)
_DUMMY_HASH, _ = hash_password(secrets.token_hex(8), _DUMMY_SALT)


# ------------------------------------------------------------------ veritabanı
def init_db():
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE,
                full_name TEXT NOT NULL,
                title TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                is_active INTEGER DEFAULT 1,
                created_at TEXT NOT NULL,
                last_login TEXT
            )
        """)
        info = {r["name"]: r for r in cur.execute("PRAGMA table_info(users)")}
        if info.get("email") is not None and info["email"]["notnull"]:
            _make_email_optional(cur)
        cols = {r["name"] for r in cur.execute("PRAGMA table_info(users)")}
        if "iterations" not in cols:
            cur.execute(f"ALTER TABLE users ADD COLUMN iterations INTEGER NOT NULL DEFAULT {LEGACY_ITERATIONS}")

        # Eski oturum tablosu düz token saklıyordu -> tamamen yeniden oluşturulur
        # (mevcut oturumlar sonlanır, kullanıcılar yeniden giriş yapar).
        scols = {r["name"] for r in cur.execute("PRAGMA table_info(sessions)")}
        fk_targets = {r["table"] for r in cur.execute("PRAGMA foreign_key_list(sessions)")}
        if scols and ("token_hash" not in scols or fk_targets - {"users"}):
            cur.execute("DROP TABLE sessions")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            )
        """)
        cur.execute("DELETE FROM sessions WHERE expires_at < ?", (_utcnow().isoformat(),))

        _disable_public_demo_accounts(cur)
        conn.commit()


def _make_email_optional(cur):
    """Eski şemada zorunlu olan e-posta sütununu opsiyonel hale getirir (veriler korunur)."""
    old_cols = [r["name"] for r in cur.execute("PRAGMA table_info(users)")]
    cur.execute("""
        CREATE TABLE users_new (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE,
            full_name TEXT NOT NULL,
            title TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            is_active INTEGER DEFAULT 1,
            created_at TEXT NOT NULL,
            last_login TEXT
        )
    """)
    if "iterations" in old_cols:
        cur.execute(f"ALTER TABLE users_new ADD COLUMN iterations INTEGER NOT NULL DEFAULT {LEGACY_ITERATIONS}")
    col_list = ", ".join(old_cols)
    cur.execute(f"INSERT INTO users_new ({col_list}) SELECT {col_list} FROM users")
    # Oturumlar geçicidir; tablo users'a bağlı olduğu için önce kaldırılır, aşağıda yeniden oluşturulur
    cur.execute("DROP TABLE IF EXISTS sessions")
    cur.execute("DROP TABLE users")
    cur.execute("ALTER TABLE users_new RENAME TO users")


def _disable_public_demo_accounts(cur):
    """Parolası eskiden README'de yayımlanmış hesaplar hâlâ o parolayı kullanıyorsa kapatılır."""
    for username, public_pwd in _PUBLIC_DEMO_CREDENTIALS.items():
        row = cur.execute(
            "SELECT id, password_hash, salt, iterations, is_active FROM users WHERE username = ?",
            (username,)).fetchone()
        if row and row["is_active"] and verify_password(public_pwd, row["password_hash"], row["salt"], row["iterations"]):
            cur.execute("UPDATE users SET is_active = 0 WHERE id = ?", (row["id"],))
            cur.execute("DELETE FROM sessions WHERE user_id = ?", (row["id"],))
            print(f"[!] [AUTH] Herkese açık demo parolası kullanan '{username}' hesabı güvenlik nedeniyle devre dışı bırakıldı.")


# ------------------------------------------------------------------ kullanıcılar
_USERNAME_RE = re.compile(r"^[a-z0-9._@+-]{3,64}$")


def _public_user(row) -> Dict[str, Any]:
    return {"id": row["id"], "username": row["username"], "email": row["email"],
            "full_name": row["full_name"], "title": row["title"]}


def create_user(username: str, password: str) -> Dict[str, Any]:
    """Yalnızca kullanıcı adı ve parola ile yeni hesap oluşturur."""
    username = (username or "").strip().lower()
    if not _USERNAME_RE.match(username):
        raise ValueError("Kullanıcı adı 3-64 karakter olmalı; boşluk ve Türkçe karakter içermemelidir (harf, rakam ve . _ - @ + kullanılabilir).")
    validate_password_strength(password, username)

    full_name, title = username, "Kullanıcı"
    pwd_hash, salt = hash_password(password)
    with get_db_connection() as conn:
        cur = conn.cursor()
        if cur.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone():
            raise ValueError("Bu kullanıcı adı zaten alınmış.")
        cur.execute("""
            INSERT INTO users (username, email, full_name, title, password_hash, salt, iterations, created_at)
            VALUES (?, NULL, ?, ?, ?, ?, ?, ?)
        """, (username, full_name, title, pwd_hash, salt, ITERATIONS, _utcnow().isoformat()))
        conn.commit()
        user_id = cur.lastrowid
    return {"id": user_id, "username": username, "email": None, "full_name": full_name, "title": title}


# ------------------------------------------------------------------ kilitleme
_failed: Dict[str, list] = {}
_failed_lock = threading.Lock()


def _attempt_keys(identifier: str, client_ip: str):
    return [f"user:{identifier}", f"ip:{client_ip}"]


def lockout_remaining(identifier: str, client_ip: str) -> int:
    now = time.time()
    with _failed_lock:
        worst = 0
        for key in _attempt_keys(identifier, client_ip):
            attempts = [t for t in _failed.get(key, []) if now - t < LOCKOUT_SECONDS]
            _failed[key] = attempts
            limit = MAX_FAILED_ATTEMPTS if key.startswith("user:") else MAX_FAILED_ATTEMPTS * 4
            if len(attempts) >= limit:
                worst = max(worst, int(LOCKOUT_SECONDS - (now - attempts[0])))
        return worst


def _register_failure(identifier: str, client_ip: str):
    now = time.time()
    with _failed_lock:
        for key in _attempt_keys(identifier, client_ip):
            _failed.setdefault(key, []).append(now)


def _clear_failures(identifier: str):
    with _failed_lock:
        _failed.pop(f"user:{identifier}", None)


class LockedOut(Exception):
    def __init__(self, seconds: int):
        super().__init__(seconds)
        self.seconds = seconds


def authenticate_user(identifier: str, password: str, client_ip: str = "-") -> Optional[Dict[str, Any]]:
    identifier = (identifier or "").strip().lower()
    remaining = lockout_remaining(identifier, client_ip)
    if remaining > 0:
        raise LockedOut(remaining)

    with get_db_connection() as conn:
        cur = conn.cursor()
        row = cur.execute("""
            SELECT id, username, email, full_name, title, password_hash, salt, iterations, is_active
            FROM users WHERE username = ?
        """, (identifier,)).fetchone()

        if not row:
            verify_password(password or "", _DUMMY_HASH, _DUMMY_SALT)  # zamanlama farkını gizle
            _register_failure(identifier, client_ip)
            return None
        if not verify_password(password or "", row["password_hash"], row["salt"], row["iterations"]):
            _register_failure(identifier, client_ip)
            return None
        if not row["is_active"]:
            raise ValueError("Hesabınız devre dışı bırakılmıştır. Lütfen yöneticiyle iletişime geçiniz.")

        _clear_failures(identifier)
        updates = {"last_login": _utcnow().isoformat()}
        if row["iterations"] < ITERATIONS:  # eski özetleri güçlendir
            updates["password_hash"], updates["salt"] = hash_password(password)
            updates["iterations"] = ITERATIONS
        sets = ", ".join(f"{k} = ?" for k in updates)
        cur.execute(f"UPDATE users SET {sets} WHERE id = ?", (*updates.values(), row["id"]))
        conn.commit()
        return _public_user(row)


# ------------------------------------------------------------------ oturumlar
def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_session(user_id: int, remember: bool = False) -> tuple[str, int]:
    """Yeni oturum oluşturur. Döndürür: (token, saniye_cinsinden_ömür)."""
    token = secrets.token_urlsafe(32)
    lifetime = timedelta(days=SESSION_DAYS_REMEMBER) if remember else timedelta(hours=SESSION_HOURS_DEFAULT)
    now = _utcnow()
    with get_db_connection() as conn:
        conn.execute("INSERT INTO sessions (token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                     (_token_hash(token), user_id, now.isoformat(), (now + lifetime).isoformat()))
        conn.commit()
    return token, int(lifetime.total_seconds())


def get_user_by_token(token: Optional[str]) -> Optional[Dict[str, Any]]:
    if not token:
        return None
    th = _token_hash(token)
    with get_db_connection() as conn:
        row = conn.execute("""
            SELECT s.expires_at, u.id, u.username, u.email, u.full_name, u.title, u.is_active
            FROM sessions s JOIN users u ON s.user_id = u.id
            WHERE s.token_hash = ?
        """, (th,)).fetchone()
        if not row:
            return None
        if row["expires_at"] < _utcnow().isoformat() or not row["is_active"]:
            conn.execute("DELETE FROM sessions WHERE token_hash = ?", (th,))
            conn.commit()
            return None
        return _public_user(row)


def delete_session(token: Optional[str]) -> bool:
    if not token:
        return False
    with get_db_connection() as conn:
        cur = conn.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))
        conn.commit()
        return cur.rowcount > 0


init_db()
