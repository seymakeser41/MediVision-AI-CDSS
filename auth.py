import os
import sqlite3
import hashlib
import hmac
import secrets
import time
from datetime import datetime, timedelta
from typing import Optional, Dict, Any

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "medivision_users.db")

# PBKDF2 Şifreleme Ayarları (NIST Standartlarına Uygun)
HASH_NAME = "sha256"
ITERATIONS = 100_000
SALT_SIZE = 16 # 16 byte = 128 bit salt
SESSION_DURATION_DAYS = 7

def get_db_connection():
    """SQLite veri tabanı bağlantısı üretir."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def hash_password(password: str, salt_hex: Optional[str] = None) -> tuple[str, str]:
    """
    Parolayı rastgele tuz (salt) ile PBKDF2-HMAC-SHA256 kullanarak şifreler.
    Düz metin parola asla saklanmaz.
    Döndürür: (password_hash_hex, salt_hex)
    """
    if salt_hex is None:
        salt_bytes = secrets.token_bytes(SALT_SIZE)
        salt_hex = salt_bytes.hex()
    else:
        salt_bytes = bytes.fromhex(salt_hex)
        
    pwd_bytes = password.encode("utf-8")
    hash_bytes = hashlib.pbkdf2_hmac(HASH_NAME, pwd_bytes, salt_bytes, ITERATIONS)
    return hash_bytes.hex(), salt_hex

def verify_password(plain_password: str, password_hash: str, salt_hex: str) -> bool:
    """Girilen parolanın veritabanındaki hash ile eşleşip eşleşmediğini zamanlama güvenli (constant-time) doğrular."""
    calculated_hash, _ = hash_password(plain_password, salt_hex)
    return hmac.compare_digest(calculated_hash, password_hash)

def init_db():
    """Veri tabanı tablolarını oluşturur ve varsayılan hekim hesabını ekler."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        
        # Kullanıcılar tablosu
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                title TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                is_active INTEGER DEFAULT 1,
                created_at TEXT NOT NULL,
                last_login TEXT
            )
        """)
        
        # Oturumlar (Sessions) tablosu
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                token TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            )
        """)
        
        # Varsayılan test/demo hekim hesabını kontrol et ve ekle
        cursor.execute("SELECT id FROM users WHERE username = 'hekim' OR username = 'admin'")
        existing = cursor.fetchone()
        if not existing:
            now_iso = datetime.utcnow().isoformat()
            
            # 1. Varsayılan Hekim Hesabı (Örnek: Dr. Şeyma Keser)
            pwd_hash, salt = hash_password("medivision123")
            cursor.execute("""
                INSERT INTO users (username, email, full_name, title, password_hash, salt, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                "hekim",
                "doktor@medivision.ai",
                "Dr. Şeyma Keser",
                "Radyoloji Uzmanı / Araştırmacı",
                pwd_hash,
                salt,
                now_iso
            ))
            
            # 2. Hoca/Jüri Test Hesabı
            juri_hash, juri_salt = hash_password("hoca123")
            cursor.execute("""
                INSERT INTO users (username, email, full_name, title, password_hash, salt, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                "hoca",
                "hoca@universite.edu.tr",
                "Prof. Dr. Tez Danışmanı",
                "Akademik Değerlendirme & Jüri",
                juri_hash,
                juri_salt,
                now_iso
            ))
            
            conn.commit()
            print("[+] [AUTH] Kullanıcı veritabanı hazırlandı ve varsayılan hekim/jüri hesapları oluşturuldu.")

def create_user(username: str, email: str, full_name: str, title: str, password: str) -> Dict[str, Any]:
    """Yeni kullanıcı kaydı oluşturur."""
    username = username.strip().lower()
    email = email.strip().lower()
    full_name = full_name.strip()
    title = title.strip() or "Araştırmacı Hekim"
    
    if len(username) < 3:
        raise ValueError("Kullanıcı adı en az 3 karakter olmalıdır.")
    if len(password) < 6:
        raise ValueError("Parola en az 6 karakter olmalıdır.")
    if "@" not in email or "." not in email:
        raise ValueError("Geçerli bir e-posta adresi giriniz.")
        
    pwd_hash, salt = hash_password(password)
    now_iso = datetime.utcnow().isoformat()
    
    with get_db_connection() as conn:
        cursor = conn.cursor()
        
        # Kullanıcı adı veya e-posta mükerrerlik kontrolü
        cursor.execute("SELECT id FROM users WHERE username = ?", (username,))
        if cursor.fetchone():
            raise ValueError("Bu kullanıcı adı zaten kullanılmaktadır.")
            
        cursor.execute("SELECT id FROM users WHERE email = ?", (email,))
        if cursor.fetchone():
            raise ValueError("Bu e-posta adresi zaten kayıtlıdır.")
            
        cursor.execute("""
            INSERT INTO users (username, email, full_name, title, password_hash, salt, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (username, email, full_name, title, pwd_hash, salt, now_iso))
        conn.commit()
        user_id = cursor.lastrowid
        
    return {
        "id": user_id,
        "username": username,
        "email": email,
        "full_name": full_name,
        "title": title
    }

def authenticate_user(identifier: str, password: str) -> Optional[Dict[str, Any]]:
    """Kullanıcı adı veya e-posta ve parola ile kimlik doğrulaması yapar."""
    identifier = identifier.strip().lower()
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT id, username, email, full_name, title, password_hash, salt, is_active
            FROM users
            WHERE username = ? OR email = ?
        """, (identifier, identifier))
        user = cursor.fetchone()
        
        if not user:
            return None
            
        if not user["is_active"]:
            raise ValueError("Hesabınız devre dışı bırakılmıştır. Lütfen yöneticiyle iletişime geçiniz.")
            
        if not verify_password(password, user["password_hash"], user["salt"]):
            return None
            
        # Son giriş tarihini güncelle
        now_iso = datetime.utcnow().isoformat()
        cursor.execute("UPDATE users SET last_login = ? WHERE id = ?", (now_iso, user["id"]))
        conn.commit()
        
        return {
            "id": user["id"],
            "username": user["username"],
            "email": user["email"],
            "full_name": user["full_name"],
            "title": user["title"]
        }

def create_session(user_id: int) -> str:
    """Kullanıcı için kriptografik olarak güvenli oturum tokenı üretir ve kaydeder."""
    token = secrets.token_hex(32) # 256-bit entropy
    created_at = datetime.utcnow()
    expires_at = created_at + timedelta(days=SESSION_DURATION_DAYS)
    
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO sessions (token, user_id, created_at, expires_at)
            VALUES (?, ?, ?, ?)
        """, (token, user_id, created_at.isoformat(), expires_at.isoformat()))
        conn.commit()
        
    return token

def get_user_by_token(token: str) -> Optional[Dict[str, Any]]:
    """Oturum tokenına göre aktif kullanıcıyı getirir. Süresi dolmuş tokenları temizler."""
    if not token:
        return None
        
    now_iso = datetime.utcnow().isoformat()
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT s.expires_at, u.id, u.username, u.email, u.full_name, u.title, u.is_active
            FROM sessions s
            JOIN users u ON s.user_id = u.id
            WHERE s.token = ?
        """, (token,))
        row = cursor.fetchone()
        
        if not row:
            return None
            
        # Süre kontrolü
        if row["expires_at"] < now_iso:
            cursor.execute("DELETE FROM sessions WHERE token = ?", (token,))
            conn.commit()
            return None
            
        if not row["is_active"]:
            return None
            
        return {
            "id": row["id"],
            "username": row["username"],
            "email": row["email"],
            "full_name": row["full_name"],
            "title": row["title"]
        }

def delete_session(token: str) -> bool:
    """Oturumu sonlandırır (Çıkış yap)."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM sessions WHERE token = ?", (token,))
        conn.commit()
        return cursor.rowcount > 0

# Modül yüklendiğinde veritabanını hazırla
init_db()

