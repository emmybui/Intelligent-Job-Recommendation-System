"""
import_sqlite.py
-----------------
Import data/cleaned/resumes_clean.csv (và jobs_clean.csv nếu có)
vào SQLite database: data/cleaned/sqlite/job_recommendation.db

Nguyên tắc:
- Không sửa các file .csv trong cleaned/.
- Nếu bảng đã tồn tại -> xóa và tạo lại (idempotent), để chạy lại
  script bao nhiêu lần cũng cho cùng 1 kết quả.

Chạy:
    python data/scripts/import_sqlite.py
(giả định chạy từ thư mục gốc job-recommendation-system/)
"""

import sqlite3
from pathlib import Path

import pandas as pd

# ----------------------------------------------------------------------
# Đường dẫn
# ----------------------------------------------------------------------
RESUMES_CSV = Path("data/cleaned/resumes_clean.csv")
JOBS_CSV = Path("data/cleaned/jobs_clean.csv")
DB_PATH = Path("data/cleaned/sqlite/job_recommendation.db")


# ----------------------------------------------------------------------
# Schema
# ----------------------------------------------------------------------
RESUMES_SCHEMA = """
CREATE TABLE IF NOT EXISTS resumes (
    resume_id INTEGER PRIMARY KEY,
    category TEXT,
    resume_text TEXT,
    clean_text TEXT
);
"""

# Schema khớp với các cột thực tế do clean_jobs.py sinh ra.
# Nếu chưa có jobs_clean.csv, script sẽ tự bỏ qua bước này.
JOBS_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id INTEGER PRIMARY KEY,
    title TEXT,
    role TEXT,
    company TEXT,
    location TEXT,
    country TEXT,
    work_type TEXT,
    company_size INTEGER,
    job_posting_date TEXT,
    experience_min_years INTEGER,
    experience_max_years INTEGER,
    salary_min_usd INTEGER,
    salary_max_usd INTEGER,
    qualifications TEXT,
    skills TEXT,
    responsibilities TEXT,
    job_description TEXT,
    benefits TEXT,
    job_text TEXT,
    clean_text TEXT
);
"""

JOBS_COLUMNS = [
    "job_id", "title", "role", "company",
    "location", "country", "work_type", "company_size",
    "job_posting_date",
    "experience_min_years", "experience_max_years",
    "salary_min_usd", "salary_max_usd",
    "qualifications", "skills", "responsibilities",
    "job_description", "benefits",
    "job_text", "clean_text",
]


# ----------------------------------------------------------------------
# Bước 1: Kết nối / tạo database
# ----------------------------------------------------------------------
def get_connection(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    print(f"[1] Đã kết nối SQLite tại: {db_path}")
    return conn


# ----------------------------------------------------------------------
# Bước 2: Tạo bảng resumes (xóa bảng cũ nếu có để tránh trùng lặp)
# ----------------------------------------------------------------------
def create_resumes_table(conn: sqlite3.Connection) -> None:
    conn.execute("DROP TABLE IF EXISTS resumes;")
    conn.execute(RESUMES_SCHEMA)
    conn.commit()
    print("[2] Đã tạo bảng resumes (schema: resume_id, category, resume_text, clean_text)")


# ----------------------------------------------------------------------
# Bước 3: Đọc resumes_clean.csv và insert vào bảng resumes
# ----------------------------------------------------------------------
def import_resumes(conn: sqlite3.Connection, csv_path: Path) -> None:
    if not csv_path.exists():
        print(f"[3] Bỏ qua: không tìm thấy {csv_path}")
        return

    df = pd.read_csv(csv_path)
    expected_cols = {"resume_id", "category", "resume_text", "clean_text"}
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột trong {csv_path}: {missing}")

    df = df[["resume_id", "category", "resume_text", "clean_text"]]
    df.to_sql("resumes", conn, if_exists="append", index=False)
    print(f"[3] Đã import {len(df)} dòng vào bảng resumes")


# ----------------------------------------------------------------------
# Bước 4 (tùy chọn): Tạo & import bảng jobs nếu jobs_clean.csv tồn tại
# ----------------------------------------------------------------------
def create_jobs_table(conn: sqlite3.Connection) -> None:
    conn.execute("DROP TABLE IF EXISTS jobs;")
    conn.execute(JOBS_SCHEMA)
    conn.commit()
    print("[4] Đã tạo bảng jobs (schema: job_id, title, job_text, clean_text)")


def import_jobs(conn: sqlite3.Connection, csv_path: Path) -> None:
    if not csv_path.exists():
        print(f"    Bỏ qua bảng jobs: không tìm thấy {csv_path}")
        return

    df = pd.read_csv(csv_path)
    missing = set(JOBS_COLUMNS) - set(df.columns)
    if missing:
        print(f"    Cảnh báo: jobs_clean.csv thiếu cột {missing}")
        print(f"    Cột hiện có: {list(df.columns)}")
        print("    -> Kiểm tra lại clean_jobs.py rồi chạy lại.")
        return

    df = df[JOBS_COLUMNS]
    df.to_sql("jobs", conn, if_exists="append", index=False)
    print(f"    Đã import {len(df)} dòng vào bảng jobs")


# ----------------------------------------------------------------------
# Bước 5: Kiểm tra lại dữ liệu vừa import
# ----------------------------------------------------------------------
def verify_import(conn: sqlite3.Connection) -> None:
    print("[5] Kiểm tra dữ liệu trong database:")
    tables = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table';"
    ).fetchall()
    for (table_name,) in tables:
        count = conn.execute(f"SELECT COUNT(*) FROM {table_name};").fetchone()[0]
        print(f"    - Bảng '{table_name}': {count} dòng")


# ----------------------------------------------------------------------
# Pipeline chính
# ----------------------------------------------------------------------
def main():
    conn = get_connection(DB_PATH)
    try:
        create_resumes_table(conn)
        import_resumes(conn, RESUMES_CSV)

        if JOBS_CSV.exists():
            create_jobs_table(conn)
            import_jobs(conn, JOBS_CSV)

        verify_import(conn)
    finally:
        conn.close()
        print("Đã đóng kết nối SQLite.")


if __name__ == "__main__":
    main()