"""
Pipeline làm sạch data/raw/resumes/Resume.csv -> data/cleaned/resumes_clean.csv

Nguyên tắc:
- Không sửa Resume.csv gốc.
- Chỉ tạo file mới trong data/cleaned/.

Kết quả cuối cùng có 4 cột:
    resume_id, category, resume_text, clean_text

Chạy:
    python data/scripts/clean_resumes.py
(giả định chạy từ thư mục gốc job-recommendation-system/)
"""
import re
from pathlib import Path

import pandas as pd

RAW_PATH = Path("data/raw/resumes/Resume.csv")
CLEANED_PATH = Path("data/cleaned/resumes_clean.csv")
MIN_LENGTH = 100  # độ dài tối thiểu của clean_text để giữ lại resume

# ----------------------------------------------------------------------
# Bước 1: Đọc dữ liệu
# ----------------------------------------------------------------------
def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"[1] Đọc dữ liệu: {df.shape[0]} dòng, {df.shape[1]} cột")
    print(f"    Cột: {list(df.columns)}")
    return df


# ----------------------------------------------------------------------
# Bước 2: Đổi tên cột (snake_case, thống nhất với SQLite sau này)
# ----------------------------------------------------------------------
def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={
        "ID": "resume_id",
        "Resume_str": "resume_text",
        "Resume_html": "resume_html",
        "Category": "category",
    })
    print(f"[2] Đổi tên cột -> {list(df.columns)}")
    return df


# ----------------------------------------------------------------------
# Bước 3: Xóa cột resume_html (không cần cho TF-IDF/SBERT)
# ----------------------------------------------------------------------
def drop_html_column(df: pd.DataFrame) -> pd.DataFrame:
    if "resume_html" in df.columns:
        df = df.drop(columns=["resume_html"])
    print(f"[3] Xóa resume_html -> còn cột: {list(df.columns)}")
    return df


# ----------------------------------------------------------------------
# Bước 4: Kiểm tra & xử lý missing value
# ----------------------------------------------------------------------
def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    print("[4] Missing value trước khi xử lý:")
    print(df.isnull().sum().to_string())
    before = len(df)
    df = df.dropna(subset=["resume_text"])
    print(f"    Đã loại {before - len(df)} dòng resume_text rỗng")
    return df


# ----------------------------------------------------------------------
# Bước 5: Xóa duplicate
# ----------------------------------------------------------------------
def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    n_dup = df.duplicated().sum()
    print(f"[5] Số dòng duplicate: {n_dup}")
    if n_dup > 0:
        df = df.drop_duplicates()
    print(f"    Còn lại: {len(df)} dòng")
    return df


# ----------------------------------------------------------------------
# Bước 6-9: Hàm clean text dùng chung
#   - lowercase
#   - xóa ký tự đặc biệt (giữ chữ + số)
#   - chuẩn hóa khoảng trắng / xuống dòng
# ----------------------------------------------------------------------
def clean_text(text) -> str:
    text = str(text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)   # xóa ký tự đặc biệt
    text = re.sub(r"\s+", " ", text)           # gộp khoảng trắng/xuống dòng
    text = text.strip()
    return text


def add_clean_text_column(df: pd.DataFrame) -> pd.DataFrame:
    df["clean_text"] = df["resume_text"].apply(clean_text)
    print("[6-9] Đã tạo cột clean_text (lowercase, bỏ ký tự đặc biệt, chuẩn hóa khoảng trắng)")
    return df


# ----------------------------------------------------------------------
# Bước 10: Loại resume quá ngắn (dựa trên clean_text)
# ----------------------------------------------------------------------
def filter_short_resumes(df: pd.DataFrame, min_length: int = MIN_LENGTH) -> pd.DataFrame:
    df["length"] = df["clean_text"].str.len()
    print("[10] Thống kê độ dài clean_text:")
    print(df["length"].describe().to_string())

    before = len(df)
    df = df[df["length"] > min_length]
    print(f"     Loại {before - len(df)} resume có length <= {min_length}")
    return df


# ----------------------------------------------------------------------
# Bước 11: Chuẩn hóa category
# ----------------------------------------------------------------------
def normalize_category(df: pd.DataFrame) -> pd.DataFrame:
    print(f"[11] Category trước chuẩn hóa: {df['category'].unique()}")
    df["category"] = df["category"].str.strip().str.upper()
    print(f"     Category sau chuẩn hóa: {df['category'].unique()}")
    return df


# ----------------------------------------------------------------------
# Bước 12: Xóa cột length (chỉ dùng tạm ở bước 10)
# ----------------------------------------------------------------------
def drop_helper_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=["length"])
    return df


# ----------------------------------------------------------------------
# Bước 13: Sắp xếp lại cột theo đúng thứ tự mong muốn & kiểm tra
# ----------------------------------------------------------------------
def finalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df[["resume_id", "category", "resume_text", "clean_text"]]
    print("[13] 5 dòng đầu sau khi clean:")
    print(df.head().to_string())
    return df


# ----------------------------------------------------------------------
# Bước 14: Lưu file
# ----------------------------------------------------------------------
def save_data(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[14] Đã lưu {len(df)} dòng -> {path}")


# ----------------------------------------------------------------------
# Pipeline chính
# ----------------------------------------------------------------------
def main():
    df = load_data(RAW_PATH)
    df = rename_columns(df)
    df = drop_html_column(df)
    df = handle_missing(df)
    df = drop_duplicates(df)
    df = add_clean_text_column(df)
    df = filter_short_resumes(df)
    df = normalize_category(df)
    df = drop_helper_columns(df)
    df = finalize_columns(df)
    save_data(df, CLEANED_PATH)


if __name__ == "__main__":
    main()