"""
clean_jobs.py
-------------
Pipeline lam sach data/raw/jobs/job_descriptions.csv
-> data/cleaned/jobs_clean.csv

Bam sat nhu cau cua Proposal (Content-Based Filtering + Cosine Similarity,
3 lop personalization: weighted field similarity, explicit preference
filtering theo salary/location/work type, implicit feedback sau nay):

- Giu RIENG cac truong: title, role, qualifications, skills,
  responsibilities, job_description, benefits
  -> de sau nay tinh Weighted Field Similarity cho tung field,
     khong gop chung tu dau.
- Parse Experience ("5 to 15 Years") -> experience_min_years,
  experience_max_years (so, de filter/so sanh voi so nam kinh nghiem CV).
- Parse Salary Range ("$59K-$99K") -> salary_min_usd, salary_max_usd
  (so, de Explicit Preference Filtering theo luong).
- Loai bo: Preference (gioi tinh ung vien mong muon - nhay cam, khong
  thuoc pham vi de tai), Contact Person, Contact (PII, khong can cho
  recommendation), Job Portal (khong can), Company Profile (JSON long,
  khong phuc vu matching).

Nguyen tac:
- Khong sua job_descriptions.csv goc.
- Chi tao file moi trong data/cleaned/.

Chay:
    python data/scripts/clean_jobs.py
(gia dinh chay tu thu muc goc job-recommendation-system/)
"""

import re
from pathlib import Path

import pandas as pd

# ----------------------------------------------------------------------
# Duong dan
# ----------------------------------------------------------------------
RAW_PATH = Path("data/raw/jobs/job_descriptions.csv")
CLEANED_PATH = Path("data/cleaned/jobs_clean.csv")
MIN_LENGTH = 50  # do dai toi thieu cua clean_text de giu lai JD

# Proposal chi can 500-1000 JD (muc 4.3 - Research Scope and Data
# Collection). Raw co hon 160,000 dong nen phai lay mau lai, khong dung
# toan bo. Dat None neu muon giu toan bo (khong khuyen khich).
SAMPLE_SIZE = 800
RANDOM_STATE = 42  # co dinh seed de lan chay nao cung ra cung 1 tap mau

# Cac cot se bi loai bo hoan toan (khong dung cho recommendation)
DROP_COLUMNS = [
    "Preference",       # gioi tinh mong muon - nhay cam, ngoai pham vi de tai
    "Contact Person",   # PII
    "Contact",          # PII
    "Job Portal",       # khong can cho matching
    "Company Profile",  # JSON long, thong tin da co trong Company
    "latitude",
    "longitude",        # de tai khong dung khoang cach dia ly
]


# ----------------------------------------------------------------------
# Buoc 1: Doc du lieu
# ----------------------------------------------------------------------
def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"[1] Doc du lieu: {df.shape[0]} dong, {df.shape[1]} cot")
    print(f"    Cot: {list(df.columns)}")
    return df


# ----------------------------------------------------------------------
# Buoc 2: Doi ten cot ve snake_case
# ----------------------------------------------------------------------
def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={
        "Job Id": "job_id",
        "Experience": "experience_raw",
        "Qualifications": "qualifications",
        "Salary Range": "salary_range_raw",
        "location": "location",
        "Country": "country",
        "Work Type": "work_type",
        "Company Size": "company_size",
        "Job Posting Date": "job_posting_date",
        "Job Title": "title",
        "Role": "role",
        "Job Description": "job_description",
        "Benefits": "benefits",
        "skills": "skills",
        "Responsibilities": "responsibilities",
        "Company": "company",
    })
    print(f"[2] Doi ten cot -> {list(df.columns)}")
    return df


# ----------------------------------------------------------------------
# Buoc 3: Xoa cac cot khong can thiet (PII, ngoai pham vi de tai)
# ----------------------------------------------------------------------
def drop_unused_columns(df: pd.DataFrame) -> pd.DataFrame:
    existing = [c for c in DROP_COLUMNS if c in df.columns]
    df = df.drop(columns=existing)
    print(f"[3] Da xoa cac cot: {existing}")
    print(f"    Con lai: {list(df.columns)}")
    return df


# ----------------------------------------------------------------------
# Buoc 4: Kiem tra & xu ly missing value
# ----------------------------------------------------------------------
def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    print("[4] Missing value truoc khi xu ly:")
    print(df.isnull().sum().to_string())

    # Cac truong bat buoc phai co de con y nghia recommendation
    required_cols = ["title", "job_description", "skills"]
    before = len(df)
    df = df.dropna(subset=required_cols)
    print(f"    Da loai {before - len(df)} dong thieu title/job_description/skills")

    # Cac truong phu, thieu thi dien rong thay vi xoa ca dong
    optional_cols = ["role", "qualifications", "benefits", "responsibilities"]
    for col in optional_cols:
        if col in df.columns:
            df[col] = df[col].fillna("")
    return df


# ----------------------------------------------------------------------
# Buoc 5: Xoa duplicate
# ----------------------------------------------------------------------
def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    n_dup = df.duplicated(subset=["job_id"]).sum()
    print(f"[5] So dong duplicate theo job_id: {n_dup}")
    if n_dup > 0:
        df = df.drop_duplicates(subset=["job_id"])
    print(f"    Con lai: {len(df)} dong")
    return df


# ----------------------------------------------------------------------
# Buoc 6: Parse Experience ("5 to 15 Years") -> so nam min/max
#   Ly do: proposal can Explicit Preference Filtering va so sanh voi
#   so nam kinh nghiem trich xuat tu CV -> phai la so, khong the la string.
# ----------------------------------------------------------------------
def parse_experience(df: pd.DataFrame) -> pd.DataFrame:
    def extract(text):
        nums = re.findall(r"\d+", str(text))
        if len(nums) >= 2:
            return int(nums[0]), int(nums[1])
        if len(nums) == 1:
            return int(nums[0]), int(nums[0])
        return None, None

    parsed = df["experience_raw"].apply(extract)
    df["experience_min_years"] = parsed.apply(lambda x: x[0])
    df["experience_max_years"] = parsed.apply(lambda x: x[1])
    df = df.drop(columns=["experience_raw"])
    print("[6] Da parse experience_raw -> experience_min_years, experience_max_years")
    return df


# ----------------------------------------------------------------------
# Buoc 7: Parse Salary Range ("$59K-$99K") -> so USD min/max
#   Ly do: proposal can filter theo muc luong mong muon cua ung vien.
# ----------------------------------------------------------------------
def parse_salary(df: pd.DataFrame) -> pd.DataFrame:
    def extract(text):
        nums = re.findall(r"\d+", str(text))
        if len(nums) >= 2:
            return int(nums[0]) * 1000, int(nums[1]) * 1000
        if len(nums) == 1:
            return int(nums[0]) * 1000, int(nums[0]) * 1000
        return None, None

    parsed = df["salary_range_raw"].apply(extract)
    df["salary_min_usd"] = parsed.apply(lambda x: x[0])
    df["salary_max_usd"] = parsed.apply(lambda x: x[1])
    df = df.drop(columns=["salary_range_raw"])
    print("[7] Da parse salary_range_raw -> salary_min_usd, salary_max_usd")
    return df


# ----------------------------------------------------------------------
# Buoc 8: Lam sach cac truong text dang list/set bi luu thanh string
#   Benefits dang: "{'A, B, C'}" -> "A, B, C"
# ----------------------------------------------------------------------
def clean_benefits_field(df: pd.DataFrame) -> pd.DataFrame:
    def strip_wrapper(text):
        text = str(text)
        text = text.strip()
        text = re.sub(r"^\{+|\}+$", "", text)   # bo { } bao ngoai
        text = text.strip("'\"")                # bo dau nhay bao ngoai
        return text.strip()

    if "benefits" in df.columns:
        df["benefits"] = df["benefits"].apply(strip_wrapper)
    print("[8] Da lam sach dinh dang benefits (bo { } va dau nhay bao ngoai)")
    return df


# ----------------------------------------------------------------------
# Buoc 9: Ham clean text dung chung cho TF-IDF / SBERT
# ----------------------------------------------------------------------
def clean_text(text) -> str:
    text = str(text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)   # xoa ky tu dac biet
    text = re.sub(r"\s+", " ", text)           # chuan hoa khoang trang
    text = text.strip()
    return text


# ----------------------------------------------------------------------
# Buoc 10: Tao job_text (ban raw, de hien thi UI) va clean_text
#   (ban da xu ly, dua vao TF-IDF/SBERT).
#   Weighted Field Similarity se dung TRUC TIEP cac cot rieng le
#   (title, qualifications, skills, responsibilities, job_description),
#   nen o day chi can gop lai 1 lan de co ban dai dien tong quat.
# ----------------------------------------------------------------------
def build_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    text_fields = ["title", "role", "qualifications", "skills",
                   "responsibilities", "job_description", "benefits"]
    existing_fields = [c for c in text_fields if c in df.columns]

    df["job_text"] = df[existing_fields].fillna("").agg(" | ".join, axis=1)
    df["clean_text"] = df["job_text"].apply(clean_text)
    print(f"[9-10] Da tao job_text (raw, gop {existing_fields}) va clean_text")
    return df


# ----------------------------------------------------------------------
# Buoc 11: Loai JD qua ngan (dua tren clean_text)
# ----------------------------------------------------------------------
def filter_short_jobs(df: pd.DataFrame, min_length: int = MIN_LENGTH) -> pd.DataFrame:
    df["length"] = df["clean_text"].str.len()
    print("[11] Thong ke do dai clean_text:")
    print(df["length"].describe().to_string())

    before = len(df)
    df = df[df["length"] > min_length]
    print(f"     Loai {before - len(df)} JD co length <= {min_length}")
    return df


# ----------------------------------------------------------------------
# Buoc 12: Chuan hoa cac truong categorical (work_type, country, location)
# ----------------------------------------------------------------------
def normalize_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    for col in ["work_type", "country", "location"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    if "work_type" in df.columns:
        print(f"[12] work_type unique: {df['work_type'].unique()}")
    return df


# ----------------------------------------------------------------------
# Buoc 13: Lay mau (~500-1000 JD theo dung pham vi Proposal)
#   Dung stratified sampling theo work_type de tap mau van da dang
#   (khong bi lech het ve 1 loai hinh cong viec), thay vi random thuan.
# ----------------------------------------------------------------------
def sample_jobs(df: pd.DataFrame, n: int = SAMPLE_SIZE,
                 random_state: int = RANDOM_STATE) -> pd.DataFrame:
    if n is None or len(df) <= n:
        print(f"[13] Bo qua sampling: dataset da co {len(df)} dong (<= {n})")
        return df

    if "work_type" in df.columns:
        frac = n / len(df)
        # Dung method groupby().sample() co san cua pandas (KHONG dung
        # groupby().apply(lambda g: g.sample(...)) vi cach do co the lam
        # mat cot dung de group trong mot so ban pandas moi - da gap loi
        # nay thuc te: work_type bi bien mat khoi jobs_clean.csv).
        df_sampled = (
            df.groupby("work_type", group_keys=False)
              .sample(frac=frac, random_state=random_state)
        )

        if len(df_sampled) > n:
            df_sampled = df_sampled.sample(n=n, random_state=random_state)
        elif len(df_sampled) < n:
            # Sample theo ty le co the thieu vai dong do lam tron ->
            # bu them tu phan con lai cho du dung n dong.
            remaining = df.drop(df_sampled.index)
            extra = min(n - len(df_sampled), len(remaining))
            if extra > 0:
                df_sampled = pd.concat([
                    df_sampled,
                    remaining.sample(n=extra, random_state=random_state),
                ])
    else:
        df_sampled = df.sample(n=n, random_state=random_state)

    df_sampled = df_sampled.reset_index(drop=True)
    print(f"[13] Da lay mau {len(df_sampled)}/{len(df)} dong "
          f"(stratified theo work_type, random_state={random_state})")
    if "work_type" in df_sampled.columns:
        print(f"     work_type sau sample: "
              f"{df_sampled['work_type'].value_counts().to_dict()}")
    return df_sampled


# ----------------------------------------------------------------------
# Buoc 14: Xoa cot helper (length) va sap xep lai thu tu cot
# ----------------------------------------------------------------------
def finalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=["length"])

    ordered_cols = [
        "job_id", "title", "role", "company",
        "location", "country", "work_type", "company_size",
        "job_posting_date",
        "experience_min_years", "experience_max_years",
        "salary_min_usd", "salary_max_usd",
        "qualifications", "skills", "responsibilities",
        "job_description", "benefits",
        "job_text", "clean_text",
    ]
    missing = [c for c in ordered_cols if c not in df.columns]
    if missing:
        print(f"[14] CANH BAO: cac cot sau bi thieu va se KHONG co trong "
              f"file cuoi cung: {missing}")
    ordered_cols = [c for c in ordered_cols if c in df.columns]
    df = df[ordered_cols]

    print("[14] 5 dong dau sau khi clean:")
    print(df.head().to_string())
    return df


# ----------------------------------------------------------------------
# Buoc 14: Luu file
# ----------------------------------------------------------------------
def save_data(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[15] Da luu {len(df)} dong -> {path}")


# ----------------------------------------------------------------------
# Pipeline chinh
# ----------------------------------------------------------------------
def main():
    df = load_data(RAW_PATH)
    df = rename_columns(df)
    df = drop_unused_columns(df)
    df = handle_missing(df)
    df = drop_duplicates(df)
    df = parse_experience(df)
    df = parse_salary(df)
    df = clean_benefits_field(df)
    df = build_text_columns(df)
    df = filter_short_jobs(df)
    df = normalize_categoricals(df)
    df = sample_jobs(df)
    df = finalize_columns(df)
    save_data(df, CLEANED_PATH)


if __name__ == "__main__":
    main()