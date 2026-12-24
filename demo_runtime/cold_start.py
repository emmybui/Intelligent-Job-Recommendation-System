"""Gợi ý theo nội dung cho hồ sơ nhập trực tiếp, chưa có lịch sử ứng tuyển."""
import html
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import streamlit as st

from engine import SPEC, function_source


PROFILE_FIELDS = (
    "City", "State", "Country", "ZipCode", "DegreeType", "Major", "GraduationDate",
    "WorkHistoryCount", "TotalYearsExperience", "CurrentlyEmployed", "ManagedOthers",
    "ManagedHowMany",
)
SEMANTIC_FIELDS = (
    "DegreeType", "Major", "City", "State", "Country", "TotalYearsExperience",
    "CurrentlyEmployed", "ManagedOthers",
)


def profile_text(row, history):
    # Giữ nguyên mẫu văn bản stage 12. Mỗi lần gửi có namespace riêng theo hồ sơ.
    scope = {"pd": pd, "html": html, "re": re}
    exec(function_source(12, "clean_text"), scope)
    clean = scope["clean_text"]
    titles = [clean(line) for line in history.splitlines()]
    titles = [title for title in titles if title][:SPEC["cfg"]["max_history_titles"]]
    if not titles and not any(clean(row.get(k, "")) for k in SEMANTIC_FIELDS):
        raise ValueError("Hãy nhập ít nhất một thông tin dùng để so khớp, như ngành học, địa điểm hoặc chức danh.")
    scope["history_text_map"] = {row["UserID"]: " | ".join(titles)}
    exec(function_source(12, "build_user_text"), scope)
    return scope["build_user_text"](row)


@st.cache_resource(max_entries=1, show_spinner=False)
def cold_encoder(checkpoint, bundle_version):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(checkpoint, device="cpu")
    model.max_seq_length = SPEC["cfg"]["max_seq_length"]
    return model


def rank_profile(vectors, query):
    pool = vectors["pool"]
    embeddings = vectors["job_semantic"]
    scores = np.empty(len(pool), dtype=np.float32)
    for start in range(0, len(pool), 8192):
        batch = pool[start:start + 8192]
        scores[start:start + len(batch)] = embeddings[batch] @ query
    if not np.isfinite(scores).all():
        raise ValueError("Vector hồ sơ hoặc tin tuyển dụng có giá trị không hợp lệ.")
    order = np.argsort(-scores, kind="stable")[:10]
    return pool[order], scores[order]


def show_new_profile(window, paths, users, jobs, vectors):
    st.subheader("Hồ sơ ứng viên mới")
    st.caption("Cold-start · Xếp hạng theo độ tương đồng nội dung SBERT với các việc trong khoảng kiểm thử. "
               "Hồ sơ chỉ dùng cho lượt demo. Có thể nhập bằng tiếng Anh như dữ liệu thực nghiệm.")
    schema = pq.read_schema(paths["data"] / "users.parquet")
    fields = dict.fromkeys((*PROFILE_FIELDS, *schema.names))
    row = {"UserID": int(users.UserID.max()) + 1, "WindowID": window, "Split": "Demo"}
    st.write(f"UserID tạm trong W{window}: {row['UserID']} · WindowID: {window} · Split: Demo")
    with st.form(f"cold_profile_w{window}"):
        cols = st.columns(2)
        for i, field in enumerate(f for f in fields if f not in row):
            column = cols[i % 2]
            key = f"cold_w{window}_{field}"
            if field in ("CurrentlyEmployed", "ManagedOthers"):
                value = column.selectbox(field, ["Yes", "No"], index=None, key=key)
            elif field in ("WorkHistoryCount", "ManagedHowMany"):
                value = column.number_input(field, min_value=0, value=None, step=1, key=key)
            elif field == "TotalYearsExperience":
                value = column.number_input(field, min_value=0.0, value=None, step=0.5, key=key)
            else:
                value = column.text_input(field, key=key)
            row[field] = "" if value is None else str(value).strip()
        history = st.text_area("Chức danh từng làm, mỗi dòng một chức danh, mới nhất trước",
                               help="SBERT dùng tối đa 8 chức danh đầu tiên.", key=f"cold_history_w{window}")
        st.caption("SBERT dùng ngành học, bằng cấp, địa điểm, số năm kinh nghiệm, tình trạng việc làm, "
                   "kinh nghiệm quản lý và lịch sử chức danh. Các trường còn lại là thông tin hồ sơ.")
        submit = st.form_submit_button("Tính Top-10 cho hồ sơ mới", type="primary")
    if not submit:
        return
    try:
        text = profile_text(row, history)
    except ValueError as exc:
        st.warning(str(exc))
        return
    with st.spinner("Đang mã hóa hồ sơ và tìm việc phù hợp…"):
        model = cold_encoder(str(paths["sbert"]), str(paths["bundle"]))
        query = model.encode([text], normalize_embeddings=True, convert_to_numpy=True,
                             show_progress_bar=False)[0]
        idx, scores = rank_profile(vectors, query)
    if not len(idx):
        st.info("Window này không có việc làm thỏa điều kiện thời gian.")
        return
    result = jobs.iloc[idx].copy()
    result.insert(0, "Hạng", range(1, len(result) + 1))
    result.insert(3, "Điểm cosine SBERT", scores)
    st.dataframe(result, hide_index=True,
                 column_config={"Điểm cosine SBERT": st.column_config.NumberColumn(format="%.4f")})
    st.caption("Điểm ranking của hồ sơ mới bằng điểm cosine SBERT (trọng số 1). Điểm cosine càng cao thì nội dung hồ sơ và tin tuyển dụng càng gần nhau. "
               "Các chỉ số FATE-HGT trong phần thực nghiệm đánh giá luồng ứng viên có sẵn.")
