from pathlib import Path
import subprocess
import sys
import pandas as pd
import streamlit as st
from engine import HERE, load_vectors, rank, read_json, resolve

st.set_page_config(page_title="FATE-HGT · Gợi ý việc làm", layout="wide")
st.title("Gợi ý việc làm cho ứng viên")
w = st.selectbox("Window thực nghiệm", range(1,8), index=None,placeholder="Chọn W1–W7",
                 format_func=lambda i:f"W{i}")
if w is None:
    st.stop()
try:
    p = resolve(w)
    ref, folder = p["ref"], p["bundle"]
    st.caption(f"W{w} · Lịch sử ứng tuyển đến {ref['ref']} · Cuối khoảng kiểm thử {ref['end']}")
    st.caption(f"Nguồn inference: {p['source']}")
    if not (folder/"ready.json").exists():
        st.info("Lần mở đầu tiên cần dựng biểu diễn ứng viên và việc làm từ checkpoint của window này. Tiến độ chi tiết được lưu trong log.")
        if not st.button(f"Chuẩn bị mô hình W{w}",type="primary"):
            st.stop()
        log = HERE / f"prepare_w{w}.log"
        with st.spinner(f"Đang chuẩn bị W{w} trên máy local…"), log.open("w") as f:
            result = subprocess.run([sys.executable,"-u",str(HERE/"engine.py"),str(w)],stdout=f,stderr=subprocess.STDOUT)
        if result.returncode:
            st.error(f"Chuẩn bị W{w} thất bại. Log: {log}")
            st.code(log.read_text(encoding="utf-8", errors="replace")[-4000:])
            st.stop()
        p = resolve(w)
        folder = p["bundle"]

    @st.cache_resource(max_entries=1,show_spinner="Đang mở dữ liệu của window…")
    def load(folder):
        users = pd.read_parquet(folder/"users.parquet")
        jobs = pd.read_parquet(folder/"jobs.parquet")
        return users,jobs,load_vectors(folder)
    users,jobs,v = load(folder)
    if st.radio("Chọn loại ứng viên", ["Ứng viên có sẵn", "Nhập hồ sơ mới"], horizontal=True,
                key=f"profile_mode_{w}") == "Nhập hồ sơ mới":
        from cold_start import show_new_profile
        show_new_profile(w, p, users, jobs, v)
        st.stop()
    user_id = st.selectbox(f"Ứng viên W{w} ({len(users):,} người)",users.UserID.tolist(),
                           index=None,placeholder="Gõ UserID hoặc chọn trong danh sách",key=f"user_{w}")
    with st.expander("Đối chiếu với lần thực nghiệm"):
        chk = read_json(folder/"ready.json")
        st.write(f"Ứng viên tham chiếu {chk['user']} · Có {chk['matches']}/10 việc làm trùng trong hai danh sách.")
        st.dataframe(pd.DataFrame({"JobID gốc":pd.Series(chk["original"]),"Điểm gốc":pd.Series(chk["original_scores"]),
            "JobID tính lại":pd.Series(chk["actual"]),"Điểm tính lại":pd.Series(chk["scores"])}),hide_index=True)
    if user_id is not None:
        i = int(users.index[users.UserID.eq(user_id)][0])
        st.dataframe(users.iloc[[i]], hide_index=True)
        if st.button("Tính Top-10",type="primary"):
            with st.spinner("Đang truy xuất việc làm và tính điểm xếp hạng…"):
                idx,score,details = rank(v,i,ref,explain=True)
            if len(idx):
                rows = jobs.iloc[idx].copy()
                rows.insert(0,"Hạng",range(1,len(rows)+1))
                rows.insert(3,"Điểm ranking",score)
                st.dataframe(rows,hide_index=True,
                    column_config={"Điểm ranking":st.column_config.NumberColumn(format="%.4f")})
                with st.expander("Xem thành phần điểm của từng việc làm"):
                    st.caption("Mỗi đóng góp bằng Z-score × trọng số của window. Tổng năm đóng góp là điểm ranking. "
                               "Giá trị dương làm tăng điểm, giá trị âm làm giảm điểm. Các số hiển thị được làm tròn.")
                    breakdown = pd.DataFrame(details)
                    components_per_job = len(ref["weights"])
                    for column in ("JobID", "Hạng"):
                        breakdown.insert(0, column, rows[column].repeat(components_per_job).to_numpy())
                    st.dataframe(breakdown, hide_index=True, column_config={
                        col: st.column_config.NumberColumn(format="%.4f")
                        for col in ("Điểm gốc", "Z-score", "Trọng số", "Đóng góp")
                    })
                st.caption("Z-score của từng thành phần được tính trên tập việc làm truy xuất cho ứng viên này.")
            else:
                st.info("Ứng viên này không còn việc làm thỏa điều kiện sau khi lọc.")
except Exception as exc:
    st.exception(exc)