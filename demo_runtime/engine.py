"""Khôi phục đặc trưng theo window và tính điểm khi người dùng yêu cầu."""
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "pipeline.json").read_text(encoding="utf-8"))
ROOT = HERE.parent
PATHS = SPEC["paths"]
COMPONENTS = ("fused", "semantic", "graph", "location", "lifecycle")

def checked(ok, message):
    if not ok:
        raise ValueError(message)

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def resolve(w):
    checked(type(w) is int and 1 <= w <= 7, f"WindowID không hợp lệ: {w}")
    group = "123" if w <= 3 else "4567"
    data = ROOT / "data" / "processed"
    models = ROOT / PATHS["models"]
    output = ROOT / PATHS["output"] / f"window_{w}"
    cache = ROOT / PATHS["cache"]
    ref = SPEC["runs"][str(w)]
    checked(not (data / ".eda_in_progress").exists(), f"EDA đang chạy: {data}")
    checked(SPEC.get("allow_legacy", False), "Xác nhận dữ liệu/protocol gốc rồi đặt ALLOW_LEGACY_CHECKPOINTS=True tại A và chạy lại notebook.")
    checked((output / "window_run_summary.json").is_file(), f"Thiếu kết quả W{w}: {output / 'window_run_summary.json'}")
    summary = read_json(output / "window_run_summary.json")
    manifest = (data / "data_manifest.json").read_bytes()
    signature = hashlib.sha256(manifest + json.dumps(SPEC["cfg"], sort_keys=True).encode()).hexdigest()
    # Manifest sau khi gộp không có cùng hash với hai sample cũ.
    # Không coi chữ ký mới là bằng chứng tương thích với checkpoint cũ.
    checked((summary["window_id"], summary["seed"], summary["status"]) == (w,42,"COMPLETED"), f"W{w}: sai lần chạy")
    checked(all(pd.Timestamp(summary[k]) == pd.Timestamp(ref[r]) for k,r in [("ref_time","ref"),("test_end","end")]), f"W{w}: sai mốc thời gian")
    saved = pd.read_csv(output / "temporal_split_actual.csv").iloc[0]
    checked(int(saved.WindowID) == w and pd.Timestamp(saved.REF_TIME) == pd.Timestamp(ref["ref"])
            and pd.Timestamp(saved.TEST_END) == pd.Timestamp(ref["end"])
            and (int(saved.Train_apps), int(saved.Test_apps)) == (ref["train"],ref["test"]), f"W{w}: temporal_split_actual.csv lệch log")
    checked(summary["final_reranker"] == "linear" and summary["selected_retrieval_m"] == ref["m"]
            and set(summary["linear_weights_zscored"]) == set(COMPONENTS)
            and all(np.isclose(summary["linear_weights_zscored"][k],ref["weights"][k]) for k in COMPONENTS), f"W{w}: cấu hình M3 lệch log")
    sbert = models / f"sbert_fate_window_{w}"
    m1 = models / "fate_hgt" / f"fate_hgt_sample_w{w}_seed42_best.pt"
    m2 = models / "fusion" / f"adaptive_fusion_sample_w{w}_best_{ref['mode']}.pt"
    for key, expected in [("sbert_checkpoint",sbert),("m1_checkpoint",m1),("fusion_checkpoint",m2),("output_dir",output)]:
        # Chỉ kiểm tra tên cuối; đường dẫn tuyệt đối cũ có thể là Colab hoặc Windows.
        actual = str(summary[key]).replace(chr(92), "/").rstrip("/").split("/")[-1]
        checked(actual == expected.name, f"W{w}: {key} sai tên: {summary[key]}")
    files = [data / f"{t}.parquet" for t in ("users","jobs","apps","user_history","window_dates")]
    files += [m1,m2,sbert/"modules.json", *sorted(p for p in sbert.rglob("*") if p.is_file())]
    fingerprint = hashlib.sha256((signature + json.dumps(summary,sort_keys=True) + (HERE/"engine.py").read_text(encoding="utf-8")
                    + json.dumps(SPEC["stages"],sort_keys=True)).encode())
    for path in files:
        stat = path.stat()
        checked(stat.st_size > 0, f"File rỗng: {path}")
        fingerprint.update(str((path.relative_to(ROOT).as_posix(),stat.st_size,stat.st_mtime_ns)).encode())
    base = ROOT / PATHS["build"] / f"window_{w}"
    bundle = base / fingerprint.hexdigest()[:20]
    result = dict(w=w,data=data,models=models,output=output,group=group,ref=ref,summary=summary,
                sbert=sbert,m1=m1,m2=m2,semantic=[],bundle=bundle,source="rebuild")
    # Existing builds may have the old fingerprint from Colab. Validate contents before reuse.
    candidates = [bundle, base] + sorted(p for p in base.glob("*") if p.is_dir() and not p.name.startswith("."))
    errors = []
    for folder in dict.fromkeys(candidates):
        if not (folder/"ready.json").is_file():
            continue
        try:
            validate_bundle(folder,result)
            result.update(bundle=folder,source="existing build")
            return result
        except Exception as exc:
            errors.append(f"{folder.name}: {exc}")
    if errors:
        print(f"W{w}: build cũ không đạt kiểm tra: {'; '.join(errors)}",flush=True)
    # Never overwrite an invalid existing bundle.
    if bundle.exists():
        i = 1
        while (base / f"{bundle.name}-rebuild-{i}").exists():
            i += 1
        result["bundle"] = base / f"{bundle.name}-rebuild-{i}"
    for name in ("user", "job"):
        filename = f"{name}_semantic_sample_w{w}_{ref['cache']}.pt"
        matches = sorted(cache.rglob(filename))
        checked(len(matches) <= 1, f"W{w}: có nhiều bản {filename}; chỉ giữ một bản đã xác minh")
        result["semantic"].append(matches[0] if matches else None)
    result["source"] = "original cache" if all(result["semantic"]) else "encode missing cache from SBERT"
    return result


def validate_bundle(folder,p):
    w,ref = p["w"],p["ref"]
    chk = read_json(folder/"ready.json")
    checked(chk["window"] == w and chk["user"] == ref["example_user"] and chk["original"] == ref["example_jobs"]
            and np.allclose(chk["original_scores"],ref["example_scores"],atol=1e-4),f"W{w}: ready.json khác thực nghiệm")
    saved = pd.read_csv(folder/"temporal_split_actual.csv").iloc[0]
    checked(int(saved.WindowID)==w and pd.Timestamp(saved.REF_TIME)==pd.Timestamp(ref["ref"])
            and pd.Timestamp(saved.TEST_END)==pd.Timestamp(ref["end"])
            and (int(saved.Train_apps),int(saved.Test_apps))==(ref["train"],ref["test"]),f"W{w}: audit build lệch")
    users,jobs = (pd.read_parquet(folder/f"{name}s.parquet") for name in ("user","job"))
    for name,df,col in [("user",users,"UserID"),("job",jobs,"JobID")]:
        current = pd.read_parquet(p["data"]/f"{name}s.parquet",columns=[col],filters=[("WindowID","==",w)])
        checked(df[col].is_unique and df[col].notna().all() and df[col].tolist()==current[col].tolist(),f"W{w}: thứ tự {col} khác EDA")
    v = load_vectors(folder)
    for name,df in [("user",users),("job",jobs)]:
        for suffix in ("semantic","graph","fused"):
            a=v[f"{name}_{suffix}"]
            checked(a.ndim==2 and a.shape[0]==len(df) and a.shape[1]>0,f"W{w}: sai shape {name}_{suffix}")
        checked(v[f"{name}_city"].shape==(len(df),),f"W{w}: city shape")
    for suffix in ("semantic","graph","fused"):
        checked(v[f"user_{suffix}"].shape[1]==v[f"job_{suffix}"].shape[1],f"W{w}: dimension {suffix}")
    checked(v["lifecycle"].shape==(len(jobs),),"lifecycle shape")
    for key in ("pool","seen"):
        a=v[key]
        checked(a.ndim==1 and np.issubdtype(a.dtype,np.integer) and ((a>=0)&(a<len(jobs))).all(),f"W{w}: sai chỉ số {key}")
    off=v["offsets"]
    checked(off.shape==(len(users)+1,) and np.issubdtype(off.dtype,np.integer) and off[0]==0 and off[-1]==len(v["seen"]) and (np.diff(off)>=0).all(),f"W{w}: offsets lỗi")
    ui=int(users.index[users.UserID.eq(ref["example_user"])][0])
    idx,scores=rank(v,ui,ref)
    ids=jobs.JobID.iloc[idx].astype(int).tolist()
    checked(ids==chk["actual"] and np.allclose(scores,chk["scores"],rtol=1e-4,atol=1e-4),f"W{w}: không tái hiện được ranking đã lưu trong build")
    checked(int(chk["matches"])==len(set(ids)&set(ref["example_jobs"])),f"W{w}: số job đối chiếu sai")


def run_stage(c, n):
    exec(compile(SPEC["stages"][str(n)], f"FATE_stage_{n}.py", "exec"), c)

def function_source(stage, name):
    src = SPEC["stages"][str(stage)]
    node = next(n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name == name)
    return ast.get_source_segment(src,node)

def representation(w, dest, p):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sentence_transformers import SentenceTransformer
    from threadpoolctl import threadpool_limits
    cfg = dict(SPEC["cfg"], window_id=w, custom_ref_time_by_window={w:p["ref"]["ref"]})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c = dict(CFG=cfg, SEED=42, DATA_DIR=p["data"], DEVICE=device, WINDOW_ID=w,
             OUTPUT_DIR=dest, Path=Path, np=np,pd=pd,torch=torch,nn=nn,F=F,re=re,display=lambda *a: None)
    torch.manual_seed(42)
    run_stage(c,8)
    for key in ("users_df","jobs_df","apps_df","user_history_df"):
        checked(set(c[key].WindowID.unique()) == {w}, f"W{w}: {key} chứa sai WindowID")
    run_stage(c,10)
    checked(pd.Timestamp(c["TEST_END"]) == pd.Timestamp(p["ref"]["end"])
            and int(c["train_mask_audit"].sum()) == p["ref"]["train"]
            and int(c["test_mask_audit"].sum()) == p["ref"]["test"],f"W{w}: parquet chia khác lần chạy gốc")
    users,jobs = c["users_df"],c["jobs_df"]
    for df,idcol in [(users,"UserID"),(jobs,"JobID")]:
        checked(df[idcol].is_unique and df[idcol].notna().all(),f"{idcol} trùng hoặc thiếu")
    c["sbert_model"] = SentenceTransformer(str(p["sbert"]),device=str(device))
    c["sbert_model"].max_seq_length = cfg["max_seq_length"]
    import html
    c["html"] = html
    for stage,name in [(12,"clean_text"),(17,"encode_text_list")]:
        exec(function_source(stage,name),c)
    if not all(p["semantic"]):
        # Reuse the exact text preparation from Train stage 12, without loading the base model.
        text_stage = SPEC["stages"]["12"].split("sbert_model = SentenceTransformer(",1)[0]
        exec(compile(text_stage,"FATE_stage_12_text.py","exec"),c)
    for path,df,idcol,name in zip(p["semantic"],(users,jobs),("UserID","JobID"),("user","job")):
        if path is not None:
            saved = torch.load(path,map_location="cpu",weights_only=True)
            checked(saved["ids"] == df[idcol].tolist(), f"W{w}: thứ tự {idcol} lệch cache")
            emb = saved["embeddings"].float()
            del saved
        else:
            print(f"W{w}: tái tạo {name} semantic từ SBERT đã fine-tune (không train)",flush=True)
            emb = c["encode_text_list"](c["sbert_model"],df[f"{name.capitalize()}Text"],batch_size=cfg["sbert_batch_size"])
            # Original semantic caches store FP16; match their precision for demo reconstruction.
            emb = emb.half().float()
        checked(emb.ndim==2 and emb.shape[0]==len(df) and emb.shape[1]==c["sbert_model"].get_sentence_embedding_dimension(),f"W{w}: embedding shape sai")
        c[f"{name}_semantic_embeddings"] = emb
    with threadpool_limits(limits=1, user_api="blas"):
        run_stage(c,20)
    for n in (23,25,27,29,31):
        run_stage(c,n)
    graph = c["data"].to(device)
    encoder = c["FATEHGTEncoder"]({nt:graph[nt].x.shape[1] for nt in graph.node_types},
          graph.metadata(), hidden_dim=cfg["hgt_hidden_dim"], heads=cfg["hgt_num_heads"],
          num_layers=cfg["hgt_num_layers"],temporal_dim=cfg["temporal_dim"],dropout=cfg["hgt_dropout"]).to(device)
    best = torch.load(p["m1"],map_location="cpu",weights_only=False)
    checked((best["window_id"],best["seed"],best["data_tag"])==(w,42,"sample"),f"W{w}: sai checkpoint M1")
    encoder.load_state_dict(best["model_state_dict"],strict=True)
    del best
    encoder.eval()
    with torch.no_grad():
        out = encoder(graph.x_dict,graph.edge_index_dict,{et:graph[et].time_attr for et in graph.edge_types})
    del encoder,graph
    c.pop("data")
    run_stage(c,38)
    fusion = torch.load(p["m2"],map_location="cpu",weights_only=False)
    checked((fusion["window_id"],fusion["mode"]) == (w,p["ref"]["mode"]),f"W{w}: sai checkpoint M2")
    for name in ("user","job"):
        sem,graph_vec = c[name+"_semantic_embeddings"].to(device),out[name]
        model = c["fusion_"+name]
        model.load_state_dict(fusion["fusion_"+name],strict=True)
        model.score_mode = fusion["mode"]
        model.eval()
        with torch.no_grad():
            fused,_ = model(sem,graph_vec)
            for suffix,vector in [("fused",fused),("graph",F.normalize(graph_vec,dim=-1)),("semantic",F.normalize(sem,dim=-1))]:
                np.save(dest/f"{name}_{suffix}.npy",vector.cpu().numpy(),allow_pickle=False)
    # Chronology and feasibility use the same two masks as the training notebook.
    pool = torch.nonzero(c["job_feasible_test_window"]).flatten().cpu().numpy()
    seen = c["app_edges_df"][["src","dst"]].sort_values(["src","dst"])
    checked((c["app_edges_df"]["ApplicationDate"] <= c["REF_TIME"]).all(),f"W{w}: cạnh tương lai")
    np.save(dest/"pool.npy",pool)
    counts = np.bincount(seen.src.to_numpy(dtype=int),minlength=len(users))
    np.save(dest/"offsets.npy",np.r_[0,counts.cumsum()])
    np.save(dest/"seen.npy",seen.dst.to_numpy(dtype=np.int64))
    epoch = pd.Timestamp("1970-01-01")
    remaining = (((jobs.EndDate-epoch).dt.total_seconds()/86400).to_numpy(dtype=float)
                 - (c["REF_TIME"]-epoch).total_seconds()/86400)
    remaining = np.nan_to_num(remaining,nan=0.).clip(min=0)
    cap = np.quantile(remaining,.95) if np.any(remaining>0) else 1.
    np.save(dest/"lifecycle.npy",(remaining/(cap if cap>0 else 1.)).clip(0,1).astype("float32"))
    for df,name in [(users,"user"),(jobs,"job")]:
        np.save(dest/f"{name}_city.npy",df.LocationKey.map(c["location2idx"]).fillna(-1).to_numpy(dtype=np.int64))
    usercols = [k for k in ("UserID","City","State","Major","DegreeType","TotalYearsExperience") if k in users]
    users[usercols].reset_index(drop=True).to_parquet(dest/"users.parquet",index=False)
    jobs[["JobID","Title","City","State","StartDate","EndDate"]].reset_index(drop=True).to_parquet(dest/"jobs.parquet",index=False)

def load_vectors(folder):
    return {p.stem:np.load(p,mmap_mode="r",allow_pickle=False) for p in folder.glob("*.npy")}

def rank(v,u,ref, *, explain=False):
    # Chunked dot products avoid copying the whole pool into RAM on every click.
    pool = v["pool"]
    scores = np.empty(len(pool),dtype=np.float32)
    for i in range(0,len(pool),8192):
        part = pool[i:i+8192]
        scores[i:i+len(part)] = v["job_fused"][part] @ v["user_fused"][u]
    seen = v["seen"][v["offsets"][u]:v["offsets"][u+1]]
    allowed = np.flatnonzero(~np.isin(pool,seen))
    if not len(allowed):
        empty = (np.empty(0,dtype=int), np.empty(0,dtype=np.float32))
        return (*empty, []) if explain else empty
    best = allowed[np.argsort(-scores[allowed],kind="stable")[:ref["m"]]]
    cand = pool[best]
    uc = v["user_city"][u]
    raw = np.column_stack([v["job_"+k][cand] @ v["user_"+k][u] for k in COMPONENTS[:3]]
                          + [((uc>=0)&(v["job_city"][cand]==uc)).astype("float32"),v["lifecycle"][cand]])
    # Preserve the column-wise reduction layout of linear_components in stage 41.
    z = zscore_cols(np.ascontiguousarray(raw.T).T)
    final = z @ np.asarray([ref["weights"][k] for k in COMPONENTS],dtype=np.float32)
    checked(np.isfinite(final).all(),"Điểm xếp hạng không hữu hạn")
    ix = np.argsort(-final,kind="stable")[:10]
    if explain:
        details = []
        for position in ix:
            for col, name in enumerate(COMPONENTS):
                weight = ref["weights"][name]
                details.append({
                    "Thành phần": name, "Điểm gốc": raw[position, col],
                    "Z-score": z[position, col], "Trọng số": weight,
                    "Đóng góp": z[position, col] * np.float32(weight),
                })
        return cand[ix], final[ix], details
    return cand[ix],final[ix]

exec(function_source(41,"zscore_cols"))

def prepare(w):
    import shutil
    from filelock import FileLock
    p = resolve(w)
    final = p["bundle"]
    final.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(HERE/f"prepare_{w}.lock"), timeout=3600):
        if (final/"ready.json").is_file():
            return final
        tmp = Path(tempfile.mkdtemp(prefix=".building-",dir=final.parent))
        try:
            representation(w,tmp,p)
            ref = p["ref"]
            users = pd.read_parquet(tmp/"users.parquet")
            jobs = pd.read_parquet(tmp/"jobs.parquet")
            ui = users.index[users.UserID.eq(ref["example_user"])][0]
            idx,scores = rank(load_vectors(tmp),int(ui),ref)
            ids = jobs.JobID.iloc[idx].astype(int).tolist()
            check = dict(window=w,user=ref["example_user"],matches=len(set(ids)&set(ref["example_jobs"])),
                         actual=ids,original=ref["example_jobs"],scores=scores.tolist(),original_scores=ref["example_scores"])
            (tmp/"ready.json").write_text(json.dumps(check))
            validate_bundle(tmp,p)
            tmp.rename(final)
        finally:
            if tmp.exists(): shutil.rmtree(tmp)
    return final

if __name__ == "__main__":
    print(prepare(int(sys.argv[1])),flush=True)