import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent

# ====== 配置 ======
FEAT_IDX = 138
TOP_K = 50

OUT_BASE = PROJECT_ROOT / "outputs" / "per_dim_v3"
V3_DIR   = PROJECT_ROOT / "outputs" / "features_v3"
LABEL_CSV = PROJECT_ROOT / "data" / "vbench" / "labels" / "video_labels.csv"

# 你要的“标签也要符合才行”
REQ_MS_LABEL = "good"
REQ_SC_LABEL = "poor"
# 可选：如果你也想加上 DD 约束，就取消注释并设置
# REQ_DD_LABEL = "poor"  # 或 "good"
# ==================

def pick_row_for_path(g: pd.DataFrame) -> pd.Series:
    """
    处理同一路径可能出现多行（不同模型/重复记录）：
    规则：优先选择 MS/SC 标签都非空的行；否则取第一行。
    你也可以改成按 model 选择某个特定模型。
    """
    # 标签列名
    cols = ["motion_smoothness_label", "subject_consistency_label", "dynamics_degree_label"]
    for c in cols:
        if c not in g.columns:
            g[c] = None

    # 优先：MS+SC 都非空
    mask = g["motion_smoothness_label"].notna() & g["subject_consistency_label"].notna()
    if mask.any():
        return g[mask].iloc[0]
    return g.iloc[0]


# 1) load train features + paths
X = np.load(V3_DIR / "train_features.npy")
with open(V3_DIR / "train_paths.txt") as f:
    paths = [line.strip().replace("\\", "/") for line in f if line.strip()]

assert X.shape[0] == len(paths), f"features rows {X.shape[0]} != paths {len(paths)}"

# 2) load labels (保留多行，稍后 groupby)
df = pd.read_csv(LABEL_CSV)
df["video_path"] = df["video_path"].astype(str).str.replace("\\", "/", regex=False)

# 3) load thresholds for MS and SC
thr_ms = float(np.load(OUT_BASE / "motion_smoothness" / "thresholds.npy")[FEAT_IDX])
thr_sc = float(np.load(OUT_BASE / "subject_consistency" / "thresholds.npy")[FEAT_IDX])

print(f"f{FEAT_IDX} thresholds: MS={thr_ms:.6f}  SC={thr_sc:.6f}")

# 4) build per-path label lookup with robust row selection
label_by_path = {}
for p, g in df.groupby("video_path", sort=False):
    label_by_path[p] = pick_row_for_path(g)

rows = []
for i, p in enumerate(paths):
    if p not in label_by_path:
        continue

    row = label_by_path[p]
    ms_label = row.get("motion_smoothness_label", None)
    sc_label = row.get("subject_consistency_label", None)
    dd_label = row.get("dynamics_degree_label", None)

    # 标签必须同时满足（这就是你要的“标签也要符合才行”）
    if ms_label != REQ_MS_LABEL or sc_label != REQ_SC_LABEL:
        continue

    # 可选：加入 DD 标签约束
    # if dd_label != REQ_DD_LABEL:
    #     continue

    val = float(X[i, FEAT_IDX])

    # 同一视频同时满足：MS inactive & SC active
    ms_inactive = val <= thr_ms
    sc_active   = val >  thr_sc

    if ms_inactive and sc_active:
        # 典型程度：离两个阈值都远更典型（band 中心更好）
        margin = min(thr_ms - val, val - thr_sc)  # 两边都为正才会进来
        rows.append({
            "video_path": p,
            "ms_label": ms_label,
            "sc_label": sc_label,
            "dd_label": dd_label,
            f"f{FEAT_IDX}_value": val,
            "thr_ms": thr_ms,
            "thr_sc": thr_sc,
            "ms_state": "inactive",
            "sc_state": "active",
            "margin": margin,
        })

# sort by margin desc
rows.sort(key=lambda r: -r["margin"])

print(f"\nFound {len(rows)} videos satisfying ALL conditions (feature + GT labels).\n")

for r in rows[:min(TOP_K, len(rows))]:
    print(
        f"{r['video_path']}\t"
        f"MS={r['ms_label']},SC={r['sc_label']},DD={r['dd_label']}\t"
        f"val={r[f'f{FEAT_IDX}_value']:.6f}\t"
        f"MS_inactive(val<=thr_ms={r['thr_ms']:.6f})\t"
        f"SC_active(val>thr_sc={r['thr_sc']:.6f})\t"
        f"margin={r['margin']:.6f}"
    )

# save csv
out_dir = PROJECT_ROOT / "outputs" / "tension_cases"
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / f"joint_f{FEAT_IDX}_MS{REQ_MS_LABEL}_SC{REQ_SC_LABEL}.csv"
pd.DataFrame(rows).to_csv(out_path, index=False)
print(f"\nSaved → {out_path}")