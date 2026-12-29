"""
baseline_comparison.py — 为 paper 生成 baseline 对比表格
运行：
    cd ~/Desktop/CVPR/nesyfold_video
    python src/baseline_comparison.py

输出：
    1. 控制台打印 LaTeX 表格（直接粘贴进 paper）
    2. outputs/baseline_results.json

对比的方法：
    - VBench Score Threshold  : 用 VBench 原始连续评分直接阈值分类
    - Logistic Regression     : 线性，不可解释
    - Random Forest           : 非线性，部分可解释
    - MLP                     : 两层神经网络，黑盒上限
    - NeSyFOLD-Video (ours)   : 符号规则，完全可解释（已有结果，直接填入）
"""

import numpy as np
import pandas as pd
import json, sys
from pathlib import Path
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).parent.parent
FEAT_DIR     = PROJECT_ROOT / 'outputs' / 'features_v3'
DATA_CSV     = PROJECT_ROOT / 'data' / 'vbench' / 'labels' / 'video_labels.csv'
OUT_DIR      = PROJECT_ROOT / 'outputs'

# ── NeSyFOLD-Video 已有结果（直接从 summary.json 读取）──────────
NESYFOLD_RESULTS = {
    'motion_smoothness':   {'accuracy': 0.750,  'macro_f1': 0.6817,
                            'good_recall': 0.600,  'poor_recall': 0.7971, 'n_rules': 60},
    'subject_consistency': {'accuracy': 0.7096, 'macro_f1': 0.6931,
                            'good_recall': 0.6311, 'poor_recall': 0.7574, 'n_rules': 77},
    'dynamics_degree':     {'accuracy': 0.7831, 'macro_f1': 0.6299,
                            'good_recall': 0.413,  'poor_recall': 0.8584, 'n_rules': 38},
    'temporal_flickering': {'accuracy': 0.807,  'macro_f1': 0.803,
                            'good_recall': 0.814,  'poor_recall': 0.8021, 'n_rules': 59},
}

DIM_CONFIG = {
    'motion_smoothness':   {'label_col': 'motion_smoothness_label',
                            'score_col': 'motion_smoothness_score',
                            'video_folder': 'subject_consistency'},
    'subject_consistency': {'label_col': 'subject_consistency_label',
                            'score_col': 'subject_consistency_score',
                            'video_folder': 'subject_consistency'},
    'dynamics_degree':     {'label_col': 'dynamics_degree_label',
                            'score_col': 'dynamics_degree_score',
                            'video_folder': 'subject_consistency'},
    'temporal_flickering': {'label_col': 'temporal_flickering_label',
                            'score_col': 'temporal_flickering_score',
                            'video_folder': 'temporal_flickering'},
}

DIM_DISPLAY = {
    'motion_smoothness':   'Motion Smoothness',
    'subject_consistency': 'Subject Consistency',
    'dynamics_degree':     'Dynamics Degree',
    'temporal_flickering': 'Temporal Flickering',
}

# ── 数据加载 ──────────────────────────────────────────────────────
print("=" * 60)
print("  Baseline Comparison")
print("=" * 60)

print("\n[1] Loading features...")
tr_feat_all = np.load(FEAT_DIR / 'train_features.npy')
te_feat_all = np.load(FEAT_DIR / 'test_features.npy')
with open(FEAT_DIR / 'train_paths.txt') as f:
    tr_paths = f.read().strip().split('\n')
with open(FEAT_DIR / 'test_paths.txt') as f:
    te_paths = f.read().strip().split('\n')
print(f"  Train: {tr_feat_all.shape}  Test: {te_feat_all.shape}")

print("\n[2] Loading CSV labels...")
df = pd.read_csv(DATA_CSV)
df['video_path'] = df['video_path'].str.replace('\\', '/', regex=False)
print(f"  Columns: {list(df.columns)}")
print(f"  Rows: {len(df)}")


def get_indices(paths, df, label_col, video_folder, score_col=None):
    sub = df[df['video_path'].str.contains(f'/{video_folder}/', regex=False)]
    p2l = dict(zip(sub['video_path'], sub[label_col]))
    p2s = dict(zip(sub['video_path'], sub[score_col])) if score_col and score_col in sub.columns else {}

    idxs, labs, scores = [], [], []
    for i, p in enumerate(paths):
        pn = p.replace('\\', '/')
        lb = p2l.get(pn)
        sc = p2s.get(pn)
        if lb is None:
            for k, v in p2l.items():
                if pn.endswith(k) or k.endswith(pn):
                    lb = v
                    sc = p2s.get(k)
                    break
        if lb is not None and pd.notna(lb) and lb in ['good', 'poor']:
            idxs.append(i)
            labs.append(lb)
            scores.append(float(sc) if sc is not None and pd.notna(sc) else None)
    return idxs, labs, scores


def eval_metrics(true, pred):
    report = classification_report(true, pred,
                                   target_names=['good', 'poor'],
                                   output_dict=True,
                                   zero_division=0)
    return {
        'accuracy':    round(report['accuracy'], 4),
        'macro_f1':    round(report['macro avg']['f1-score'], 4),
        'good_recall': round(report['good']['recall'], 4),
        'poor_recall': round(report['poor']['recall'], 4),
    }


def vbench_threshold_baseline(tr_scores, tr_labels, te_scores, te_labels):
    """
    用训练集的 VBench 连续评分寻找最优阈值，然后在测试集上评估。
    如果 score_col 不存在则返回 None。
    """
    # 过滤掉 score 为 None 的样本
    tr_valid = [(s, l) for s, l in zip(tr_scores, tr_labels) if s is not None]
    te_valid = [(s, l) for s, l in zip(te_scores, te_labels) if s is not None]
    if len(tr_valid) < 10 or len(te_valid) < 10:
        return None

    tr_s, tr_l = zip(*tr_valid)
    te_s, te_l = zip(*te_valid)
    tr_s, te_s = np.array(tr_s), np.array(te_s)

    # 在训练集上搜索最优阈值（最大化 macro-F1）
    best_thr, best_f1 = 0.5, -1
    for thr in np.percentile(tr_s, np.arange(5, 96, 5)):
        preds = ['good' if s >= thr else 'poor' for s in tr_s]
        r = eval_metrics(list(tr_l), preds)
        if r['macro_f1'] > best_f1:
            best_f1 = r['macro_f1']
            best_thr = thr

    # 在测试集上评估
    te_preds = ['good' if s >= best_thr else 'poor' for s in te_s]
    return eval_metrics(list(te_l), te_preds)


# ── 主循环 ────────────────────────────────────────────────────────
all_results = {}

for dim, cfg in DIM_CONFIG.items():
    print(f"\n{'='*60}")
    print(f"  [{dim}]")
    print(f"{'='*60}")

    tr_idx, tr_labels, tr_scores = get_indices(
        tr_paths, df, cfg['label_col'], cfg['video_folder'], cfg.get('score_col'))
    te_idx, te_labels, te_scores = get_indices(
        te_paths, df, cfg['label_col'], cfg['video_folder'], cfg.get('score_col'))

    print(f"  Train: {Counter(tr_labels)}  Test: {Counter(te_labels)}")

    tr_X = tr_feat_all[tr_idx]
    te_X = te_feat_all[te_idx]

    dim_results = {}

    # ── Baseline 1: Majority Class (全猜 poor) ──────────────────
    print("  [B1] Majority Class (always predict poor)...")
    majority_preds = ['poor'] * len(te_labels)
    maj_res = eval_metrics(te_labels, majority_preds)
    dim_results['Majority Class'] = maj_res
    print(f"       acc={maj_res['accuracy']:.3f}  f1={maj_res['macro_f1']:.3f}  "
          f"good={maj_res['good_recall']:.3f}  poor={maj_res['poor_recall']:.3f}")

    # ── Baseline 2: Logistic Regression ─────────────────────────
    print("  [B2] Logistic Regression...")
    scaler = StandardScaler()
    tr_X_sc = scaler.fit_transform(tr_X)
    te_X_sc = scaler.transform(te_X)
    lr = LogisticRegression(max_iter=2000, class_weight='balanced', random_state=42, C=0.1)
    lr.fit(tr_X_sc, tr_labels)
    lr_preds = lr.predict(te_X_sc)
    lr_res = eval_metrics(te_labels, lr_preds)
    dim_results['Logistic Regression'] = lr_res
    print(f"       acc={lr_res['accuracy']:.3f}  f1={lr_res['macro_f1']:.3f}  "
          f"good={lr_res['good_recall']:.3f}  poor={lr_res['poor_recall']:.3f}")

    # ── Baseline 3: Random Forest ────────────────────────────────
    print("  [B3] Random Forest...")
    rf = RandomForestClassifier(n_estimators=200, class_weight='balanced',
                                random_state=42, n_jobs=-1, max_depth=10)
    rf.fit(tr_X, tr_labels)
    rf_preds = rf.predict(te_X)
    rf_res = eval_metrics(te_labels, rf_preds)
    dim_results['Random Forest'] = rf_res
    print(f"       acc={rf_res['accuracy']:.3f}  f1={rf_res['macro_f1']:.3f}  "
          f"good={rf_res['good_recall']:.3f}  poor={rf_res['poor_recall']:.3f}")

    # ── Baseline 4: MLP ──────────────────────────────────────────
    print("  [B4] MLP (2-layer neural network)...")
    # 把标签转成数字，避免 sklearn MLP early_stopping 的字符串 bug
    label_map = {'good': 1, 'poor': 0}
    tr_y = np.array([label_map[l] for l in tr_labels])
    te_y = np.array([label_map[l] for l in te_labels])
    mlp = MLPClassifier(hidden_layer_sizes=(512, 128), max_iter=300,
                        random_state=42, early_stopping=True,
                        validation_fraction=0.1, n_iter_no_change=15)
    mlp.fit(tr_X_sc, tr_y)
    mlp_preds_num = mlp.predict(te_X_sc)
    mlp_preds = ['good' if p == 1 else 'poor' for p in mlp_preds_num]
    mlp_res = eval_metrics(te_labels, mlp_preds)
    dim_results['MLP'] = mlp_res
    print(f"       acc={mlp_res['accuracy']:.3f}  f1={mlp_res['macro_f1']:.3f}  "
          f"good={mlp_res['good_recall']:.3f}  poor={mlp_res['poor_recall']:.3f}")

    # ── Ours: NeSyFOLD-Video ─────────────────────────────────────
    dim_results['NeSyFOLD-Video (ours)'] = NESYFOLD_RESULTS[dim]

    all_results[dim] = dim_results

# ── 打印 LaTeX 表格 ────────────────────────────────────────────────
print(f"\n{'='*60}")
print("  LaTeX Table")
print(f"{'='*60}")

methods = ['Majority Class', 'Logistic Regression', 'Random Forest', 'MLP', 'NeSyFOLD-Video (ours)']

print(r"""
\begin{table*}[t]
\centering
\caption{Comparison of NeSyFOLD-Video with baselines across four VBench temporal quality dimensions.
         Macro-F1 and per-class recall are reported on the held-out test set.
         $\dagger$ indicates interpretable methods.}
\label{tab:baseline}
\resizebox{\textwidth}{!}{%
\begin{tabular}{ll cccc}
\toprule
\textbf{Dimension} & \textbf{Method} & \textbf{Acc} & \textbf{Macro-F1} & \textbf{Good Recall} & \textbf{Poor Recall} \\
\midrule""")

for dim in DIM_CONFIG:
    dim_res = all_results[dim]
    dim_name = DIM_DISPLAY[dim]
    for i, method in enumerate(methods):
        res = dim_res.get(method)
        if res is None:
            row = f"  -- & -- & -- & --"
        else:
            row = (f"  {res['accuracy']:.3f} & {res['macro_f1']:.3f} & "
                   f"{res['good_recall']:.3f} & {res['poor_recall']:.3f}")

        # 标记 interpretable 方法
        method_str = method
        if method == 'NeSyFOLD-Video (ours)':
            method_str = r'\textbf{NeSyFOLD-Video (ours)}$^\dagger$'
        elif method == 'VBench Score Threshold':
            method_str = r'VBench Score Threshold$^\dagger$'

        # 维度名只在第一行显示
        dim_str = f"\\multirow{{5}}{{*}}{{{dim_name}}}" if i == 0 else ""
        print(f"{dim_str} & {method_str} & {row} \\\\")

    # 维度之间加横线（最后一个维度不加）
    if dim != 'temporal_flickering':
        print(r"\midrule")

print(r"""\bottomrule
\end{tabular}%
}
\end{table*}""")

# ── 保存 JSON ──────────────────────────────────────────────────────
out_path = OUT_DIR / 'baseline_results.json'
with open(out_path, 'w') as f:
    json.dump(all_results, f, indent=2)
print(f"\n  Saved → {out_path}")

# ── 打印简洁摘要 ───────────────────────────────────────────────────
print(f"\n{'='*60}")
print("  Summary: Macro-F1 Comparison")
print(f"{'='*60}")
print(f"{'Dimension':<25} {'Majority':>10} {'LR':>8} {'RF':>8} {'MLP':>8} {'Ours':>8}")
print("-" * 73)
for dim in DIM_CONFIG:
    res  = all_results[dim]
    maj  = f"{res['Majority Class']['macro_f1']:.3f}"
    lr   = f"{res['Logistic Regression']['macro_f1']:.3f}"
    rf   = f"{res['Random Forest']['macro_f1']:.3f}"
    mlp  = f"{res['MLP']['macro_f1']:.3f}"
    ours = f"{res['NeSyFOLD-Video (ours)']['macro_f1']:.3f}"
    print(f"{DIM_DISPLAY[dim]:<25} {maj:>10} {lr:>8} {rf:>8} {mlp:>8} {ours:>8}")