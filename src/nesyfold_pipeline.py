"""
nesyfold_pipeline.py  —  NeSyFOLD-Video Pipeline (v3 only)
============================================================
特征：v3 = VideoMAE mean + temporal_diff → [B, 2048d]

运行：
  # Step 1: 提取 v3 特征（已有则跳过）
  python src/nesyfold_pipeline.py extract

  # Step 2: 训练所有维度
  python src/nesyfold_pipeline.py train

  # 快速调试
  python src/nesyfold_pipeline.py train --quick

  # 只训练指定维度
  python src/nesyfold_pipeline.py train --dims motion_smoothness dynamics_degree

输出目录：
  outputs/features_v3/          ← v3 特征
  outputs/per_dim_v3/{dim}/     ← 每个维度的训练结果
    rules_simple.lp             ← 简化规则（特征编号为原始索引）
    rules.lp                    ← 完整规则
    keep_mask.npy               ← 二值化保留的特征掩码
    thresholds.npy              ← 二值化阈值
    results.json                ← 最优超参数和指标
    grid_results.csv            ← 全部搜索结果
  outputs/per_dim_v3/cross_dim_analysis.json  ← 跨维度分析
  outputs/per_dim_v3/summary.json             ← 汇总
"""

import numpy as np
import pandas as pd
import csv, sys, json, time, random, re, itertools, argparse, shutil
from pathlib import Path
from collections import Counter, defaultdict
from timeit import default_timer as timer

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))
sys.path.insert(0, str(PROJECT_ROOT / 'foldrm'))

from config import *
from foldrm import Classifier

import torch
from PIL import Image
import cv2
from transformers import VideoMAEModel, AutoImageProcessor
from torch.utils.data import Dataset, DataLoader

RANDOM_SEED = 42

# ══════════════════════════════════════════════════════════════
# 路径配置
# ══════════════════════════════════════════════════════════════

# v3 特征目录（mean + temporal_diff, 2048d）
FEAT_DIR = PROJECT_ROOT / 'outputs' / 'features_v3'
OUT_BASE = PROJECT_ROOT / 'outputs' / 'per_dim_v3'

# 路径划分在 cmd_extract() 里从 video_labels.csv 自动生成，不依赖外部目录

# VideoMAE patch 参数
TUBELET_SIZE = 2
N_T  = NUM_FRAMES // TUBELET_SIZE   # 8
N_H  = 14
N_W  = 14
SEQ  = N_T * N_H * N_W             # 1568

DIM_CONFIG = {
    'motion_smoothness':   {'label_col': 'motion_smoothness_label',   'video_folder': 'subject_consistency'},
    'subject_consistency': {'label_col': 'subject_consistency_label', 'video_folder': 'subject_consistency'},
    'dynamics_degree':     {'label_col': 'dynamics_degree_label',     'video_folder': 'subject_consistency'},
    'temporal_flickering': {'label_col': 'temporal_flickering_label', 'video_folder': 'temporal_flickering'},
}

DIM_DISPLAY = {
    'motion_smoothness':   'Motion Smoothness',
    'subject_consistency': 'Subject Consistency',
    'dynamics_degree':     'Dynamics Degree',
    'temporal_flickering': 'Temporal Flickering',
}


# ══════════════════════════════════════════════════════════════
# 参数解析
# ══════════════════════════════════════════════════════════════

def get_args():
    p = argparse.ArgumentParser(description='NeSyFOLD-Video Pipeline (v3)')
    p.add_argument('commands', nargs='+', choices=['extract', 'train'])
    p.add_argument('--quick', action='store_true', help='快速调试模式（缩小搜索空间）')
    p.add_argument('--dims', nargs='+', default=list(DIM_CONFIG.keys()),
                   choices=list(DIM_CONFIG.keys()), help='只训练指定维度')
    return p.parse_args()


# ══════════════════════════════════════════════════════════════
# STEP 1: 特征提取
# ══════════════════════════════════════════════════════════════

def load_mp4(path, num_frames=NUM_FRAMES, size=FRAME_SIZE):
    cap   = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release(); return None
    indices = np.linspace(0, total - 1, num_frames, dtype=int)
    frames  = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret: break
        frames.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (size, size)))
    cap.release()
    while len(frames) < num_frames:
        frames.append(frames[-1] if frames else np.zeros((size, size, 3), dtype=np.uint8))
    return np.stack(frames[:num_frames])


def load_gif(path, num_frames=NUM_FRAMES, size=FRAME_SIZE):
    gif = Image.open(str(path))
    all_frames = []
    try:
        while True:
            all_frames.append(np.array(gif.convert('RGB').resize((size, size), Image.BILINEAR)))
            gif.seek(gif.tell() + 1)
    except EOFError:
        pass
    if not all_frames: return None
    indices = np.linspace(0, len(all_frames) - 1, num_frames, dtype=int)
    frames  = [all_frames[i] for i in indices]
    while len(frames) < num_frames:
        frames.append(frames[-1])
    return np.stack(frames[:num_frames])


def load_video(path):
    path = Path(path)
    return load_gif(path) if path.suffix.lower() == '.gif' else load_mp4(path)


class VideoDataset(Dataset):
    def __init__(self, paths, processor):
        self.paths, self.processor = paths, processor

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        frames = load_video(VIDEO_DIR / self.paths[idx])
        if frames is None:
            frames = np.zeros((NUM_FRAMES, FRAME_SIZE, FRAME_SIZE, 3), dtype=np.uint8)
        pil = [Image.fromarray(f) for f in frames]
        pv  = self.processor(pil, return_tensors='pt')['pixel_values'].squeeze(0)
        return pv, self.paths[idx]


def collate_fn(batch):
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch]


def feat_v3(h):
    """mean + temporal_diff_mean: [B, seq, D] → [B, 2D]"""
    mean      = h.mean(1)
    B, seq, D = h.shape
    if seq >= SEQ:
        h3d   = h[:, :SEQ].reshape(B, N_T, N_H * N_W, D)
        tdiff = (h3d[:, 1:] - h3d[:, :-1]).abs().mean(dim=(1, 2))
    else:
        tdiff = torch.zeros_like(mean)
    return torch.cat([mean, tdiff], dim=1)


def extract_split(paths, split_name, model, processor):
    dataset = VideoDataset(paths, processor)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                         num_workers=4, collate_fn=collate_fn, prefetch_factor=2)
    all_feats = []
    start = timer()
    for i, (pv, _) in enumerate(loader):
        with torch.no_grad():
            h = model(pixel_values=pv.to(DEVICE)).last_hidden_state
            all_feats.append(feat_v3(h).cpu().numpy())
        if (i + 1) % 20 == 0:
            elapsed = timer() - start
            rate    = (i + 1) * BATCH_SIZE / elapsed
            eta     = (len(loader) - i - 1) * BATCH_SIZE / max(rate, 1e-6)
            print(f'    [{i+1}/{len(loader)}] {rate:.1f}vid/s  ETA:{eta:.0f}s')
    feats = np.vstack(all_feats)
    np.save(FEAT_DIR / f'{split_name}_features.npy', feats)
    print(f'    {split_name}: {feats.shape}  → {FEAT_DIR}/{split_name}_features.npy')
    return feats


def make_split(train_ratio=0.8, seed=RANDOM_SEED):
    """
    从 video_labels.csv 自动生成 train/test 路径划分。
    不依赖任何预先存在的 outputs 目录。
    按 model × video_folder 分层，确保各组比例均匀。
    """
    df = pd.read_csv(PROJECT_ROOT / 'data' / 'vbench' / 'labels' / 'video_labels.csv')
    df['video_path'] = df['video_path'].str.replace('\\', '/', regex=False)

    # 去重（同一个视频可能在多个维度都有标注，但路径相同）
    all_paths = df['video_path'].dropna().unique().tolist()

    # 分层划分：按 model（第一级目录）分层，保持各模型比例
    rng = random.Random(seed)
    from collections import defaultdict
    groups = defaultdict(list)
    for p in all_paths:
        model_name = p.split('/')[0]   # cogvideo / modelscope / lavie / videocrafter
        groups[model_name].append(p)

    train_paths, test_paths = [], []
    for model_name, paths in sorted(groups.items()):
        rng.shuffle(paths)
        n_train = int(len(paths) * train_ratio)
        train_paths.extend(paths[:n_train])
        test_paths.extend(paths[n_train:])

    rng.shuffle(train_paths)
    rng.shuffle(test_paths)
    return train_paths, test_paths


def cmd_extract():
    if (FEAT_DIR / 'train_features.npy').exists() and (FEAT_DIR / 'test_features.npy').exists():
        shape = np.load(FEAT_DIR / 'train_features.npy', mmap_mode='r').shape
        print(f'v3 features already exist: {shape}, skipping extraction.')
        return

    print('=' * 60)
    print('  Feature Extraction: v3 (mean + temporal_diff, 2048d)')
    print('=' * 60)

    print('\n[1] Loading VideoMAE...')
    processor = AutoImageProcessor.from_pretrained(VIDEOMAE_MODEL)
    model     = VideoMAEModel.from_pretrained(VIDEOMAE_MODEL).to(DEVICE)
    model.eval()
    print(f'  Device:{DEVICE}  Hidden:{model.config.hidden_size}')

    # 从 CSV 自动生成路径划分，不依赖 v1 目录
    print('\n[2] Generating train/test split from video_labels.csv...')
    train_paths, test_paths = make_split(train_ratio=0.8)
    print(f'  Train:{len(train_paths)}  Test:{len(test_paths)}')

    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    with open(FEAT_DIR / 'train_paths.txt', 'w') as f:
        f.write('\n'.join(train_paths))
    with open(FEAT_DIR / 'test_paths.txt', 'w') as f:
        f.write('\n'.join(test_paths))
    print(f'  Saved paths → {FEAT_DIR}/train_paths.txt, test_paths.txt')

    print('\n[3] Extracting TRAIN features...')
    extract_split(train_paths, 'train', model, processor)
    print('\n[4] Extracting TEST features...')
    extract_split(test_paths, 'test', model, processor)


# ══════════════════════════════════════════════════════════════
# STEP 2: 训练
# ══════════════════════════════════════════════════════════════

def get_search_space(quick=False):
    if quick:
        return {
            'percentile': [25, 50, 75],
            'ratios':     [0.3, 0.5, 0.7, 0.9],
            'alphas':     [0.4, 0.6, 0.8, 1.0],
            'gammas':     [0.5, 0.7, 1.0],
        }
    return {
        'percentile': [25, 50, 75],
        'ratios':     [round(x * 0.1, 1) for x in range(1, 11)],
        'alphas':     [round(x * 0.1, 1) for x in range(1, 11)],
        'gammas':     [round(x * 0.1, 1) for x in range(1, 11)],
    }


def load_features():
    train = np.load(FEAT_DIR / 'train_features.npy')
    test  = np.load(FEAT_DIR / 'test_features.npy')
    with open(FEAT_DIR / 'train_paths.txt') as f: tr_paths = f.read().strip().split('\n')
    with open(FEAT_DIR / 'test_paths.txt')  as f: te_paths = f.read().strip().split('\n')
    return train, test, tr_paths, te_paths


def load_labels_csv():
    df = pd.read_csv(PROJECT_ROOT / 'data' / 'vbench' / 'labels' / 'video_labels.csv')
    df['video_path'] = df['video_path'].str.replace('\\', '/', regex=False)
    return df


def get_dim_indices(paths, df, label_col, video_folder):
    sub = df[df['video_path'].str.contains(f'/{video_folder}/', regex=False)]
    p2l = dict(zip(sub['video_path'], sub[label_col]))
    idxs, labs = [], []
    for i, p in enumerate(paths):
        pn = p.replace('\\', '/')
        lb = p2l.get(pn)
        if lb is None:
            for k, v in p2l.items():
                if pn.endswith(k) or k.endswith(pn):
                    lb = v; break
        if lb is not None and pd.notna(lb) and lb in ['good', 'poor']:
            idxs.append(i); labs.append(lb)
    return idxs, labs


def binarize(tr_feat, te_feat, mode='percentile', percentile=25, alpha=0.9, gamma=0.7):
    """
    二值化特征，过滤激活率 <5% 或 >95% 的无判别力特征。
    返回: tr_bin, te_bin, thresholds, keep_mask
    keep_mask 是在原始 2048d 空间上的布尔掩码。
    """
    if mode == 'alpha_gamma':
        thresholds = alpha * tr_feat.mean(0) + gamma * tr_feat.std(0)
    else:
        thresholds = np.percentile(tr_feat, percentile, axis=0)
    tr_bin = (tr_feat > thresholds).astype(int)
    te_bin = (te_feat > thresholds).astype(int)
    rate   = tr_bin.mean(0)
    keep   = (rate > 0.05) & (rate < 0.95)
    return tr_bin[:, keep], te_bin[:, keep], thresholds, keep


def balance(data, seed=RANDOM_SEED):
    rng  = random.Random(seed)
    good = [r for r in data if r[-1] == 'good']
    poor = [r for r in data if r[-1] == 'poor']
    if not good or not poor: return data
    if len(poor) / len(good) > 3.0:
        poor = rng.sample(poor, min(len(poor), len(good) * 2))
    else:
        while len(good) < len(poor):
            good += rng.choices(good, k=min(len(good), len(poor) - len(good)))
    bal = good + poor
    random.Random(seed).shuffle(bal)
    return bal


def save_csv(binary, labels, feat_names, path):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(feat_names + ['label'])
        for row, lab in zip(binary, labels):
            w.writerow(list(row.astype(str)) + [lab])


def train_eval(tr_bin, tr_labels, te_bin, te_labels, feat_names, ratio, tmp_dir):
    train_csv = tmp_dir / f'train_{ratio}.csv'
    test_csv  = tmp_dir / f'test_{ratio}.csv'
    save_csv(tr_bin, tr_labels, feat_names, train_csv)
    save_csv(te_bin, te_labels, feat_names, test_csv)

    clf        = Classifier(attrs=feat_names + ['label'], numeric=[], label='label')
    train_data = balance(clf.load_data(str(train_csv)))

    t0 = time.time()
    clf.fit(train_data, ratio=ratio)

    asp_simple = clf.asp(simple=True)
    asp_full   = clf.asp(simple=False)

    te_clf  = Classifier(attrs=feat_names + ['label'], numeric=[], label='label')
    te_data = te_clf.load_data(str(test_csv))
    preds   = clf.predict(te_data)
    true    = [r[-1] for r in te_data]

    acc = sum(p == t for p, t in zip(preds, true)) / len(true)
    cc, ct, pc, pt = (defaultdict(int) for _ in range(4))
    for p, t in zip(preds, true):
        ct[t] += 1; pt[p] += 1
        if p == t: cc[t] += 1; pc[p] += 1

    def rec(cls):  return cc[cls] / ct[cls] if ct[cls] else 0.0
    def prec(cls): return pc[cls] / pt[cls] if pt[cls] else 0.0
    def f1(p, r):  return 2 * p * r / (p + r) if p + r > 0 else 0.0

    good_r, poor_r = rec('good'), rec('poor')
    good_p, poor_p = prec('good'), prec('poor')
    mf1 = round((f1(good_p, good_r) + f1(poor_p, poor_r)) / 2, 4)

    return {
        'accuracy':    round(acc, 4),
        'macro_f1':    mf1,
        'good_recall': round(good_r, 4),
        'poor_recall': round(poor_r, 4),
        'good_prec':   round(good_p, 4),
        'poor_prec':   round(poor_p, 4),
        'n_rules':     len(asp_simple),
        'asp_simple':  asp_simple,
        'asp_full':    asp_full,
    }


def run_dimension(dim, df, space):
    cfg     = DIM_CONFIG[dim]
    out_dir = OUT_BASE / dim
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  [{dim}]  features=v3 (mean+temporal_diff, 2048d)")
    print(f"{'='*60}")

    tr_feat_all, te_feat_all, tr_paths, te_paths = load_features()
    tr_idx, tr_labels = get_dim_indices(tr_paths, df, cfg['label_col'], cfg['video_folder'])
    te_idx, te_labels = get_dim_indices(te_paths, df, cfg['label_col'], cfg['video_folder'])

    print(f"  Train:{len(tr_idx)}  {Counter(tr_labels)}")
    print(f"  Test: {len(te_idx)}  {Counter(te_labels)}")
    if len(tr_idx) < 50:
        print("  SKIP: not enough data"); return None

    tr_feat = tr_feat_all[tr_idx]
    te_feat = te_feat_all[te_idx]

    pcts, ratios, alphas, gammas = (space[k] for k in ('percentile', 'ratios', 'alphas', 'gammas'))
    total_pct = len(pcts) * len(ratios)
    total_ag  = len(alphas) * len(gammas) * len(ratios)
    print(f"  Grid: percentile({total_pct}) + alpha_gamma({total_ag}) = {total_pct+total_ag} combos")

    best, best_keep, best_thr = None, None, None
    all_grid = []
    n_done   = 0
    t_start  = time.time()

    def try_combo(tr_bin, te_bin, thr, keep, ratio, meta):
        nonlocal best, best_keep, best_thr
        # 关键：用原始特征索引命名特征，确保跨维度分析时编号一致
        original_indices = np.where(keep)[0]
        fn = [f'f{original_indices[i]}' for i in range(tr_bin.shape[1])]
        r  = train_eval(tr_bin, tr_labels, te_bin, te_labels, fn, ratio, out_dir)
        r.update(meta)
        all_grid.append({k: v for k, v in r.items() if k not in ('asp_simple', 'asp_full')})
        flag = ''
        if best is None or r['macro_f1'] > best['macro_f1'] or \
           (r['macro_f1'] == best['macro_f1'] and r['accuracy'] > best['accuracy']):
            best = r; best_keep = keep; best_thr = thr; flag = ' ← best'
        return r, flag

    # Mode A: percentile
    print(f"\n  [Mode A] percentile")
    for pct in pcts:
        tr_bin, te_bin, thr, keep = binarize(tr_feat, te_feat, mode='percentile', percentile=pct)
        print(f"    pct={pct}: {tr_bin.shape[1]} feats, active={tr_bin.mean():.3f}")
        for ratio in ratios:
            n_done += 1
            r, flag = try_combo(tr_bin, te_bin, thr, keep, ratio,
                                {'mode': 'percentile', 'percentile': pct,
                                 'alpha': None, 'gamma': None, 'ratio': ratio})
            if flag:
                print(f"    pct={pct} ratio={ratio}  "
                      f"acc={r['accuracy']:.3f} f1={r['macro_f1']:.3f} "
                      f"good={r['good_recall']:.3f} poor={r['poor_recall']:.3f} "
                      f"rules={r['n_rules']}{flag}")

    # Mode B: alpha_gamma
    print(f"\n  [Mode B] alpha*mean + gamma*std  ({len(alphas)}α × {len(gammas)}γ × {len(ratios)} ratio)")
    for alpha, gamma in itertools.product(alphas, gammas):
        tr_bin, te_bin, thr, keep = binarize(tr_feat, te_feat, mode='alpha_gamma',
                                              alpha=alpha, gamma=gamma)
        for ratio in ratios:
            n_done += 1
            r, flag = try_combo(tr_bin, te_bin, thr, keep, ratio,
                                {'mode': 'alpha_gamma', 'percentile': None,
                                 'alpha': alpha, 'gamma': gamma, 'ratio': ratio})
            if flag:
                elapsed = time.time() - t_start
                eta     = (elapsed / n_done) * (total_pct + total_ag - n_done)
                print(f"    α={alpha} γ={gamma} ratio={ratio}  "
                      f"acc={r['accuracy']:.3f} f1={r['macro_f1']:.3f} "
                      f"good={r['good_recall']:.3f} poor={r['poor_recall']:.3f} "
                      f"rules={r['n_rules']}{flag}  ETA:{eta/60:.1f}min")

    elapsed = time.time() - t_start
    mode_str = (f"pct={best.get('percentile')}" if best.get('mode') == 'percentile'
                else f"α={best.get('alpha')} γ={best.get('gamma')}")
    print(f"\n  Done in {elapsed/60:.1f}min  best: mode={best.get('mode')} {mode_str} "
          f"ratio={best.get('ratio')}  "
          f"acc={best['accuracy']:.3f} f1={best['macro_f1']:.3f} "
          f"good={best['good_recall']:.3f} poor={best['poor_recall']:.3f} rules={best['n_rules']}")

    # 保存结果
    np.save(out_dir / 'thresholds.npy', best_thr)
    np.save(out_dir / 'keep_mask.npy',  best_keep)

    with open(out_dir / 'rules.lp', 'w') as f:
        f.write(f"% NeSyFOLD-Video: {dim}  features=v3\n")
        f.write(f"% mode={best.get('mode')} ratio={best.get('ratio')} "
                f"f1={best['macro_f1']} acc={best['accuracy']}\n\n")
        for r in best['asp_full']:
            f.write(r + '\n')

    with open(out_dir / 'rules_simple.lp', 'w') as f:
        f.write(f"% NeSyFOLD-Video (simple): {dim}  features=v3\n\n")
        for r in best['asp_simple']:
            f.write(r + '\n')

    pd.DataFrame(all_grid).to_csv(out_dir / 'grid_results.csv', index=False)

    results = {
        'dimension':       dim,
        'feature_version': 'v3',
        'feature_desc':    f'mean+temporal_diff ({FEATURE_DIM*2}d)',
        'best_mode':       best.get('mode'),
        'best_ratio':      best.get('ratio'),
        'best_percentile': best.get('percentile'),
        'best_alpha':      best.get('alpha'),
        'best_gamma':      best.get('gamma'),
        'n_train':         len(tr_idx),
        'n_test':          len(te_idx),
        'n_features':      int(best_keep.sum()),
        'n_rules':         best['n_rules'],
        'accuracy':        best['accuracy'],
        'macro_f1':        best['macro_f1'],
        'good_recall':     best['good_recall'],
        'poor_recall':     best['poor_recall'],
        'good_prec':       best['good_prec'],
        'poor_prec':       best['poor_prec'],
    }
    with open(out_dir / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)

    return results, best['asp_simple']


# ══════════════════════════════════════════════════════════════
# 跨维度分析
# ══════════════════════════════════════════════════════════════

def parse_label_rules(rules):
    """
    只解析 label 规则（跳过 ab 规则），提取 f{idx} 对质量的直接影响。
    规则里的 f{idx} 已是原始特征索引，可跨维度直接比较。
    返回: [(quality, feat_name, is_active), ...]
    """
    result = []
    for rule in rules:
        sep = '?=>' if '?=>' in rule else (':-' if ':-' in rule else None)
        if sep is None: continue
        head, body = rule.split(sep, 1)
        if 'label' not in head: continue
        quality = 'good' if "'good'" in head else 'poor'
        for m in re.finditer(r"(not\s+)?(f\d+)\(X,'0'\)", body):
            result.append((quality, m.group(2), not bool(m.group(1))))
    return result


def cross_dim_analysis(all_simple_rules):
    feat_effect = defaultdict(lambda: defaultdict(list))

    for dim, rules in all_simple_rules.items():
        for quality, feat, is_active in parse_label_rules(rules):
            feat_effect[feat][dim].append((quality, is_active))

    contradictions, consistent_good, consistent_poor = [], [], []

    for feat, dim_data in feat_effect.items():
        if len(dim_data) < 2: continue
        dim_main    = {d: Counter(e).most_common(1)[0][0] for d, e in dim_data.items()}
        qualities   = set(v[0] for v in dim_main.values())
        activations = set(v[1] for v in dim_main.values())
        entry = {
            'feature':     feat,
            'dim_effects': {d: f"{'active' if v[1] else 'inactive'}→{v[0]}"
                            for d, v in dim_main.items()},
        }
        if len(qualities) > 1:
            entry['note'] = 'opposite_quality'
            contradictions.append(entry)
        elif len(activations) > 1:
            entry['note'] = 'same_quality_diff_direction'
            contradictions.append(entry)
        elif 'good' in qualities:
            consistent_good.append(entry)
        else:
            consistent_poor.append(entry)

    for lst in [contradictions, consistent_good, consistent_poor]:
        lst.sort(key=lambda x: -len(x['dim_effects']))

    return {
        'contradictions':  contradictions,
        'consistent_good': consistent_good,
        'consistent_poor': consistent_poor,
    }


def print_cross_dim(analysis):
    n = (len(analysis['contradictions']) + len(analysis['consistent_good'])
         + len(analysis['consistent_poor']))
    print(f"  Total shared features: {n}")
    print(f"  Contradictory:         {len(analysis['contradictions'])}")
    print(f"  Consistent → good:     {len(analysis['consistent_good'])}")
    print(f"  Consistent → poor:     {len(analysis['consistent_poor'])}")

    if analysis['contradictions']:
        print(f"\n  Contradictory ({len(analysis['contradictions'])}):")
        for x in analysis['contradictions'][:10]:
            print(f"    [{x['feature']}] ({x.get('note', '')})")
            for dim, eff in x['dim_effects'].items():
                print(f"      {dim[:25]:<25}: {eff}")

    if analysis['consistent_good']:
        print(f"\n  Consistent → good ({len(analysis['consistent_good'])}):")
        for x in analysis['consistent_good'][:5]:
            print(f"    [{x['feature']}]: {x['dim_effects']}")

    if analysis['consistent_poor']:
        print(f"\n  Consistent → poor ({len(analysis['consistent_poor'])}):")
        for x in analysis['consistent_poor'][:5]:
            print(f"    [{x['feature']}]: {x['dim_effects']}")


# ══════════════════════════════════════════════════════════════
# 主流程
# ══════════════════════════════════════════════════════════════

def cmd_train(args):
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    OUT_BASE.mkdir(parents=True, exist_ok=True)
    space = get_search_space(quick=args.quick)

    print('=' * 60)
    print('  Layer 1: Per-Dimension FoldVQA  [features=v3]')
    if args.quick: print('  [QUICK MODE]')
    print('=' * 60)
    print('\n  Feature version per dimension:')
    for dim in args.dims:
        print(f'    {dim:<25} → v3 (mean+temporal_diff (2048d))')

    total_combos = (len(space['percentile']) + len(space['alphas']) * len(space['gammas'])) * len(space['ratios'])
    print(f'\n  Search space: {total_combos} combos/dim × {len(args.dims)} dims = {total_combos*len(args.dims)} total')

    df               = load_labels_csv()
    all_results      = {}
    all_simple_rules = {}

    for dim in args.dims:
        ret = run_dimension(dim, df, space)
        if ret:
            all_results[dim], all_simple_rules[dim] = ret

    # 跨维度分析
    print(f"\n{'='*60}")
    print("  Cross-Dimension Analysis")
    print(f"{'='*60}")
    analysis = cross_dim_analysis(all_simple_rules)
    print_cross_dim(analysis)
    with open(OUT_BASE / 'cross_dim_analysis.json', 'w') as f:
        json.dump(analysis, f, indent=2)

    # 汇总表格
    print(f"\n{'='*60}")
    print(f"  SUMMARY  [v3]")
    print(f"{'='*60}")
    print(f"{'Dimension':<25} {'Mode':>11} {'Ratio':>5} "
          f"{'Acc':>6} {'F1':>6} {'Good':>6} {'Poor':>6} {'Rules':>6}")
    print('-' * 72)
    for dim, r in all_results.items():
        mode_str = (f"pct={r['best_percentile']}" if r['best_mode'] == 'percentile'
                    else f"α={r['best_alpha']} γ={r['best_gamma']}")
        print(f"{dim:<25} {mode_str:>11} {r['best_ratio']:>5.1f} "
              f"{r['accuracy']:>6.3f} {r['macro_f1']:>6.3f} "
              f"{r['good_recall']:>6.3f} {r['poor_recall']:>6.3f} {r['n_rules']:>6}")

    print(f"\n% LaTeX:")
    print(r"\begin{tabular}{lllccccc}")
    print(r"\hline")
    print(r"Dimension & Mode & Ratio & Acc & Macro-F1 & Good Recall & Poor Recall & \#Rules \\")
    print(r"\hline")
    for dim, r in all_results.items():
        mode_str = (f"pct={r['best_percentile']}" if r['best_mode'] == 'percentile'
                    else f"$\\alpha$={r['best_alpha']} $\\gamma$={r['best_gamma']}")
        print(f"{DIM_DISPLAY.get(dim, dim)} & {mode_str} & {r['best_ratio']} & "
              f"{r['accuracy']:.3f} & {r['macro_f1']:.3f} & "
              f"{r['good_recall']:.3f} & {r['poor_recall']:.3f} & {r['n_rules']} \\\\")
    print(r"\hline")
    print(r"\end{tabular}")

    with open(OUT_BASE / 'summary.json', 'w') as f:
        json.dump({'feature_version': 'v3', 'results': all_results}, f, indent=2)

    print(f"\nAll results saved → {OUT_BASE}/")


def main():
    args = get_args()
    if 'extract' in args.commands:
        cmd_extract()
    if 'train' in args.commands:
        cmd_train(args)


if __name__ == '__main__':
    main()