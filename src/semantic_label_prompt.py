"""
semantic_label_prompt.py
基于 prompt 词频的语义标注（替代 VSPW IoU 方法）

逻辑：
  对每个显著特征 f_idx：
    1. 在训练集里找 Top-M 激活最强的视频
    2. 提取这些视频的 prompt（文件名）
    3. 统计高频内容词 → 得到语义标签
    4. 替换规则里的特征编号

优点：
  - 标签直接来自视频定义，完全可信
  - 不需要 VSPW、CLIP、VideoMAE attention
  - 运行很快（无需 GPU）

运行：
    cd ~/Desktop/CVPR/nesyfold_video
    python src/semantic_label_prompt.py

    # 只重跑跨维度分析（Layer-1: MS/SC/DD）
    python src/semantic_label_prompt.py --crossdim-only

输出：
    outputs/per_dim_v3/{dim}/labeled_rules.lp
    outputs/per_dim_v3/{dim}/feature_labels.json
    outputs/per_dim_v3/{dim}/top_prompts.json     ← 每个特征的 Top-M prompt
    outputs/per_dim_v3/cross_dim_labeled_intra.json   ← 只包含 MS/SC/DD 的跨维度分析结果
"""

import re, sys, json
import numpy as np
from pathlib import Path
from collections import defaultdict, Counter

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))
from config import *

# ── 配置 ──────────────────────────────────────────
TOP_M    = 10    # 每个特征取激活最强的前M个视频
TOP_SHOW = 5     # 展示 / 保存的 prompt 数量
OUT_BASE = PROJECT_ROOT / 'outputs' / 'per_dim_v3'
V3_DIR   = PROJECT_ROOT / 'outputs' / 'features_v3'

# 用于逐维度标注/生成规则文件（是否包含 temporal_flickering 由你决定）
DIMS_ALL = [
    'motion_smoothness',
    'subject_consistency',
    'dynamics_degree',
    'temporal_flickering',
]

# Layer-1: Intra-Subset Tension（只比较共享视频子集的三个维度）
DIMS_INTRA = [
    'motion_smoothness',
    'subject_consistency',
    'dynamics_degree',
]

# 停用词（过滤掉无意义的词）
STOPWORDS = {
    # 基础停用词
    'a', 'an', 'the', 'of', 'in', 'on', 'at', 'to', 'for',
    'with', 'by', 'from', 'its', 'and', 'or', 'is', 'are',
    'was', 'were', 'be', 'been', 'being', 'into', 'over',
    'through', 'during', 'using', 'while', 'as', 'that',
    'this', 'it', 'he', 'she', 'they', 'we', 'you', 'i',
    'not', 'no', 'nor', 'but', 'so', 'yet', 'both', 'either',
    'each', 'few', 'more', 'most', 'other', 'some', 'such',
    'than', 'too', 'very', 'just', 'about', 'up', 'down',
    'out', 'off', 'around', 'own', 'same', 'another', 'any',
    'all', 'also', 'their', 'itself', 'within', 'among',
    'against', 'across', 'along', 'beside', 'beneath', 'atop',
    'amidst', 'onto', 'away', 'once', 'led',
    # VBench prompt 模板词（无语义）
    'still', 'view', 'tranquil', 'tableau', 'frame', 'static',
    'scene', 'serene', 'calm', 'peaceful', 'beautiful',
    'nestled', 'adorned', 'featured', 'stands', 'stood',
    'creating', 'placed', 'added', 'touch', 'set',
    'picturesque', 'enigmatic', 'intricate', 'delicate',
    'ornate', 'meticulously', 'perfectly', 'gracefully',
    'smoothly', 'happily', 'featured', 'characterized',
    'stoic', 'motionless', 'desolate', 'vast', 'featuring',
    'timeless', 'elegant', 'minimalist', 'traditional',
    'handcrafted', 'majestic', 'exquisite', 'rustic',
    'weathered', 'iconic', 'resolute', 'classical',
    'presented', 'unfolded', 'showcased', 'beckoned',
    'harmonizes', 'thrived', 'illuminating', 'bathed',
    'draped', 'framed', 'whispered', 'drifting',
    # 形容词/副词（无区分度）
    'old', 'new', 'big', 'small', 'large', 'long', 'high',
    'tall', 'ancient', 'vintage', 'wooden', 'red', 'blue',
    'warm', 'cold', 'empty', 'quiet', 'narrow', 'open',
    'clear', 'massive', 'historic', 'colossal', 'vast',
    'dimly', 'lit', 'solitary', 'solemnly', 'lazily',
    'patiently', 'stoically', 'gracefully', 'perfectly',
    # 位置/关系词
    'heart', 'backdrop', 'surface', 'edge', 'shade',
    'presence', 'symbol', 'passage', 'beauty', 'sense',
    'style', 'space', 'setting', 'details', 'patterns',
    'rows', 'panels', 'shapes', 'motifs', 'serenity',
    'legacy', 'elegance', 'contemplation', 'solitude',
    'variety', 'landscape', 'haven', 'ambiance', 'era',
    # 数量/程度词
    'full', 'sat', 'stood', 'against', 'beside', 'well',
    'bearing', 'witness', 'created', 'offers', 'adding',
    # VBench 动作短语里的无意义词
    'gain', 'join', 'hour', 'powerful', 'jaws', 'trunk',
    'weeping', 'willow', 'pine', 'pines', 'mossy', 'stones',
    'branches', 'twigs', 'leaves', 'blooms', 'blossoms',
    'narrow', 'alleyway', 'cobblestone', 'filigree', 'amber',
    'hued', 'intricate', 'ornate', 'porcelain', 'bamboo',
    'whisk', 'tatami', 'mahogany', 'leather', 'reading',
    'cool', 'spray', 'scents', 'sniffing', 'cud', 'resting',
    # 从输出结果补充的漏网词
    'hushed', 'stand', 'puzzle', 'country', 'bunch',
    'dining', 'taking', 'row', 'jail', 'cell', 'speed',
    'stone', 'glass', 'art', 'sky', 'soaring',
    'sandy', 'rugged', 'arched', 'carved', 'gleaming',
    'towering', 'winding', 'sprawling', 'stretching',
    'overlooking', 'surrounding', 'positioned', 'reflected',
}

# 上位词映射（基于 VBench prompt 词频分析完整版）
HYPERNYM = {
    # ── 动物 ──────────────────────────────────────
    'zebra': 'animal', 'horse': 'animal', 'cow': 'animal',
    'dog': 'animal', 'cat': 'animal', 'bear': 'animal',
    'elephant': 'animal', 'giraffe': 'animal', 'lion': 'animal',
    'tiger': 'animal', 'bird': 'animal', 'fish': 'animal',
    'sheep': 'animal', 'pig': 'animal', 'rabbit': 'animal',
    'deer': 'animal', 'wolf': 'animal', 'fox': 'animal',
    'monkey': 'animal', 'gorilla': 'animal', 'chimpanzee': 'animal',
    'dolphin': 'animal', 'whale': 'animal', 'shark': 'animal',
    'crocodile': 'animal', 'snake': 'animal', 'frog': 'animal',
    'herd': 'animal', 'kind': 'animal',   # "join a herd of its kind"
    'salmon': 'animal', 'grapes': 'food', 'burger': 'food',
    'apple': 'food', 'pear': 'food', 'fruit': 'food',
    # ── 交通工具 ──────────────────────────────────
    'car': 'vehicle', 'truck': 'vehicle', 'bus': 'vehicle',
    'motorcycle': 'vehicle', 'bicycle': 'vehicle', 'bike': 'vehicle',
    'train': 'vehicle', 'airplane': 'vehicle', 'plane': 'vehicle',
    'boat': 'vehicle', 'ship': 'vehicle', 'helicopter': 'vehicle',
    'vehicles': 'vehicle',
    # ── 人物/动作主体 ──────────────────────────────
    'person': 'person', 'man': 'person', 'woman': 'person',
    'people': 'person', 'child': 'person', 'boy': 'person',
    'girl': 'person', 'athlete': 'person', 'player': 'person',
    'colleagues': 'person',
    # ── 动作（VBench高频） ─────────────────────────
    'running': 'running', 'galloping': 'running', 'sprinting': 'running',
    'jogging': 'running',
    'walking': 'walking', 'walk': 'walking',
    'accelerating': 'accelerating', 'speeding': 'accelerating',
    'slowing': 'decelerating', 'stop': 'decelerating',
    'turning': 'turning', 'corner': 'turning',
    'gliding': 'gliding', 'cruising': 'gliding', 'sailing': 'gliding',
    'flying': 'flying', 'soaring': 'flying', 'landing': 'flying',
    'swimming': 'swimming',
    'jumping': 'jumping', 'climbing': 'climbing',
    'drinking': 'drinking', 'drink': 'drinking', 'bending': 'drinking',
    'eating': 'eating', 'chewing': 'eating',
    'playing': 'playing', 'guitar': 'playing',
    'hunting': 'hunting', 'catching': 'hunting',
    'spraying': 'spraying', 'grooming': 'grooming',
    'washing': 'washing', 'dishes': 'washing',
    'giving': 'presenting', 'presentation': 'presenting',
    'sniffing': 'sniffing',
    # ── 自然场景 ──────────────────────────────────
    'snow': 'winter_scene', 'snowy': 'winter_scene', 'snowstorm': 'winter_scene',
    'ice': 'winter_scene', 'frozen': 'winter_scene', 'glacier': 'winter_scene',
    'water': 'water_scene', 'ocean': 'water_scene', 'sea': 'water_scene',
    'lake': 'water_scene', 'river': 'water_scene', 'pond': 'water_scene',
    'waterfall': 'water_scene', 'bay': 'water_scene', 'pool': 'water_scene',
    'oasis': 'water_scene',
    'desert': 'nature', 'field': 'nature', 'grass': 'nature',
    'forest': 'nature', 'mountain': 'nature', 'canyon': 'nature',
    'meadow': 'nature', 'cliff': 'nature', 'dunes': 'nature',
    'landscape': 'nature', 'countryside': 'nature',
    'tree': 'nature', 'trees': 'nature', 'palm': 'nature',
    'oak': 'nature', 'willow': 'nature', 'bonsai': 'nature',
    'flowers': 'nature', 'blooming': 'nature', 'blossoms': 'nature',
    'leaves': 'nature', 'branches': 'nature',
    'sky': 'sky', 'clouds': 'sky',
    # ── 户外场所 ──────────────────────────────────
    'park': 'outdoor_place', 'garden': 'outdoor_place',
    'beach': 'outdoor_place', 'road': 'outdoor_place',
    'street': 'outdoor_place', 'alley': 'outdoor_place',
    'alleyway': 'outdoor_place', 'sidewalk': 'outdoor_place',
    'highway': 'outdoor_place', 'runway': 'outdoor_place',
    'bridge': 'outdoor_place', 'square': 'outdoor_place',
    'courtyard': 'outdoor_place', 'cobblestone': 'outdoor_place',
    'city': 'outdoor_place', 'village': 'outdoor_place',
    'barn': 'outdoor_place', 'parking': 'outdoor_place',
    'station': 'outdoor_place', 'lot': 'outdoor_place',
    'traffic': 'traffic', 'rush': 'traffic', 'stuck': 'traffic',
    # ── 室内场所 ──────────────────────────────────
    'room': 'indoor_place', 'kitchen': 'indoor_place',
    'library': 'indoor_place', 'office': 'indoor_place',
    'bedroom': 'indoor_place', 'bathroom': 'indoor_place',
    'indoor': 'indoor_place', 'restaurant': 'indoor_place',
    'cafe': 'indoor_place', 'bar': 'indoor_place',
    'gymnasium': 'indoor_place', 'teahouse': 'indoor_place',
    # ── 历史/建筑/装饰（VBench temporal_flickering类prompt） ──
    'ancient': 'historic', 'historic': 'historic', 'vintage': 'historic',
    'antique': 'historic', 'ruins': 'historic', 'temple': 'historic',
    'parthenon': 'historic', 'stonehenge': 'historic', 'athens': 'historic',
    'acropolis': 'historic', 'petra': 'historic', 'doric': 'historic',
    'gothic': 'historic', 'victorian': 'historic', 'neoclassical': 'historic',
    'medieval': 'historic', 'classical': 'historic',
    'lamppost': 'architecture', 'streetlamp': 'architecture',
    'streetlamps': 'architecture', 'lantern': 'architecture',
    'lampposts': 'architecture', 'building': 'architecture',
    'palace': 'architecture', 'tower': 'architecture',
    'columns': 'architecture', 'arch': 'architecture',
    'cobblestone': 'architecture',
    # ── 静物/家具/日用品 ──────────────────────────
    'bench': 'furniture', 'chair': 'furniture', 'table': 'furniture',
    'bed': 'furniture', 'shelf': 'furniture',
    'bowl': 'object', 'cup': 'object', 'laptop': 'object',
    'phone': 'object', 'booth': 'object', 'toilet': 'object',
    'tea': 'scene_static', 'zen': 'scene_static',
    'japanese': 'scene_static',
    # 动作补充
    'soaring': 'flying', 'gliding': 'gliding',
    'spraying': 'spraying', 'grooming': 'grooming',
    'giving': 'presenting', 'presentation': 'presenting',
    'galloping': 'running', 'jogging': 'running',
    'speeding': 'accelerating',
    # 场景补充
    'sky': 'sky_scene', 'clouds': 'sky_scene',
    'rock': 'nature', 'sand': 'nature', 'dune': 'nature',
    'lake': 'water_scene', 'waterfall': 'water_scene',
    'indoor': 'indoor_place', 'outdoor': 'outdoor_place',
    'jail': 'indoor_place', 'cell': 'indoor_place',
    'dining': 'indoor_place',
    'traffic': 'traffic', 'rush': 'traffic',
    'highway': 'outdoor_place', 'coastal': 'outdoor_place',
}


def extract_prompt_from_path(path):
    """从文件路径提取 prompt（去掉目录前缀和数字后缀）"""
    name = Path(path).stem              # 去掉扩展名
    name = re.sub(r'-\d+$', '', name)   # 去掉末尾的 -0, -1, -2...
    return name.strip()


def tokenize_prompt(prompt):
    """把 prompt 分词，返回内容词列表"""
    words = re.findall(r'[a-zA-Z]+', prompt.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 2]


def apply_hypernym(words):
    """把具体词映射到上位词"""
    return [HYPERNYM.get(w, w) for w in words]


def get_top_concepts(prompts, top_n=3):
    """
    从一组 prompt 里提取最具代表性的概念
    返回: [(concept, count), ...]
    """
    all_words = []
    for prompt in prompts:
        words  = tokenize_prompt(prompt)
        mapped = apply_hypernym(words)
        all_words.extend(mapped)

    if not all_words:
        return []

    counter = Counter(all_words)
    # 过滤出现次数 >= 2 的词（至少在2个视频里出现）
    common = [(w, c) for w, c in counter.most_common(20) if c >= 2]
    return common[:top_n]


def load_dim_rules(dim):
    path = OUT_BASE / dim / 'rules_simple.lp'
    if not path.exists():
        print(f"  WARNING: {path} not found")
        return []
    with open(path) as f:
        return [l.strip() for l in f if l.strip() and not l.startswith('%')]


def find_sig_features(rules):
    sig = set()
    for rule in rules:
        for m in re.finditer(r'\bf(\d+)\b', rule):
            sig.add(int(m.group(1)))
    return sorted(sig)


def apply_labels(rules, feature_labels):
    labeled     = []
    sorted_keys = sorted(feature_labels.keys(), key=lambda x: int(x), reverse=True)
    for rule in rules:
        r = rule
        for idx in sorted_keys:
            label = feature_labels[idx]
            if label != f'f{idx}':
                r = re.sub(rf'\bf{idx}\b', label, r)
        labeled.append(r)
    return labeled


# ══════════════════════════════════════════════════
# 跨维度分析（只解析 label 规则，避免 ab 规则误解析）
# ══════════════════════════════════════════════════

def parse_label_rules(rules):
    """
    只解析 label 规则（不含 ab 规则），提取特征对质量的直接影响
    返回: [(quality, feat_name, is_active), ...]
    """
    result = []
    for rule in rules:
        sep = '?=>' if '?=>' in rule else (':-' if ':-' in rule else None)
        if sep is None:
            continue
        head, body = rule.split(sep, 1)
        if 'label' not in head:
            continue
        quality = 'good' if "'good'" in head else 'poor'
        for m in re.finditer(r"(not\s+)?(f\d+)\(X,'0'\)", body):
            negated   = bool(m.group(1))
            feat_name = m.group(2)
            is_active = not negated
            result.append((quality, feat_name, is_active))
    return result


def cross_dim_analysis(all_orig_rules, dim_feat_label=None):
    """
    跨维度分析：只看 label 规则里直接出现的特征（f{idx} 格式）
    """
    feat_effect = defaultdict(lambda: defaultdict(list))

    for dim, rules in all_orig_rules.items():
        for quality, feat, is_active in parse_label_rules(rules):
            feat_effect[feat][dim].append((quality, is_active))

    contradictions  = []
    consistent_good = []
    consistent_poor = []

    for feat, dim_data in feat_effect.items():
        if len(dim_data) < 2:
            continue

        dim_main = {}
        for dim, effects in dim_data.items():
            main      = Counter(effects).most_common(1)[0][0]
            sem_label = feat
            if dim_feat_label and dim in dim_feat_label:
                idx_str   = feat.replace('f', '')
                sem_label = dim_feat_label[dim].get(idx_str, feat)
            dim_main[dim] = {
                'quality':   main[0],
                'active':    main[1],
                'feat_idx':  feat,
                'sem_label': sem_label,
            }

        qualities   = set(v['quality'] for v in dim_main.values())
        activations = set(v['active']  for v in dim_main.values())

        entry = {'feature': feat, 'dim_effects': dim_main}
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

    contradictions.sort(key=lambda x: -len(x['dim_effects']))
    consistent_good.sort(key=lambda x: -len(x['dim_effects']))
    consistent_poor.sort(key=lambda x: -len(x['dim_effects']))

    return {
        'contradictions':  contradictions,
        'consistent_good': consistent_good,
        'consistent_poor': consistent_poor,
    }


def print_analysis(analysis):
    n_total = (len(analysis['contradictions']) +
               len(analysis['consistent_good']) +
               len(analysis['consistent_poor']))
    print(f"  Total shared features: {n_total}")
    print(f"  Contradictory:         {len(analysis['contradictions'])}")
    print(f"  Consistent → good:     {len(analysis['consistent_good'])}")
    print(f"  Consistent → poor:     {len(analysis['consistent_poor'])}")

    def fmt(item):
        lines = []
        for dim, v in item['dim_effects'].items():
            d = "active→" if v['active'] else "inactive→"
            lines.append(f"      {dim[:22]:<22}: {v['sem_label']}  {d}{v['quality']}")
        return "\n".join(lines)

    if analysis['contradictions']:
        print(f"\n  Contradictory ({len(analysis['contradictions'])}):")
        for item in analysis['contradictions'][:10]:
            print(f"    [{item['feature']}] ({item.get('note','')})")
            print(fmt(item))

    if analysis['consistent_good']:
        print(f"\n  Consistent → good ({len(analysis['consistent_good'])}):")
        for item in analysis['consistent_good'][:8]:
            print(f"    [{item['feature']}]")
            print(fmt(item))

    if analysis['consistent_poor']:
        print(f"\n  Consistent → poor ({len(analysis['consistent_poor'])}):")
        for item in analysis['consistent_poor'][:8]:
            print(f"    [{item['feature']}]")
            print(fmt(item))


# ══════════════════════════════════════════════════
# 主流程
# ══════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  Semantic Labeling (Prompt-based)")
    print(f"  Output base: {OUT_BASE}")
    print("=" * 60)

    # 加载 v3 训练特征
    print("\n[1] Loading v3 train features...")
    train_features = np.load(V3_DIR / 'train_features.npy')
    with open(V3_DIR / 'train_paths.txt') as f:
        train_paths = f.read().strip().split('\n')
    print(f"  Shape: {train_features.shape}  Paths: {len(train_paths)}")

    all_orig_rules = {}
    dim_feat_label = {}

    # 逐维度语义标注（可包含 TF，不影响 Layer-1 cross-dim）
    for dim in DIMS_ALL:
        print(f"\n{'='*60}")
        print(f"  [{dim}]")
        print(f"{'='*60}")

        out_dir = OUT_BASE / dim
        if not out_dir.exists():
            print(f"  Directory not found, skip")
            continue

        # 加载 keep_mask（用于维度验证）
        keep_mask_path = out_dir / 'keep_mask.npy'
        if not keep_mask_path.exists():
            print(f"  keep_mask.npy not found, skip")
            continue
        keep_mask = np.load(keep_mask_path)

        if keep_mask.shape[0] != train_features.shape[1]:
            print(f"  ERROR: keep_mask dim {keep_mask.shape[0]} != "
                  f"feature dim {train_features.shape[1]}, skip")
            continue

        # 加载规则（特征编号已是原始索引）
        rules = load_dim_rules(dim)
        if not rules:
            print(f"  No rules found, skip")
            continue
        print(f"  Rules: {len(rules)}")

        # 找显著特征编号（原始索引）
        sig_features = find_sig_features(rules)
        print(f"  Significant features: {len(sig_features)}  "
              f"indices: {sig_features[:10]}{'...' if len(sig_features)>10 else ''}")

        # 对每个特征做 prompt 语义标注
        feature_labels = {}
        top_prompts    = {}
        used_labels    = Counter()

        print(f"  Labeling features...")
        for f_idx in sig_features:
            if f_idx >= train_features.shape[1]:
                feature_labels[f_idx] = f'f{f_idx}'
                continue

            # Top-M 激活最强的训练视频
            scores    = train_features[:, f_idx]
            top_idx   = np.argsort(scores)[-TOP_M:][::-1]
            top_paths = [train_paths[i] for i in top_idx]

            # 提取 prompt
            prompts = [extract_prompt_from_path(p) for p in top_paths]

            # 获取 Top-N 概念
            concepts = get_top_concepts(prompts, top_n=3)

            if concepts:
                # 构造标签：用最多3个高频概念，避免重复
                parts = []
                for concept, count in concepts:
                    used_labels[concept] += 1
                    parts.append(f"{concept}{used_labels[concept]}")
                label = '_'.join(parts)
            else:
                label = f'f{f_idx}'

            feature_labels[f_idx] = label
            top_prompts[str(f_idx)] = {
                'label':    label,
                'concepts': concepts,
                'prompts':  prompts[:TOP_SHOW],
            }

        # 打印样例
        print(f"  Sample labels:")
        for f_idx in sig_features[:8]:
            label = feature_labels.get(f_idx, f'f{f_idx}')
            info  = top_prompts.get(str(f_idx), {})
            concepts = info.get('concepts', [])
            print(f"    f{f_idx:4d} → {label:<30}  concepts={concepts}")

        # 替换规则
        labeled_rules = apply_labels(rules, feature_labels)

        # 保存
        with open(out_dir / 'labeled_rules.lp', 'w') as f:
            f.write(f"% NeSyFOLD-Video Labeled Rules (prompt-based): {dim}\n\n")
            for r in labeled_rules:
                f.write(r + '\n')

        with open(out_dir / 'feature_labels.json', 'w') as f:
            json.dump({str(k): v for k, v in feature_labels.items()}, f, indent=2)

        with open(out_dir / 'top_prompts.json', 'w') as f:
            json.dump(top_prompts, f, indent=2, ensure_ascii=False)

        print(f"  Saved → {out_dir}/labeled_rules.lp")
        print(f"  Sample labeled rules:")
        for r in labeled_rules[:3]:
            print(f"    {r}")

        all_orig_rules[dim] = rules
        dim_feat_label[dim] = {str(k): v for k, v in feature_labels.items()}

    # ── Layer-1 跨维度分析（只对 MS/SC/DD）────────────────────────────
    print(f"\n{'='*60}")
    print("  Cross-Dimension Analysis (INTRA: MS/SC/DD)")
    print(f"{'='*60}")

    all_intra_rules  = {d: all_orig_rules[d] for d in DIMS_INTRA if d in all_orig_rules}
    intra_feat_label = {d: dim_feat_label[d] for d in DIMS_INTRA if d in dim_feat_label}

    analysis = cross_dim_analysis(all_intra_rules, intra_feat_label)
    print_analysis(analysis)

    out_json = OUT_BASE / 'cross_dim_labeled_intra.json'
    with open(out_json, 'w') as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)
    print(f"\n  Saved → {out_json}")


# ══════════════════════════════════════════════════
# 只重跑跨维度分析（Layer-1: MS/SC/DD）
# ══════════════════════════════════════════════════

def run_crossdim_only():
    print("=" * 60)
    print("  Cross-Dimension Analysis (INTRA: MS/SC/DD, existing labels)")
    print(f"  Output base: {OUT_BASE}")
    print("=" * 60)

    all_orig_rules = {}
    dim_feat_label = {}

    for dim in DIMS_INTRA:
        rules = load_dim_rules(dim)
        if rules:
            all_orig_rules[dim] = rules
            print(f"  {dim}: {len(rules)} rules")

        jp = OUT_BASE / dim / 'feature_labels.json'
        if jp.exists():
            with open(jp) as f:
                dim_feat_label[dim] = json.load(f)
            print(f"  {dim}: feature_labels loaded")

    analysis = cross_dim_analysis(all_orig_rules, dim_feat_label)
    print_analysis(analysis)

    out_json = OUT_BASE / 'cross_dim_labeled_intra.json'
    with open(out_json, 'w') as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)
    print(f"\n  Saved → {out_json}")


if __name__ == '__main__':
    if '--crossdim-only' in sys.argv:
        run_crossdim_only()
    else:
        main()