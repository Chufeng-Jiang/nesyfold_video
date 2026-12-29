import re
import json
import argparse
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
FEAT_DIR = PROJECT_ROOT / "outputs" / "features_v3"


def extract_prompt_from_path(path_str: str) -> str:
    """
    从视频路径提取 prompt：
    1) 去掉扩展名
    2) 去掉末尾的 -0 / -1 / -2 等编号
    """
    name = Path(path_str).stem
    name = re.sub(r"-\d+$", "", name)
    return name.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature", type=int, required=True, help="feature index, e.g. 588")
    parser.add_argument("--topm", type=int, default=20, help="top-M strongest activated videos")
    parser.add_argument("--save", type=str, default=None, help="optional json output path")
    args = parser.parse_args()

    feat_path = FEAT_DIR / "train_features.npy"
    path_file = FEAT_DIR / "train_paths.txt"

    if not feat_path.exists():
        raise FileNotFoundError(f"Not found: {feat_path}")
    if not path_file.exists():
        raise FileNotFoundError(f"Not found: {path_file}")

    train_features = np.load(feat_path)
    with open(path_file, "r", encoding="utf-8") as f:
        train_paths = [line.strip() for line in f if line.strip()]

    n_samples, n_features = train_features.shape
    f_idx = args.feature

    if f_idx < 0 or f_idx >= n_features:
        raise ValueError(f"feature index {f_idx} out of range [0, {n_features - 1}]")

    if len(train_paths) != n_samples:
        raise ValueError(
            f"Mismatch: train_paths={len(train_paths)} but train_features rows={n_samples}"
        )

    scores = train_features[:, f_idx]
    top_idx = np.argsort(scores)[-args.topm:][::-1]

    results = []
    for rank, idx in enumerate(top_idx, start=1):
        path_str = train_paths[idx]
        prompt = extract_prompt_from_path(path_str)
        results.append(
            {
                "rank": rank,
                "sample_index": int(idx),
                "feature_index": f_idx,
                "score": float(scores[idx]),
                "video_path": path_str,
                "prompt": prompt,
            }
        )

    print("=" * 80)
    print(f"Top-{args.topm} prompts for feature f{f_idx}")
    print("=" * 80)
    for item in results:
        print(f"[{item['rank']:02d}] score={item['score']:.6f}")
        print(f"     path   : {item['video_path']}")
        print(f"     prompt : {item['prompt']}")
        print()

    if args.save is not None:
        out_path = Path(args.save)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()