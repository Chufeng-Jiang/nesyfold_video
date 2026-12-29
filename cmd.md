环境准备
cd ~/Desktop/CVPR/nesyfold_video

cd ~/Desktop/CVPR
mkdir -p nesyfold_video/{data/{vbench,vspw,generated_videos},checkpoints,outputs/{features,binary,rules,labeled_rules},src,foldrm}
cd nesyfold_video

conda activate SCM

python src/hf_login.py

Step 1: 生成标签
python src/build_labels.py
# 输出: data/vbench/labels/video_labels.csv

Step 2: 下载视频
python src/download_videos.py
# 需要: HF_TOKEN 在 ~/.bashrc
# 输出: data/vbench/videos/ (2940个视频)

Step 3: 提取VideoMAE特征
python src/extract_features.py
# 输出: outputs/features/train_features.npy [2352,768]
#        outputs/features/test_features.npy  [588,768]
#        outputs/features/train_paths.txt
#        outputs/features/test_paths.txt
#        outputs/features/train_labels.txt
#        outputs/features/test_labels.txt

Step 4: 二值化特征
python src/binarize_video.py
# 输出: outputs/binary/train_binary.npy [2352,767]
#        outputs/binary/test_binary.npy  [588,767]
#        outputs/binary/thresholds.npy

Step 5: FOLD-RM规则学习（整体质量）
python src/nesyfold_video.py
# 输出: outputs/rules/video_quality_rules.lp (123条规则)
#        outputs/rules/train.csv, test.csv, results.json
# 结果: 测试准确率 72.3%

Step 6: 语义标注
python src/semantic_label_video.py
# 需要: data/vspw/VSPW_480p/ (3536个视频)
# 耗时: 约1小时
# 输出: outputs/labeled_rules/labeled_rules.lp
#        outputs/labeled_rules/feature_labels.json



cd ~/Desktop/CVPR
mkdir -p outputs/{features,binary,rules,labeled_rules}
cd nesyfold_video