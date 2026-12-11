# 麻袋数据验证流程

## 1. 数据交付要求

| 项 | 要求 |
|----|------|
| 标注格式 | LabelMe / X-AnyLabeling JSON、COCO JSON、YOLO-seg（带 `classes.txt`）任一，`yvl dataset` 自动识别 |
| 标注形状 | **多边形优先**（才能评估 mask）；矩形可用，但只能算框指标 |
| 目录结构 | 第一级目录 = 一个批次（车次 / 日期 / 现场），同批次的相似帧切分时不会被拆到 train 和 val 两边 |
| 金标准测试集 | 单独一个目录，最好来自**不同日期或不同现场**，人工精标，不参与训练 |
| 负样本 | 空托盘、空车厢等无麻袋的图，标注文件里不放任何形状即可 |
| 类别 | 类别名不统一时用 `--map` 归一，例如 `--map 麻袋:sack,编织袋:sack` |

推荐目录：

```
data/sack/
  pool/                 训练池
    20261201_truck03/   一个批次
      0001.png  0001.json
    20261202_truck07/
  gold/                 金标准测试集（另一批次 / 另一现场）
    0001.png  0001.json
```

## 2. 命令

```bash
# 整理数据集：按批次切 train/val，gold 为独立 test；自动去重并移除与 test 重复的图
yvl dataset --source data/sack/pool --test-source data/sack/gold \
  --classes sack --map 麻袋:sack --out data/sack_v1 --val 0.2 --group-by top

# 教师基线（零训练）：参考图框几个麻袋生成 VPE
yvl annotate data/sack/ref/*.png --classes sack --out configs/prompts/sack.json
yvl embed --prompts configs/prompts/sack.json --out runs/sack_vpe.npz
yvl eval --mode vp --vpe runs/sack_vpe.npz --data data/sack_v1/data.yaml --split test --report runs/reports/teacher_vp.json

# 学生模型：训练后自动在 test 上评估，报告写入 run 目录
yvl train --data data/sack_v1/data.yaml --model yolo11s-seg.pt --epochs 100 --imgsz 640 --name sack_v1_s
yvl train --data data/sack_v1/data.yaml --model yolo11s-seg.pt --epochs 100 --imgsz 1024 --name sack_v1_s_1024
yvl train --data data/sack_v1/data.yaml --model rfdetr-seg-small --epochs 50 --batch 4 --name sack_v1_rf_s

# 对比
yvl compare runs/reports/teacher_vp.json runs/train/sack_v1_s/eval_test.json runs/train/sack_v1_s_1024/eval_test.json \
  runs/train/sack_v1_rf_s/eval_test.json \
  --out runs/reports/sack_v1.md
```

## 3. 建议的实验矩阵

| 实验 | 变量 | 关注点 |
|------|------|--------|
| E1 教师基线 | YOLOE vp / text / pf | 不训练能到什么水平，是否已达验收线 |
| E2 数据量 | 训练池取 50 / 100 / 200 / 全量 | 学习曲线，决定标注投入 |
| E3 模型尺寸 | yolo11n / s / m -seg | 精度与延迟的折中 |
| E4 分辨率 | imgsz 640 / 1024 | 密集堆叠时边缘与小目标 |
| E5 自动标注 | 人工标注 vs autolabel + 复核 | 教师标注能否替代人工 |
| E6 跨现场 | 在 A 现场训练、B 现场测试 | 泛化能力 |
| E7 学生架构 | yolo11s-seg vs rfdetr-seg-small（再看 m / medium） | 同数据下 mask 质量、密集堆叠的分离能力、延迟、许可 |

每次 `yvl train` 会在 run 目录写 `run_meta.json`（参数、数据集统计、git 版本、GPU）和 `eval_<split>.json`，用于回溯。

## 4. 注意

- **矩形框标注**：train/val 中写成矩形多边形（否则 Ultralytics 会丢弃整个数据集的分割标签），学生模型会学到矩形 mask，`yvl dataset` 会打印 `box_only` 数量；test 中按框写出，含框的图片只统计框指标。
- **LabelMe / X-AnyLabeling**：同一 `group_id` 的多个多边形合并为一个实例（被遮挡分段的麻袋）；没有 json 的图片默认跳过，确认是空托盘等负样本时加 `--unlabeled negative`。
- **COCO**：图片在 json 所在目录、上级目录或 `images/` 下自动查找，否则用 `--image-root`；目录下多个 COCO json 会全部读取。压缩 RLE 需要 `pip install pycocotools`，否则退化为框。
- **YOLO 来源**没有 `classes.txt` 时用 `--source-classes` 给出其 id 顺序；`--classes` 只表示输出类别。
- `--val` 必须 > 0；分组太少时会提示 val 实际占比，只有一个分组时退化为按图片切分并警告。
- 训练池与测试集逐文件 md5 去重，重复图从训练池移除。

- 抓取依赖 Mask 提取点云，主要看 **mskR（漏抓）、mskP（误抓）、mIoU（边缘质量）**。
- `val` 参与最优权重选择，只用 `test` 下结论。
- `--group-by top` 依赖第一级目录 = 批次；目录不是这样组织时，用 `parent` 或调整目录。
