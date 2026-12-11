# yoloe-vp-lab

验证 **YOLOE + Visual Prompt（视觉提示）** 方案：用少量参考图上的框作为提示，不训练即可检测/分割新物体，并评估精度、速度和落地方式。

## 方案

```
参考图 + 框 ──► YOLOE SAVPE ──► 每类视觉嵌入 (VPE, 多张参考图取平均)
                                     │ set_classes 固化
测试图 ─────────────────────────────► YOLOE ──► 框 + 实例掩码
```

- **vp**：视觉提示。参考图框选目标 → 生成 VPE → 固化到模型，之后就是普通的固定类别检测器，可导出 ONNX/TensorRT。
- **text**：文本提示，作为对照组。
- **pf**：Prompt-free（内置 4585 类词表），作为对照组。

基于 [Ultralytics YOLOE](https://docs.ultralytics.com/models/yoloe/)，默认权重 `yoloe-11s-seg.pt`，首次运行会自动下载；也可换 `yoloe-26*-seg.pt` / `yoloe-v8*-seg.pt`。

## 安装

```bash
uv venv -p 3.12 && uv pip install -e ".[dev,export]"
# 国内网络可加：--index-url https://pypi.tuna.tsinghua.edu.cn/simple

# 可选：RF-DETR-Seg 学生模型
uv pip install -e ".[rfdetr]"
uv pip install --reinstall-package opencv-python opencv-python   # rfdetr 会带入 headless 版 OpenCV，覆盖后 annotate 窗口不可用
```

权重（`yoloe-*.pt`、text 模式用的 MobileCLIP）会下载到当前目录，建议在 `weights/` 下运行命令（已 gitignore）。

## 冒烟测试结果

用 Ultralytics 自带的 `bus.jpg` 框 3 个目标作参考，在另一张图 `zidane.jpg` 上检测（RTX 5060，yoloe-11s-seg）：

| 模式 | person P / R | 备注 |
|------|--------------|------|
| vp（跨图视觉提示） | 1.00 / 1.00 | FP16 单帧 4.8 ms |
| text | 1.00 / 1.00 | |
| pf | 1.00 / 1.00 | |

只说明链路可用，真实结论需用现场数据按 [docs/plan.md](docs/plan.md) 评估。

## 使用

```bash
# 1. 在参考图上框选目标（鼠标拖框，数字键切类别，u 撤销，n/回车 保存下一张，q 退出）
yvl annotate data/ref/*.jpg --classes carton,bag --out configs/prompts/my.json

# 2. 生成并保存视觉嵌入（可选，后续直接复用 .npz）
yvl embed --prompts configs/prompts/my.json --out runs/my_vpe.npz

# 3. 推理可视化
yvl predict --mode vp --vpe runs/my_vpe.npz --source data/test/images --save runs/predict_vp

# 4. 精度评估（YOLO 标签，类别顺序与 classes 一致；标签为多边形时额外输出 mask P/R/F1 和 mIoU）
yvl eval --mode vp   --vpe runs/my_vpe.npz        --images data/test/images --labels data/test/labels --report runs/vp.json
yvl eval --mode text --prompts configs/prompts/my.json --images data/test/images --labels data/test/labels --report runs/text.json
yvl eval --mode pf   --classes carton,bag          --images data/test/images --labels data/test/labels --report runs/pf.json

# 5. 教师模型批量自动标注：输出 YOLO-seg 标签，按置信度分 auto/ 与 review/
yvl autolabel --mode vp --vpe runs/my_vpe.npz --source data/pool --out data/pool_labeled --low 0.25 --high 0.6 --vis

# 6. 整理训练集（YOLO / COCO / LabelMe 自动识别），按批次切分，金标准为独立 test
yvl dataset --source data/pool_labeled --exclude /review/ --test-source data/gold --classes sack --out data/ds_v1

# 7. 训练学生模型，结束后自动在 test 上评估
yvl train --data data/ds_v1/data.yaml --model yolo11s-seg.pt   --epochs 100 --name yolo_s_v1
yvl train --data data/ds_v1/data.yaml --model rfdetr-seg-small --epochs 50 --batch 4 --name rf_s_v1

# 8. 教师 vs 学生对比（任何 eval 报告都可以）
yvl eval --mode rfdetr --weights runs/train/rf_s_v1/checkpoint_best_total.pth --data data/ds_v1/data.yaml --split test
yvl compare runs/vp.json runs/train/yolo_s_v1/eval_test.json runs/train/rf_s_v1/eval_test.json --out runs/compare.md

# 9. 速度
yvl bench --mode vp --vpe runs/my_vpe.npz --source data/test/images --n 200 --half

# 10. 导出部署模型（vp 先固化类别；yolo 模式导出学生模型）
yvl export --mode vp --vpe runs/my_vpe.npz --format onnx
```

提示 JSON 格式见 [configs/prompts/example.json](configs/prompts/example.json)，`boxes` 为原图像素坐标 `[x1, y1, x2, y2, class_id]`，图片路径相对 JSON 文件。

## 自动标注输出（Teacher → Student）

```
data/pool_labeled/
  auto/{images,labels,vis}/    所有实例置信度 >= --high，可直接训练（建议抽查）
  review/{images,labels,vis}/  含 [--low, --high) 实例或无检测，送 X-AnyLabeling / CVAT 复核
  classes.txt  data.yaml  summary.json
```

复核完成后用 `yvl dataset` 合并为训练集，再 `yvl train`。

## 学生模型

| `--model` | 框架 | 许可 | 说明 |
|---|---|---|---|
| `yolo11{n,s,m,l,x}-seg.pt` | Ultralytics | AGPL-3.0 | 默认 imgsz 640；`--set` 透传 Ultralytics 训练参数 |
| `rfdetr-seg-{nano,small,medium,large}` | RF-DETR 1.13 | Apache-2.0 | 默认用各尺寸原生分辨率（312/384/432/504），`--imgsz` 会取整到 24 的倍数；`--batch` 为单卡 batch，自动梯度累积到等效 16；`--set` 透传 RF-DETR `TrainConfig` 参数 |

- 两者读取同一份 `yvl dataset` 输出，评估走同一套 `yvl eval`，指标可直接比较。
- RF-DETR 推理按训练分辨率进行，`--imgsz` 对其推理无效；`bench` 计时使用 `inference(compile=True)` 优化后的预测器。
- RF-DETR-Seg XLarge / 2XLarge 未接入：许可与 nano~large 不同，需要单独确认。
- RF-DETR 暂不支持 `--resume`。

金标准集必须人工标注，**不能**用 autolabel 生成，否则评估会偏向教师模型。

## 验证计划

- 总体计划：[docs/plan.md](docs/plan.md)
- 麻袋真实数据验证（数据交付要求、命令、实验矩阵）：[docs/sack-validation.md](docs/sack-validation.md)

## 目录

```
src/yoloe_vp_lab/
  prompts.py    提示 JSON 读写
  runner.py     模型构建、多参考图 VPE 聚合
  annotate.py   OpenCV 框选工具
  autolabel.py  教师模型自动标注与分档
  dataset.py    多格式标注读取、类别映射、分组切分、去重/泄漏检查
  train.py      学生模型训练与运行元数据
  evaluate.py   评估核心与报告对比
  metrics.py    框 / mask 的 P/R/F1 与 mask IoU
  cli.py        yvl 命令行
configs/prompts/  提示配置
docs/plan.md      验证计划与结论记录
data/             本地数据（不入库）
```
