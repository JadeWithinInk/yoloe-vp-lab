# 验证计划

## 要回答的问题

| # | 问题 | 实验 | 指标 |
|---|------|------|------|
| Q1 | 视觉提示（VP）在我们的场景里能否替代按 SKU 训练？ | 同一测试集对比 VP / Text / Prompt-free / 少样本微调 | 每类 P/R/F1@IoU0.5 |
| Q2 | 需要多少张参考图？ | 每类 1 / 3 / 5 / 10 张参考图分别生成 VPE | Recall 随 shot 数的曲线 |
| Q3 | 相似 SKU 能否区分？ | 构造外观相近的类别对，统计混淆 | 类间 FP |
| Q4 | 对光照、遮挡、堆叠、视角变化是否鲁棒？ | 按场景分子集评估 | 子集 F1 |
| Q5 | 速度是否满足节拍？ | `yvl bench`，PyTorch FP32/FP16 与 ONNX/TensorRT | mean / p95 延迟 |
| Q6 | 能否落地到现有 C++ 流程？ | VPE 固化后 `yvl export` 导出，C++ 侧按普通 YOLO-seg 加载 | 导出模型与 PyTorch 结果一致性 |

## Teacher-Student 流程

1. **定标准**：SKU 数量与新增频率、需要框还是 Mask、验收线、目标硬件。
2. **分数据**：参考集（5~10 张，做提示）、金标准集（50~100 张，人工精标，只用于评估）、待标注池（200~1000 张）。三者不重叠。
3. **选教师**：YOLOE-VP / SAM 3 / DINOv3 匹配，只在金标准集上比 mask P/R 与 mIoU。
   - 决策点：YOLOE-VP 已达验收线 → 直接部署，不必蒸馏。
4. **自动标注**：`yvl autolabel`，auto/ 抽查、review/ 人工复核，记录复核修改率。
5. **训练学生**：YOLO-seg / RF-DETR-Seg 微调，在金标准集上对比教师。
6. **部署闭环**：导出 ONNX/TensorRT → C++（Mask → 点云 → 位姿）；现场失败帧回流待标注池。

许可：Ultralytics YOLO/YOLOE 为 AGPL-3.0；RF-DETR 部分尺寸、SAM 3、DINOv3 有各自许可，商用前逐个核对。

## 数据组织

```
data/
  ref/            参考图（用于框选视觉提示）
  test/images/    测试图
  test/labels/    YOLO 格式标签（框或多边形），类别顺序与 prompts JSON 的 classes 一致
  pool/           待自动标注的现场图
```

参考图与测试图不要重叠，否则会高估效果。

## 验收标准（待定）

- 主要 SKU Recall ≥ __，Precision ≥ __
- 新增 SKU 从拍参考图到可用 ≤ __ 分钟
- 单帧延迟 p95 ≤ __ ms（目标硬件：__）

## 结论记录

| 日期 | 实验 | 配置 | 结果 | 结论 |
|------|------|------|------|------|
