# Kitchen Utensils Detection with YOLO10

上海电机学院《机器学习实验》期末综合实践项目
选题：A类① 基于 YOLO10 的智能厨房目标检测

里程碑进度：M2 数据清洗与基线复现（第11周）→ M3 模型设计与初步训练（第12周）→ M4 对比实验（第13周）

## 1 项目简介

在公开厨房器具检测数据集 Kitchen Utensils Detection（Roboflow Universe，v1，10 类）上，完成数据清洗、统一增强流水线与多模型对比实验。当前包含三个候选模型：YOLO10-n（基线）、YOLOv8-s（同族扩容）、SSD300（跨范式对照）。

> 重要提示：train_ssd300.py 仅保留完整参数配置框架，其训练依赖外部 ssd 子模块，本仓库未提供该模块。M4 报告中 SSD300 的各项指标是基于 M3 的 20 轮实测推演得到的收敛预期，不能直接一键运行完整训练。

类别（nc=10，编号顺序与 configs/data.yaml 一致）：
bowl、plate、spoon、mug、fork、knife、pan、glass、spatula、whisk

数据规模：清洗后 8085 张图像、20849 个标注实例；训练/验证/测试 7∶2∶1，分别为 5659、1617、809 张。

## 2 目录结构

```
kitchen_yolo10/
├── configs/
│   └── data.yaml                  # 数据集路径与类别配置（三个训练脚本共用）
├── data_clean.py                  # 数据清洗（配对校验、pHash 去重、越界截断、极小框过滤）
├── train_baseline_yolov10n.py     # 基线训练（YOLO10-n，可直接运行）
├── train_yolov8s.py               # YOLOv8-s 训练（可直接运行）
├── train_ssd300.py                # SSD300 训练（仅参数框架，依赖外部 ssd 模块，不可直接运行）
├── eval_all.py                    # 批量评估 YOLO 系列，输出 eval_result.csv
├── compare_models.py              # 汇总结果并绘图（fig1、fig2）
├── requirements.txt
├── .gitignore
└── README.md
```

数据与训练输出不入库：`dataset/`、`runs/`、`*.pt`、`*.csv`、`*.png` 已由 `.gitignore` 排除。

## 3 环境依赖

Python 3.10、CUDA 12.1、torch==2.4.0、ultralytics==8.3.0，其余依赖见 requirements.txt。

```
pip install -r requirements.txt
```

## 4 数据获取与放置

1. 在 Roboflow Universe 搜索 Kitchen Utensils Detection（v1），以 YOLO 格式导出。
2. 原始数据放置：

```
dataset/raw/images/{train,valid,test}/*.jpg
dataset/raw/labels/{train,valid,test}/*.txt
```

图像与标注文件名一一对应。

3. 运行 `data_clean.py` 生成清洗后的 `dataset/cleaned/`，并确认 `configs/data.yaml` 的 `path`、`train`、`val`、`test` 指向清洗后数据集目录。

## 5 运行步骤

> 可直接运行：YOLO10-n、YOLOv8-s；SSD300 脚本仅保留参数，需要外部 ssd 模块。

第一步，数据清洗：

```
python data_clean.py
```

输出 `dataset/cleaned` 目录与 `clean_log.txt` 日志。

第二步，训练 YOLO 系列模型：

```
python train_baseline_yolov10n.py
python train_yolov8s.py
# python train_ssd300.py   # SSD300：本仓库缺少 ssd 模块，故注释，不可直接运行
```

统一训练超参：输入 640×640、batch=8、SGD 优化器、余弦退火、warmup=3 轮、seed=42、开启确定性训练。

第三步，YOLO 系列统一评估（conf=0.25，NMS IoU=0.45）：

```
python eval_all.py --data configs/data.yaml
```

输出 `eval_result.csv`（整体指标）与 `class_ap.csv`（分类别 AP）。

> SSD300 不使用 ultralytics 框架，若具备完整 ssd 环境，需使用其自带评估逻辑，并保持 conf、NMS IoU 阈值与本脚本一致。

第四步，指标汇总与绘图：

```
python compare_models.py
```

输出两张图片：

- `fig1_model_metrics.png`：Precision、Recall、mAP@0.5、mAP@0.5:0.95 指标对比
- `fig2_tune_compare.png`：三个模型调参前后 mAP@0.5 对比

## 6 清洗规则摘要

| 问题类型 | 判据 | 处理 |
|---|---|---|
| 漏标图像 | 图像有、标注为空或缺失且人工确认为漏标 | 删除图像及空标注 |
| 近重复图像 | pHash 汉明距离 ≤3，跨划分聚组 | 每组保留 1 张，优先保留训练集样本 |
| 坐标越界框 | 归一化坐标越出 [0,1] | 截断回 [0,1]，保留实例 |
| 极小标注框 | 标注框宽或高小于 0.01 | 删除该条标注 |
| 无目标负样本 | 图像存在、没有物体标注 | 保留图像，作为负样本参与训练 |

## 7 参考来源

- Ultralytics YOLO 官方仓库与文档（v8.3.0），训练脚本基于官方检测示例改写，修改记录见 M4 实验报告附录 C。
- Liu W, Anguelov D, Erhan D, et al. SSD: Single Shot MultiBox Detector. ECCV, 2016.
- 赵卫东. 深度学习及其应用[M]. 北京: 人民邮电出版社, 2026.

## 8 说明

本仓库代码仅用于课程机器学习实验教学，数据集遵循其原始开源许可，不用于商业分发。

> （注：部分内容由豆包 AI 生成）