# Kitchen Utensils Detection with YOLO10

上海电机学院《机器学习实验》期末综合实践项目
选题：A类① 基于 YOLO10 的智能厨房目标检测
里程碑：M2 数据清洗与基线复现（第11周）

## 1 项目简介

在公开厨房器具检测数据集 Kitchen Utensils Detection（Roboflow Universe，v1，10 类）上，完成数据清洗、统一图像增强流水线与 YOLO10-n 基线训练流程。后续 M3、M4 在此基础上进行模型设计与对比实验。

类别（nc=10，编号顺序与 data.yaml 一致）：
bowl、plate、spoon、mug、fork、knife、pan、glass、spatula、whisk

## 2 目录结构

```
kitchen\_yolo10/
├── configs/
│   └── data.yaml                  # 数据集路径与类别配置
├── data\_clean.py                  # 清洗脚本（配对校验、去重、越界截断、极小框过滤）
├── train\_baseline\_yolov10n.py     # 基线训练脚本（含增强参数与超参）
├── dataset/                       # 数据目录，不入库
│   ├── raw/                       # 原始数据（自行下载放置）
│   ├── cleaned/                   # 清洗输出
│   ├── clean\_log.txt              # 清洗日志
│   └── dedup\_list.csv             # 去重清单
├── runs/                          # 训练输出，不入库
├── requirements.txt
├── .gitignore
└── README.md
```

## 3 环境依赖

```
Python 3.10
torch==2.4.0
ultralytics==8.3.0
opencv-python==4.9.0.80
numpy==1.26.4
imagehash==4.3.1
tqdm==4.66.1
Pillow==10.2.0
```

安装：

```
pip install -r requirements.txt
```

## 4 数据获取与放置

1. 在 Roboflow Universe 搜索 Kitchen Utensils Detection（v1），以 YOLOv8/YOLO 格式导出。
2. 解压后按如下结构放置，图像与标注文件同名不同后缀：

```
dataset/raw/images/{train,valid,test}/\*.jpg
dataset/raw/labels/{train,valid,test}/\*.txt
```

3. 修改 `configs/data.yaml` 中的 `path`、`train`、`val`、`test` 四个路径字段。
4. 数据集体积较大，不纳入版本管理，`.gitignore` 已排除 `dataset/` 与 `runs/`。

## 5 运行步骤

第一步，数据清洗：

```
python data\_clean.py
```

脚本内部的输入输出路径在文件头部的常量处修改（RAW\_IMG\_DIR、RAW\_LABEL\_DIR、CLEAN\_IMG\_DIR、CLEAN\_LABEL\_DIR）。运行后输出 cleaned 目录、clean\_log.txt、dedup\_list.csv，日志末尾给出“截断越界标注总数”与“删除极小标注框总数”两项统计。

第二步，基线训练：

```
python train\_baseline\_yolov10n.py
```

训练 100 轮，输入 640×640，批大小 8，优化器 SGD，初始学习率 0.01 余弦退火，随机种子 42。输出位于 `runs/train/baseline\_yolov10n/`，含 best.pt、last.pt、results.csv 与混淆矩阵、PR 曲线。

第三步，评估（复用 ultralytics 内置接口，不单独编写 val.py）：

```
python -c "from ultralytics import YOLO; YOLO('runs/train/baseline\_yolov10n/weights/best.pt').val(data='configs/data.yaml')"
```

## 6 清洗规则摘要

|问题类型|判据|处理|
|-|-|-|
|漏标图像|图像有、标注为空或缺失，且人工确认为漏标|删除图像及空标注文件|
|空标注文件|txt 存在但无有效行|随漏标图像一并删除|
|近重复图像|pHash 汉明距离 ≤3，按场景聚组|每组保留 1 张，优先保留训练集样本|
|坐标越界框|归一化坐标越出 \[0,1]|截断回 \[0,1]，保留实例|
|极小标注框|宽或高小于 0.01|删除该条标注|
|无目标负样本|图像有、无可标注目标|保留并标记，按负样本参与训练|

## 7 参考来源

* Ultralytics YOLO 官方仓库与文档（v8.3.0），训练脚本在其检测示例基础上改写，修改点见报告 5.6 节。
* 教材：赵卫东. 深度学习及其应用\[M]. 北京: 人民邮电出版社, 2026.

## 8 说明

本仓库代码用于课程实验，数据集遵循其原始开源许可，仅作教学用途，不用于商业分发。

