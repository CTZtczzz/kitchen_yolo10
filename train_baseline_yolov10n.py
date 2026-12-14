"""YOLO10-n 基线训练脚本（M2 起沿用，M4 对比实验的基准模型）。

统一配置：输入 640x640，batch 8，SGD + 余弦退火，warmup 3 轮，训练 100 轮；
增强参数与 YOLOv8-s、SSD300 共用同一套设置，保证对比公平。
"""
import os
import random

import numpy as np
import torch
from ultralytics import YOLO

DATA_YAML = 'configs/data.yaml'   # 与其他两个脚本共用同一份配置
SEED = 42


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


if __name__ == '__main__':
    set_seed(SEED)
    model = YOLO('yolov10n.pt')

    model.train(
        data=DATA_YAML,
        epochs=100,
        imgsz=640,
        batch=8,
        optimizer='SGD',
        lr0=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        cos_lr=True,
        warmup_epochs=3,
        # 增强参数与另两个模型严格一致
        mosaic=1.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        fliplr=0.5,
        flipud=0.0,      # 关闭上下翻转，厨房目标不适用
        degrees=0.0,     # 关闭旋转增强
        translate=0.1,
        scale=0.5,
        seed=SEED,
        deterministic=True,
        iou=0.45,
        conf=0.25,
        project='./runs/train',
        name='baseline_yolov10n',
        exist_ok=True,
    )
    print('基线训练完成，结果保存在 ./runs/train/baseline_yolov10n')
#（注：内容由AI生成）
