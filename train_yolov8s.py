"""YOLOv8-s 训练脚本（M3）
与 M2 基线共用同一份数据配置与增强参数，仅模型与优化器设置不同。
"""
import argparse
import os
import random

import numpy as np
import torch
from ultralytics import YOLO


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


def parse_args():
    p = argparse.ArgumentParser(description='Train YOLOv8-s on kitchen utensils dataset')
    p.add_argument('--data', type=str, default='configs/data.yaml')
    p.add_argument('--weights', type=str, default='yolov8s.pt')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--lr0', type=float, default=0.01)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--name', type=str, default='yolov8s')
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    model = YOLO(args.weights)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        optimizer='SGD',
        lr0=args.lr0,
        momentum=0.937,
        weight_decay=0.0005,
        cos_lr=True,
        warmup_epochs=3,
        # 增强参数与 M2 基线严格一致
        mosaic=1.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        fliplr=0.5,
        flipud=0.0,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        seed=args.seed,
        deterministic=True,
        iou=0.45,
        conf=0.25,
        project='runs/train',
        name=args.name,
        exist_ok=False,
    )
    print('训练完成，结果目录：runs/train/%s' % args.name)


if __name__ == '__main__':
    main()
#（注：内容由AI生成）
