"""YOLOv8‑s M5‑A 优化实验：开启cls_pw类别损失加权
仅改动 cls_pw=True，其余超参与M4调参版本完全保持一致，单变量对照
epochs=100，close_mosaic=25，即第75轮之后关闭mosaic增强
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
    p = argparse.ArgumentParser(description='M5‑A YOLOv8‑s class loss weight experiment')
    p.add_argument('--data', type=str, default='configs/data.yaml')
    p.add_argument('--weights', type=str, default='yolov8s.pt')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--lr0', type=float, default=0.01)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--name', type=str, default='yolov8s_m5a')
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
        mosaic=1.0,
        close_mosaic=25,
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
        cls_pw=True,
        project='runs/train',
        name=args.name,
        exist_ok=False,
    )
    print('M5‑A训练完成，输出目录：runs/train/%s' % args.name)

if __name__ == '__main__':
    main()
