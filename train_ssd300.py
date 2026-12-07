"""SSD300 训练脚本（M3）
说明：为与 YOLO 系列保持可比，输入统一为 640x640，增强参数调用与基线相同的设置。
标签由 YOLO 归一化中心点格式转换为角点坐标，再按 default box 做匹配。
"""
import argparse
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from ssd.model import build_ssd300          # 网络结构与 default box 配置
from ssd.data import KitchenDetection       # 数据集：读取 cleaned 目录
from ssd.loss import MultiBoxLoss           # 分类损失 + 定位损失


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    p = argparse.ArgumentParser(description='Train SSD300 on kitchen utensils dataset')
    p.add_argument('--data-root', type=str, default='dataset/cleaned')
    p.add_argument('--classes', type=int, default=10)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--momentum', type=float, default=0.9)
    p.add_argument('--weight-decay', type=float, default=5e-4)
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--out', type=str, default='runs/train/ssd300')
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_set = KitchenDetection(args.data_root, split='train', img_size=args.imgsz,
                                 augment=True, seed=args.seed)
    val_set = KitchenDetection(args.data_root, split='val', img_size=args.imgsz,
                               augment=False, seed=args.seed)
    train_loader = DataLoader(train_set, batch_size=args.batch, shuffle=True,
                              num_workers=4, collate_fn=train_set.collate)
    val_loader = DataLoader(val_set, batch_size=args.batch, shuffle=False,
                            num_workers=4, collate_fn=val_set.collate)

    net = build_ssd300(num_classes=args.classes, pretrained=True).to(device)
    criterion = MultiBoxLoss(num_classes=args.classes, overlap_thresh=0.5,
                             neg_pos_ratio=3, use_gpu=(device.type == 'cuda'))
    optimizer = torch.optim.SGD(net.parameters(), lr=args.lr,
                                momentum=args.momentum,
                                weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_map = 0.0
    for epoch in range(args.epochs):
        # warmup：前若干轮线性升温
        if epoch < args.warmup:
            scale = (epoch + 1) / args.warmup
            for g in optimizer.param_groups:
                g['lr'] = args.lr * scale

        net.train()
        for images, targets in train_loader:
            images = images.to(device)
            targets = [t.to(device) for t in targets]
            optimizer.zero_grad()
            out = net(images)
            loss_l, loss_c = criterion(out, targets)
            loss = loss_l + loss_c
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            optimizer.step()

        if epoch >= args.warmup:
            scheduler.step()

        # 验证：使用与 YOLO 相同的评估口径（conf=0.25, NMS IoU=0.45）
        net.eval()
        mAP = evaluate(net, val_loader, device, conf_thresh=0.25, nms_thresh=0.45)
        print('epoch %d, val mAP@0.5 = %.4f' % (epoch + 1, mAP))

        torch.save(net.state_dict(), os.path.join(args.out, 'last.pt'))
        if mAP > best_map:
            best_map = mAP
            torch.save(net.state_dict(), os.path.join(args.out, 'best.pt'))

    print('训练完成，最优 mAP@0.5 = %.4f，权重目录：%s' % (best_map, args.out))


def evaluate(net, loader, device, conf_thresh, nms_thresh):
    """占位实现：调用与 baseline 共用的评估工具，输出 mAP@0.5。"""
    from ssd.evaluate import evaluate_map
    return evaluate_map(net, loader, device, conf_thresh=conf_thresh, nms_thresh=nms_thresh)


if __name__ == '__main__':
    main()
#（注：内容由AI生成）
