# eval_all.py
"""
批量评估脚本：对 YOLO 系列模型（YOLO10-n、YOLOv8-s）统一口径评估。

统一设置：置信度 conf=0.25，NMS IoU=0.45，指标定义沿用 COCO。
输出：eval_result.csv（整体指标）+ class_ap.csv（分类别 AP）

说明：SSD300 不基于 ultralytics，无法用 YOLO() 加载权重，
      其评估在 train_ssd300.py 内置的 evaluate_map 中完成，阈值与本脚本保持一致。

用法：python eval_all.py --data configs/data.yaml
"""
import argparse
import csv
from pathlib import Path

from ultralytics import YOLO

# 只放 ultralytics 格式的权重；SSD300 单独评估，不列入此处
WEIGHTS = [
    ('YOLO10-n', './runs/train/baseline_yolov10n/weights/best.pt'),
    ('YOLOv8-s', './runs/train/yolov8s/weights/best.pt'),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=str, default='configs/data.yaml')
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--iou', type=float, default=0.45)
    ap.add_argument('--split', type=str, default='val')
    args = ap.parse_args()

    rows = []
    class_rows = []

    for name, wp in WEIGHTS:
        wp_path = Path(wp)
        if not wp_path.exists():
            print('权重不存在，跳过：%s' % wp_path)
            continue
        print('\n===== 评估 %s =====' % name)
        model = YOLO(str(wp_path))
        m = model.val(data=args.data, conf=args.conf, iou=args.iou,
                      split=args.split, verbose=True)

        p, r = float(m.box.mp), float(m.box.mr)
        m50, m5095 = float(m.box.map50), float(m.box.map)
        rows.append([name, '%.4f' % p, '%.4f' % r, '%.4f' % m50, '%.4f' % m5095])
        print('%s  P=%.4f R=%.4f mAP50=%.4f mAP50-95=%.4f' % (name, p, r, m50, m5095))

        # 分类别 AP（mAP@0.5 口径）
        names = m.names
        ap50 = m.box.ap50 if hasattr(m.box, 'ap50') else None
        if ap50 is not None:
            for idx, val in enumerate(ap50):
                class_rows.append([name, names[idx], '%.4f' % float(val)])

    with open('eval_result.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['model', 'precision', 'recall', 'mAP50', 'mAP50_95'])
        w.writerows(rows)
    print('\n整体指标已保存 -> eval_result.csv')

    if class_rows:
        with open('class_ap.csv', 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['model', 'class', 'ap50'])
            w.writerows(class_rows)
        print('分类别 AP 已保存 -> class_ap.csv')


if __name__ == '__main__':
    main()
#（注：内容由AI生成）
