# eval_all.py
"""
批量评估脚本 eval_all.py
统一置信度0.25，NMS‑IoU=0.45；输出每个模型指标，保存eval_result.csv
使用：python eval_all.py --data configs/data.yaml
"""
import argparse
import csv
from pathlib import Path
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="configs/data.yaml", help="数据集yaml路径")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU")
    args = parser.parse_args()

    # 填写你的各个模型best.pt权重路径
    weight_paths = [
        "./runs/train/baseline_yolov10n/weights/best.pt",
        "./runs/train/yolov8s_train/weights/best.pt",
        "./runs/train/ssd300_train/weights/best.pt"
    ]

    out_csv = Path("eval_result.csv")
    header = ["weight_path","precision","recall","mAP50","mAP50‑95"]
    rows = []

    for wp in weight_paths:
        wp = Path(wp)
        if not wp.exists():
            print(f"跳过，权重不存在：{wp}")
            row = [str(wp), None, None, None, None]
            rows.append(row)
            continue
        print(f"\n===== 评估模型 {wp.name} =====")
        model = YOLO(str(wp))
        # 统一val评估，使用val集
        metrics = model.val(
            data=args.data,
            conf=args.conf,
            iou=args.iou,
            split="val",
            verbose=True
        )
        precision = metrics.box.mp
        recall = metrics.box.mr
        map50 = metrics.box.map50
        map5095 = metrics.box.map
        row = [str(wp), precision, recall, map50, map5095]
        rows.append(row)
        print(f"precision:{precision:.4f} recall:{recall:.4f} mAP50:{map50:.4f} mAP50‑95:{map5095:.4f}")

    # 写入csv
    with open(out_csv, "w", newline="", encoding="utf‑8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"\n评估结果保存到 {out_csv.resolve()}")


if __name__ == "__main__":
    main()
