from ultralytics import YOLO

# 配置
DATA_YAML = "./dataset/cleaned/data.yaml"
SEED = 42

if __name__ == "__main__":
    # 加载预训练权重
    model = YOLO("yolov10n.pt")

    # 训练参数
    results = model.train(
        data=DATA_YAML,
        epochs=100,
        imgsz=640,
        batch=8,
        optimizer="SGD",
        lr0=0.01,
        mosaic=1.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        flipud=0.0,      # 关闭上下旋转，厨房目标不适合
        degrees=0.0,     # 关闭旋转增强
        fliplr=0.5,
        translate=0.1,
        seed=SEED,
        iou=0.45,
        project="./runs/train",
        name="baseline_yolov10n"
    )
    print("基线训练完成，结果保存在 ./runs/train/baseline_yolov10n")
