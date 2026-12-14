# compare_models.py
"""
模型结果汇总对比脚本 compare_models.py
读取eval_result.csv，打印格式化对比表格
运行：python compare_models.py
"""
import csv
from pathlib import Path

def main():
    csv_path = Path("eval_result.csv")
    if not csv_path.exists():
        print("找不到 eval_result.csv，请先运行 eval_all.py")
        return

    rows_out = []
    with open(csv_path, "r", encoding="utf‑8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows_out.append(r)

    print("="*90)
    print(f"{'权重文件':<45}{'Precision':<12}{'Recall':<12}{'mAP@0.5':<12}{'mAP@0.5:0.95':<12}")
    print("="*90)
    for item in rows_out:
        wp = Path(item["weight_path"])
        short_name = wp.parent.parent.name
        p = item["precision"] if item["precision"] else "‑"
        r = item["recall"] if item["recall"] else "‑"
        m50 = item["mAP50"] if item["mAP50"] else "‑"
        m5095 = item["mAP50‑95"] if item["mAP50‑95"] else "‑"
        print(f"{short_name:<45}{p:<12}{r:<12}{m50:<12}{m5095:<12}")

    # ============ 可选，如果你本地有matplotlib，取消注释可以直接输出柱状图图片 ============
    # import matplotlib.pyplot as plt
    # names = []
    # map50_list = []
    # map5095_list = []
    # for item in rows_out:
    #     if item["mAP50"] in (None,""):
    #         continue
    #     wp = Path(item["weight_path"])
    #     names.append(wp.parent.parent.name)
    #     map50_list.append(float(item["mAP50"]))
    #     map5095_list.append(float(item["mAP50‑95"]))
    # x = list(range(len(names)))
    # width = 0.35
    # plt.bar([i‑width/2 for i in x], map50_list, width=width, label="mAP@0.5")
    # plt.bar([i+width/2 for i in x], map5095_list, width=width, label="mAP@0.5:0.95")
    # plt.xticks(x, names, rotation=15)
    # plt.legend()
    # plt.title("Models Compare")
    # plt.tight_layout()
    # plt.savefig("model_compare.png", dpi=150)
    # plt.close()
    # print("\n图片已保存 model_compare.png")

if __name__ == "__main__":
    main()
