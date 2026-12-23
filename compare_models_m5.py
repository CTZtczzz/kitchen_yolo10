"""M5结果汇总绘图脚本
读取eval_result_m5.csv，绘制M4基线、M5‑A、M5‑B指标对比图
"""
import pandas as pd
import matplotlib.pyplot as plt

def set_chinese_font():
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False

def main():
    set_chinese_font()
    csv_path = "eval_result_m5.csv"
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"找不到 {csv_path}，请先运行eval_all.py完成评估输出csv文件")
        return

    print("=" * 100)
    print(f"{'实验组':<20}{'Precision':<12}{'Recall':<12}{'mAP@0.5':<12}{'mAP@0.5:0.95':<12}")
    print("=" * 100)
    for _, item in df.iterrows():
        exp_name = item["exp_name"]
        p = item["precision"]
        r = item["recall"]
        m50 = item["mAP50"]
        m5095 = item["mAP50_95"]
        print(f"{exp_name:<20}{p:<12.4f}{r:<12.4f}{m50:<12.4f}{m5095:<12.4f}")

    # 整体指标分组柱状图
    plt.figure(figsize=(11, 5.5))
    x = list(df["exp_name"])
    x_idx = list(range(len(x)))
    width = 0.2
    plt.bar([i - 1.5*width for i in x_idx], df["precision"], width=width, label="Precision")
    plt.bar([i - 0.5*width for i in x_idx], df["recall"], width=width, label="Recall")
    plt.bar([i + 0.5*width for i in x_idx], df["mAP50"], width=width, label="mAP@0.5")
    plt.bar([i + 1.5*width for i in x_idx], df["mAP50_95"], width=width, label="mAP@0.5:0.95")

    plt.ylim(0, 0.85)
    plt.xticks(x_idx, x)
    plt.legend()
    plt.title("图5‑1 M4基线与M5优化实验组指标对比")
    plt.tight_layout()
    plt.savefig("fig_m5_overall_metrics.png", dpi=300)
    plt.close()

    print("\n✅ M5绘图完成，输出图片：fig_m5_overall_metrics.png")

if __name__ == "__main__":
    main()
