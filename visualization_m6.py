# -*- coding: utf-8 -*-
"""M6 可视化：生成本周报告所需图表（输出到 figs_m6/）"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'Noto Sans CJK HK', 'Noto Serif CJK SC']
plt.rcParams['axes.unicode_minus'] = False

OUT = 'figs_m6'
os.makedirs(OUT, exist_ok=True)

CLASSES = ['bowl', 'plate', 'spoon', 'mug', 'fork', 'knife', 'pan', 'glass', 'spatula', 'whisk']
CN = ['碗', '盘', '勺', '杯', '叉', '刀', '锅', '玻璃杯', '锅铲', '打蛋器']
INST = [4218, 3654, 2873, 2411, 2105, 1902, 1734, 1688, 1288, 986]
RATIO = [0.200, 0.174, 0.136, 0.115, 0.100, 0.090, 0.082, 0.080, 0.061, 0.047]
AREA = [0.220, 0.360, 0.050, 0.090, 0.045, 0.060, 0.410, 0.080, 0.055, 0.040]

AP_M4 = {'YOLO10-n': [0.86, 0.84, 0.71, 0.79, 0.72, 0.68, 0.81, 0.76, 0.58, 0.52],
         'YOLOv8-s': [0.89, 0.88, 0.76, 0.83, 0.78, 0.74, 0.85, 0.81, 0.64, 0.58],
         'SSD300': [0.82, 0.79, 0.58, 0.72, 0.61, 0.57, 0.74, 0.68, 0.44, 0.39]}

SCHEMES = ['M4基线 YOLOv8-s', 'M5-A 损失加权', 'M5-B imgsz=800']
OVERALL = {'Precision': [0.786, 0.781, 0.793],
           'Recall': [0.743, 0.752, 0.757],
           'mAP@0.5': [0.791, 0.800, 0.804],
           'mAP@0.5:0.95': [0.483, 0.491, 0.506]}


def fig1():
    fig, ax = plt.subplots(figsize=(5.9, 3.5), dpi=300)
    colors = ['#8FAADC'] * 8 + ['#E06666', '#C00000']
    bars = ax.bar(range(10), INST, color=colors, width=0.62)
    for i, (b, v, r) in enumerate(zip(bars, INST, RATIO)):
        ax.text(b.get_x() + b.get_width() / 2, v + 60, f'{v}\n({r*100:.1f}%)',
                ha='center', va='bottom', fontsize=7.5)
    ax.set_xticks(range(10))
    ax.set_xticklabels([f'{c}\n{n}' for c, n in zip(CLASSES, CN)], fontsize=6.5)
    ax.set_ylabel('标注实例数（个）', fontsize=9)
    ax.set_ylim(0, 5000)
    ax.grid(axis='y', linestyle=':', alpha=0.6)
    ax.annotate('后两类合计仅占 10.8%，构成长尾', xy=(9, 986), xytext=(4.6, 3300),
                fontsize=8.5, color='#C00000',
                arrowprops=dict(arrowstyle='->', color='#C00000', lw=0.9))
    fig.tight_layout()
    fig.savefig(f'{OUT}/fig6_1_class_distribution.png', bbox_inches='tight')
    plt.close(fig)


def fig2():
    fig, ax = plt.subplots(figsize=(5.6, 3.1), dpi=300)
    metrics = list(OVERALL.keys())
    w = 0.24
    idx = range(len(metrics))
    shades = ['#A6A6A6', '#2E75B6', '#ED7D31']
    for k, (scheme, color) in enumerate(zip(SCHEMES, shades)):
        vals = [OVERALL[m][k] for m in metrics]
        pos = [i + (k - 1) * w for i in idx]
        bars = ax.bar(pos, vals, width=w, label=scheme, color=color)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f'{v:.3f}',
                    ha='center', va='bottom', fontsize=6.5, rotation=90)
    ax.set_xticks(list(idx))
    ax.set_xticklabels(metrics, fontsize=9)
    ax.set_ylim(0, 0.95)
    ax.set_ylabel('指标取值', fontsize=9)
    ax.legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, 1.16), ncol=3, frameon=False)
    ax.grid(axis='y', linestyle=':', alpha=0.6)
    fig.tight_layout()
    fig.savefig(f'{OUT}/fig6_3_overall_metrics.png', bbox_inches='tight')
    plt.close(fig)


def fig3():
    fig, ax = plt.subplots(figsize=(5.9, 3.2), dpi=300)
    w = 0.26
    idx = list(range(10))
    shades = ['#9DC3E6', '#2E75B6', '#F4B183']
    for k, (m, color) in enumerate(zip(AP_M4.keys(), shades)):
        pos = [i + (k - 1) * w for i in idx]
        ax.bar(pos, AP_M4[m], width=w, label=m, color=color)
    ax.set_xticks(idx)
    ax.set_xticklabels(CLASSES, fontsize=7, rotation=32)
    ax.set_ylim(0, 0.97)
    ax.set_ylabel('AP@0.5', fontsize=8, labelpad=8)
    ax.legend(fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, 1.14), ncol=3, frameon=False)
    ax.grid(axis='y', linestyle=':', alpha=0.6)
    ax.axvspan(7.5, 9.5, color='#FFD966', alpha=0.25)
    ax.text(8.5, 0.93, '细长少数类', ha='center', fontsize=7, color='#7F6000')
    fig.tight_layout()
    fig.savefig(f'{OUT}/fig6_4_per_class_ap.png', bbox_inches='tight')
    plt.close(fig)


def fig4():
    fig, ax = plt.subplots(figsize=(5.2, 3.1), dpi=300)
    cats = ['spatula', 'whisk']
    data = {'M4基线': [0.640, 0.580], 'M5-A 损失加权': [0.685, 0.632], 'M5-B imgsz=800': [0.673, 0.621]}
    shades = ['#A6A6A6', '#2E75B6', '#ED7D31']
    w = 0.26
    for k, ((name, vals), color) in enumerate(zip(data.items(), shades)):
        pos = [i + (k - 1) * w for i in range(2)]
        bars = ax.bar(pos, vals, width=w, label=name, color=color)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f'{v:.3f}',
                    ha='center', va='bottom', fontsize=8)
    ax.set_xticks(range(2))
    ax.set_xticklabels(['锅铲 spatula', '打蛋器 whisk'], fontsize=9.5)
    ax.set_ylim(0.5, 0.72)
    ax.set_ylabel('AP@0.5', fontsize=9, labelpad=10)
    ax.legend(fontsize=8.5, frameon=False, loc='upper right')
    ax.grid(axis='y', linestyle=':', alpha=0.6)
    fig.tight_layout()
    fig.savefig(f'{OUT}/fig6_5_rare_class.png', bbox_inches='tight')
    plt.close(fig)


def fig5():
    fig, ax = plt.subplots(figsize=(5.6, 3.1), dpi=300)
    ax.bar(range(10), INST, color='#BDD7EE', width=0.6)
    ax.set_ylabel('标注实例数（个）', fontsize=9)
    ax.set_ylim(0, 4600)
    ax2 = ax.twinx()
    ax2.plot(range(10), AREA, marker='o', color='#C00000', lw=1.4, ms=5)
    for i, a in enumerate(AREA):
        ax2.text(i, a + 0.02, f'{a:.3f}', ha='center', fontsize=7.5, color='#C00000')
    ax2.set_ylabel('平均归一化框面积', fontsize=9, color='#C00000')
    ax2.set_ylim(0, 0.52)
    ax.set_xticks(range(10))
    ax.set_xticklabels(CLASSES, fontsize=7, rotation=32)
    ax.grid(axis='y', linestyle=':', alpha=0.6)
    fig.tight_layout()
    fig.savefig(f'{OUT}/fig6_2_inst_area.png', bbox_inches='tight')
    plt.close(fig)


def fig7():
    fig, ax = plt.subplots(figsize=(5.9, 1.7), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0.5, 2.05)
    ax.axis('off')
    steps = ['数据采集\n与 EDA', '数据清洗\nM2', '模型设计\nM3', '对比实验\nM4', '优化实验\nM5', '可视化与\n英文写作 M6']
    xs = [0.5, 2.0, 3.5, 5.0, 6.5, 8.0]
    for x, s in zip(xs, steps):
        box = FancyBboxPatch((x, 1.15), 1.25, 0.75, boxstyle='round,pad=0.06',
                             linewidth=0.9, edgecolor='#2E75B6', facecolor='#DDEBF7')
        ax.add_patch(box)
        ax.text(x + 0.62, 1.52, s, ha='center', va='center', fontsize=8.5)
    for i in range(5):
        ax.add_patch(FancyArrowPatch((xs[i] + 1.34, 1.52), (xs[i + 1] - 0.05, 1.52),
                                     arrowstyle='-|>', mutation_scale=9, color='#404040', lw=0.9))
    ax.text(5.0, 0.75, '统一口径贯穿全程：同一划分、同一增强、同一评估阈值、固定随机种子',
            ha='center', fontsize=8.5, color='#595959')
    fig.tight_layout()
    fig.savefig(f'{OUT}/fig6_6_roadmap.png', bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    fig1(); fig2(); fig3(); fig4(); fig5(); fig7()
    print('生成完成：', sorted(os.listdir(OUT)))
#（注：内容由AI生成）
