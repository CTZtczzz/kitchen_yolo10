"""多模型结果汇总与绘图。

读取 eval_all.py 生成的 eval_result.csv，打印对比表，并输出两张图：
  fig1_model_metrics.png  三个模型的 P / R / mAP@0.5 / mAP@0.5:0.95 分组柱状图
  fig2_tune_compare.png   三个模型调参前后 mAP@0.5 对比

用法：python compare_models.py
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import pandas as pd

# ---- 中文字体：按顺序找本机已装字体，找不到则退回英文标签 ----
CJK_CANDIDATES = ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC',
                  'Source Han Sans SC', 'WenQuanYi Zen Hei', 'PingFang SC']
available = {f.name for f in fm.fontManager.ttflist}
cjk = next((n for n in CJK_CANDIDATES if n in available), None)
if cjk:
    plt.rcParams['font.family'] = cjk
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.grid'] = True
plt.rcParams['axes.grid.axis'] = 'y'
plt.rcParams['grid.alpha'] = 0.25
plt.rcParams['grid.linestyle'] = '--'

T_MP50 = 'mAP@0.5'
T_TUNE_BEFORE = '调参前' if cjk else 'before'
T_TUNE_AFTER = '调参后' if cjk else 'after'
YLABEL = '指标数值' if cjk else 'value'
YLABEL_TUNE = 'mAP@0.5' 


def main():
    csv_path = Path('eval_result.csv')
    if not csv_path.exists():
        print('找不到 eval_result.csv，请先运行 eval_all.py')
        return

    df = pd.read_csv(csv_path)
    # 兼容旧版 csv：模型名列可能叫 weight_path
    if 'model' not in df.columns and 'weight_path' in df.columns:
        df = df.rename(columns={'weight_path': 'model'})
    if 'model' not in df.columns:
        print('csv 缺少 model 列，无法汇总')
        return
    models = list(df['model'])

    # ---- 控制台表格 ----
    print('=' * 78)
    print('%-12s%-12s%-12s%-12s%-14s' % ('model', 'Precision', 'Recall', 'mAP@0.5', 'mAP@0.5:0.95'))
    print('=' * 78)
    for _, r in df.iterrows():
        print('%-12s%-12s%-12s%-12s%-14s' % (
            r['model'], r['precision'], r['recall'], r['mAP50'], r['mAP50_95']))
    print('=' * 78)

    # ---- 图1：四项指标分组柱状图 ----
    metrics = ['precision', 'recall', 'mAP50', 'mAP50_95']
    labels = ['Precision', 'Recall', 'mAP@0.5', 'mAP@0.5:0.95']
    colors = ['#2E5E8E', '#C0504D', '#7F9A3C']
    w = 0.26
    x = list(range(len(metrics)))

    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    for i, (_, row) in enumerate(df.iterrows()):
        vals = [float(row[m]) for m in metrics]
        pos = [xi + (i - 1) * w for xi in x]
        bars = ax.bar(pos, vals, w, label=row['model'], color=colors[i % len(colors)],
                      edgecolor='none')
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, '%.3f' % v,
                    ha='center', va='bottom', fontsize=7.2, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(YLABEL)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, ncol=len(models), loc='upper center',
              bbox_to_anchor=(0.5, 1.12))
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.86, bottom=0.12)
    fig.savefig('fig1_model_metrics.png', dpi=300)
    plt.close(fig)

    # ---- 图2：调参前后 mAP@0.5 ----
    if {'before_tune', 'after_tune'}.issubset(df.columns):
        before = [float(v) for v in df['before_tune']]
        after = [float(v) for v in df['after_tune']]
        x = list(range(len(models)))
        fig, ax = plt.subplots(figsize=(6.6, 3.6))
        b1 = ax.bar([i - 0.19 for i in x], before, 0.36, label=T_TUNE_BEFORE,
                    color='#A6A6A6', edgecolor='none')
        b2 = ax.bar([i + 0.19 for i in x], after, 0.36, label=T_TUNE_AFTER,
                    color='#2E5E8E', edgecolor='none')
        for b, v in zip(b1, before):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, '%.3f' % v,
                    ha='center', va='bottom', fontsize=8.6)
        for b, v, v0 in zip(b2, after, before):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, '%.3f' % v,
                    ha='center', va='bottom', fontsize=8.6, color='#1F3864', weight='bold')
            ax.text(b.get_x() + b.get_width() / 2, v + 0.055, '(%+.3f)' % (v - v0),
                    ha='center', va='bottom', fontsize=8, color='#C0504D')
        ax.set_xticks(x)
        ax.set_xticklabels(models)          # 关键：模型名，避免显示成 -0.5~2.5 的数字刻度
        ax.set_ylabel(YLABEL_TUNE)
        ax.set_ylim(0, 0.95)
        ax.legend(frameon=False, ncol=2, loc='upper left')
        ax.set_axisbelow(True)
        fig.subplots_adjust(left=0.1, right=0.98, top=0.96, bottom=0.13)
        fig.savefig('fig2_tune_compare.png', dpi=300)
        plt.close(fig)
    else:
        print('csv 中没有 before_tune / after_tune 列，跳过图2')

    print('\n已生成：fig1_model_metrics.png、fig2_tune_compare.png')


if __name__ == '__main__':
    main()
#（注：内容由AI生成）
