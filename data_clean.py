"""数据清洗脚本（M2）

处理内容：
  1. 图像与标注配对校验（按 split 遍历 train/valid/test）
  2. 近重复图像去除：pHash 汉明距离 <= HAMMING_THRESH，贪心聚组，每组保留 1 张，优先保留训练集样本
     （跨 split 统一去重，顺带消除训练集与验证/测试集之间的重复泄漏）
  3. 坐标越界框：截断回 [0,1]，保留实例
  4. 极小标注框：宽或高 < MIN_BOX_SIZE 时删除该条标注
  5. 负样本：图像存在但标注为空，且不在人工确认的漏标清单内，保留为负样本（参与训练）
  6. 人工确认漏标的图像：写入 MISLABELED，删除图像与标注

输出：dataset/cleaned/{images,labels}/{train,valid,test}/ 与 dataset/clean_log.txt

用法：python data_clean.py
"""
import os
import random
import shutil

import imagehash
import tqdm
from PIL import Image

# ===================== 配置 =====================
RAW_ROOT = './dataset/raw'
CLEAN_ROOT = './dataset/cleaned'
LOG_FILE = './dataset/clean_log.txt'
SPLITS = ['train', 'valid', 'test']

HAMMING_THRESH = 3        # pHash 汉明距离阈值
MIN_BOX_SIZE = 0.01       # 极小框判据（归一化宽或高）

# 人工确认的漏标图像（文件名不含后缀），这些图像会被删除。
# 例如：MISLABELED = {'img_0012', 'img_0345'}
MISLABELED = set()

SEED = 42
random.seed(SEED)


def read_split(split):
    """读取某个 split 下的图像与标注文件名集合。"""
    img_dir = os.path.join(RAW_ROOT, 'images', split)
    lbl_dir = os.path.join(RAW_ROOT, 'labels', split)
    imgs = {os.path.splitext(f)[0] for f in os.listdir(img_dir) if f.lower().endswith('.jpg')}
    lbls = {os.path.splitext(f)[0] for f in os.listdir(lbl_dir) if f.endswith('.txt')}
    return img_dir, lbl_dir, imgs, lbls


def main():
    for split in SPLITS:
        os.makedirs(os.path.join(CLEAN_ROOT, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(CLEAN_ROOT, 'labels', split), exist_ok=True)

    log = open(LOG_FILE, 'w', encoding='utf-8')
    log.write('数据清洗日志\n')

    # ---------- 1. 配对校验 ----------
    # 按 split 记录 (split, name) 与全局图像路径表
    pairs = []
    total_img = 0
    for split in SPLITS:
        img_dir, lbl_dir, imgs, lbls = read_split(split)
        total_img += len(imgs)
        no_label = imgs - lbls
        no_img = lbls - imgs
        log.write('[%s] 无标注图像的候选（%d 个）：%s\n' % (split, len(no_label), sorted(no_label)))
        log.write('[%s] 无图像标注文件（%d 个）：%s\n' % (split, len(no_img), sorted(no_img)))
        for name in sorted(imgs):
            pairs.append((split, name))

    # ---------- 2. pHash 去重（跨 split，优先保留 train） ----------
    # 先算哈希
    hashes = {}
    for split, name in tqdm.tqdm(pairs, desc='计算 pHash'):
        p = os.path.join(RAW_ROOT, 'images', split, name + '.jpg')
        try:
            with Image.open(p) as im:
                hashes[(split, name)] = imagehash.phash(im.convert('RGB').resize((256, 256)))
        except Exception as e:
            log.write('图像读取失败，跳过：%s/%s.jpg（%s）\n' % (split, name, e))

    # 排序：train 优先，其次 valid、test，组内按名称稳定排序
    order = {'train': 0, 'valid': 1, 'test': 2}
    ordered = sorted(hashes.keys(), key=lambda k: (order[k[0]], k[1]))

    kept, refs = [], []          # refs: [(hash, key)]
    for key in ordered:
        h = hashes[key]
        dup_of, dup_dist = None, None
        for kh, ref in refs:
            dist = h - kh                     # 汉明距离
            if dist <= HAMMING_THRESH:
                dup_of, dup_dist = ref, dist
                break
        if dup_of is None:
            kept.append(key)
            refs.append((h, key))
        else:
            log.write('近重复图像删除：%s/%s，保留：%s/%s（汉明距离 %d）\n'
                      % (key[0], key[1], dup_of[0], dup_of[1], dup_dist))

    # ---------- 3~6. 标注处理 ----------
    clip_cnt = 0
    del_box_cnt = 0
    neg_cnt = 0
    mis_cnt = 0
    final = {'train': 0, 'valid': 0, 'test': 0}

    for split, name in tqdm.tqdm(kept, desc='清洗标注'):
        lbl_path = os.path.join(RAW_ROOT, 'labels', split, name + '.txt')
        img_path = os.path.join(RAW_ROOT, 'images', split, name + '.jpg')

        if name in MISLABELED:                # 人工确认漏标：整张删除
            mis_cnt += 1
            log.write('人工确认漏标，删除：%s/%s\n' % (split, name))
            continue

        lines = []
        if os.path.exists(lbl_path):
            with open(lbl_path, 'r', encoding='utf-8') as f:
                lines = [ln.strip() for ln in f.readlines() if ln.strip()]

        new_lines = []
        for ln in lines:
            parts = ln.split()
            if len(parts) != 5:
                log.write('标注格式异常，删除该行：%s/%s.txt → %s\n' % (split, name, ln))
                continue
            cid = int(parts[0])
            xc, yc, w, h = map(float, parts[1:])

            if w < MIN_BOX_SIZE or h < MIN_BOX_SIZE:
                del_box_cnt += 1
                log.write('极小框删除：%s/%s.txt → %s\n' % (split, name, ln))
                continue

            x1, y1 = xc - w / 2, yc - h / 2
            x2, y2 = xc + w / 2, yc + h / 2
            if x1 < 0 or y1 < 0 or x2 > 1 or y2 > 1:
                x1, y1 = max(0.0, x1), max(0.0, y1)
                x2, y2 = min(1.0, x2), min(1.0, y2)
                w, h = x2 - x1, y2 - y1
                xc, yc = x1 + w / 2, y1 + h / 2
                clip_cnt += 1
                log.write('越界框截断：%s/%s.txt → %s ⇒ %.6f %.6f %.6f %.6f\n'
                          % (split, name, ln, xc, yc, w, h))

            new_lines.append('%d %.6f %.6f %.6f %.6f' % (cid, xc, yc, w, h))

        # 输出
        dst_img_dir = os.path.join(CLEAN_ROOT, 'images', split)
        dst_lbl_dir = os.path.join(CLEAN_ROOT, 'labels', split)
        shutil.copy(img_path, os.path.join(dst_img_dir, name + '.jpg'))
        with open(os.path.join(dst_lbl_dir, name + '.txt'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(new_lines))
        if not new_lines:
            neg_cnt += 1
            log.write('负样本（无目标，保留参与训练）：%s/%s\n' % (split, name))
        final[split] += 1

    # ---------- 汇总 ----------
    log.write('\n===== 汇总 =====\n')
    log.write('原始图像总数：%d\n' % total_img)
    log.write('保留图像总数：%d（train %d / valid %d / test %d）\n'
              % (sum(final.values()), final['train'], final['valid'], final['test']))
    log.write('近重复删除：%d\n' % (len(hashes) - len(kept)))
    log.write('人工漏标删除：%d\n' % mis_cnt)
    log.write('负样本保留：%d\n' % neg_cnt)
    log.write('截断越界标注总数：%d\n' % clip_cnt)
    log.write('删除极小标注框总数：%d\n' % del_box_cnt)
    log.close()
    print('清洗完成，日志：%s' % LOG_FILE)
    print('保留 %d 张（train %d / valid %d / test %d）'
          % (sum(final.values()), final['train'], final['valid'], final['test']))


if __name__ == '__main__':
    main()
#（注：内容由AI生成）
