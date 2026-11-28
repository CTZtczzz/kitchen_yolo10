import os
import imagehash
from PIL import Image
import tqdm
import random
import shutil

# =====================配置，后续真实运行时修改这里路径=====================
RAW_IMG_DIR = "./dataset/raw/images"
RAW_LABEL_DIR = "./dataset/raw/labels"
CLEAN_IMG_DIR = "./dataset/cleaned/images"
CLEAN_LABEL_DIR = "./dataset/cleaned/labels"
LOG_FILE = "./dataset/clean_log.txt"
SEED = 42
random.seed(SEED)

def main():
    os.makedirs(CLEAN_IMG_DIR, exist_ok=True)
    os.makedirs(CLEAN_LABEL_DIR, exist_ok=True)
    log_fp = open(LOG_FILE, "w", encoding="utf-8")
    log_fp.write("数据清洗日志\n")

    # 1 文件配对校验
    img_set = {f.replace(".jpg","") for f in os.listdir(RAW_IMG_DIR) if f.endswith(".jpg")}
    label_set = {f.replace(".txt","") for f in os.listdir(RAW_LABEL_DIR) if f.endswith(".txt")}
    no_label_imgs = img_set - label_set
    no_img_labels = label_set - img_set

    log_fp.write(f"无标注图像（剔除）：{len(no_label_imgs)}个 {list(no_label_imgs)}\n")
    log_fp.write(f"无图像标注文件（剔除）：{len(no_img_labels)}个 {list(no_img_labels)}\n")

    valid_names = img_set & label_set
    print(f"有效配对样本数：{len(valid_names)}")

    # 2 哈希去重
    hash_dict = {}
    keep_names = []
    for name in tqdm.tqdm(valid_names):
        img_path = os.path.join(RAW_IMG_DIR, name+".jpg")
        pil_img = Image.open(img_path).resize((256,256))
        h = imagehash.phash(pil_img)
        if h not in hash_dict:
            hash_dict[h] = name
            keep_names.append(name)
        else:
            log_fp.write(f"重复图像，删除：{name}，保留：{hash_dict[h]}\n")

    # 3 处理标注：越界坐标截断、过滤极小框
    del_bbox_cnt = 0
    clip_bbox_cnt = 0
    final_keep = []
    for name in tqdm.tqdm(keep_names):
        label_path = os.path.join(RAW_LABEL_DIR, name+".txt")
        new_lines = []
        with open(label_path,"r",encoding="utf-8") as f:
            lines = f.readlines()
        for line in lines:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            cid = int(parts[0])
            xc,yc,w,h = map(float, parts[1:])
            # 越界：截断到0~1，不删除
            if not (0 <= xc <=1 and 0<=yc<=1 and 0<=w<=1 and 0<=h<=1):
                xc = max(0.0, min(1.0, xc))
                yc = max(0.0, min(1.0, yc))
                w = max(0.0, min(1.0, w))
                h = max(0.0, min(1.0, h))
                clip_bbox_cnt += 1
                log_fp.write(f"{name}.txt 越界标注执行截断，原:{line.strip()} → 截断后：{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
                new_line = f"{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"
                new_lines.append(new_line)
                continue
            # 极小框判断，直接删除
            if w <0.01 or h <0.01:
                del_bbox_cnt +=1
                log_fp.write(f"{name}.txt 极小框标注删除：{line}\n")
                continue
            new_lines.append(line)
        # 写回清洗后标注
        if len(new_lines)>0:
            final_keep.append(name)
            with open(os.path.join(CLEAN_LABEL_DIR,name+".txt"),"w",encoding="utf-8") as fw:
                fw.write("\n".join(new_lines))
            # 复制图像
            shutil.copy(os.path.join(RAW_IMG_DIR,name+".jpg"), os.path.join(CLEAN_IMG_DIR,name+".jpg"))
        else:
            # 该图所有标注全部被过滤，不保留这张图像
            log_fp.write(f"{name}.txt：全部标注被过滤，丢弃该图像\n")

    log_fp.write(f"\n最终保留样本数量：{len(final_keep)}\n")
    log_fp.write(f"截断越界标注总数：{clip_bbox_cnt}\n")
    log_fp.write(f"删除极小标注框总数：{del_bbox_cnt}\n")
    log_fp.close()
    print("清洗脚本执行完成，日志保存在",LOG_FILE)

if __name__ == "__main__":
    main()
