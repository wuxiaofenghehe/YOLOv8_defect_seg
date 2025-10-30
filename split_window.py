import os
import cv2
import numpy as np
from tqdm import tqdm

def yolo_to_xyxy(x, y, w, h, img_w, img_h):
    """YOLO 格式 (x, y, w, h) → 绝对坐标 (x1, y1, x2, y2)"""
    x1 = (x - w / 2) * img_w
    y1 = (y - h / 2) * img_h
    x2 = (x + w / 2) * img_w
    y2 = (y + h / 2) * img_h
    return x1, y1, x2, y2

def xyxy_to_yolo(x1, y1, x2, y2, crop_w, crop_h):
    """绝对坐标 → YOLO 格式相对坐标"""
    x = (x1 + x2) / 2 / crop_w
    y = (y1 + y2) / 2 / crop_h
    w = (x2 - x1) / crop_w
    h = (y2 - y1) / crop_h
    return x, y, w, h

def crop_image_and_labels(img_path, label_path, save_img_dir, save_label_dir,
                          crop_size=640, overlap=0.2, min_area_ratio=0.1):
    img = cv2.imread(img_path)
    if img is None:
        print(f"⚠️ Cannot read image: {img_path}")
        return
    h, w, _ = img.shape
    step = int(crop_size * (1 - overlap))

    # 读取标签
    labels = []
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            for line in f.readlines():
                cls, x, y, bw, bh = map(float, line.strip().split())
                labels.append((int(cls), x, y, bw, bh))

    img_name = os.path.splitext(os.path.basename(img_path))[0]

    # 滑动窗口切片
    for y0 in range(0, h, step):
        for x0 in range(0, w, step):
            x1 = x0 + crop_size
            y1 = y0 + crop_size
            if x1 > w or y1 > h:
                continue

            crop = img[y0:y1, x0:x1]
            crop_labels = []

            for cls, x, y, bw, bh in labels:
                bx1, by1, bx2, by2 = yolo_to_xyxy(x, y, bw, bh, w, h)

                # 计算目标与裁剪框的交集
                inter_x1 = max(bx1, x0)
                inter_y1 = max(by1, y0)
                inter_x2 = min(bx2, x1)
                inter_y2 = min(by2, y1)

                inter_w = max(0, inter_x2 - inter_x1)
                inter_h = max(0, inter_y2 - inter_y1)
                inter_area = inter_w * inter_h
                box_area = (bx2 - bx1) * (by2 - by1)

                # 如果交集面积足够大，则保留目标
                if inter_area / box_area > min_area_ratio:
                    # 裁剪后坐标
                    new_x1 = inter_x1 - x0
                    new_y1 = inter_y1 - y0
                    new_x2 = inter_x2 - x0
                    new_y2 = inter_y2 - y0

                    # 转换为 YOLO 格式
                    new_x, new_y, new_w, new_h = xyxy_to_yolo(
                        new_x1, new_y1, new_x2, new_y2, crop_size, crop_size
                    )
                    crop_labels.append((cls, new_x, new_y, new_w, new_h))

            # 保存小图及对应标签
            if len(crop_labels) > 0:
                img_save_name = f"{img_name}_{y0}_{x0}.jpg"
                label_save_name = f"{img_name}_{y0}_{x0}.txt"
                cv2.imwrite(os.path.join(save_img_dir, img_save_name), crop)

                with open(os.path.join(save_label_dir, label_save_name), 'w') as f:
                    for cls, x, y, w_, h_ in crop_labels:
                        f.write(f"{cls} {x:.6f} {y:.6f} {w_:.6f} {h_:.6f}\n")

def process_dataset(image_dir, label_dir, save_root, crop_size=640, overlap=0.2):
    save_img_dir = os.path.join(save_root, "images")
    save_label_dir = os.path.join(save_root, "labels")
    os.makedirs(save_img_dir, exist_ok=True)
    os.makedirs(save_label_dir, exist_ok=True)

    img_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp'))]
    if not img_files:
        print(f"⚠️ No image files found in {image_dir}")
        return
    for img_name in tqdm(img_files, desc="Processing images"):
        img_path = os.path.join(image_dir, img_name)
        label_path = os.path.join(label_dir, os.path.splitext(img_name)[0] + ".txt")

        crop_image_and_labels(img_path, label_path, save_img_dir, save_label_dir,
                              crop_size=crop_size, overlap=overlap)

if __name__ == "__main__":
    process_dataset(
        image_dir=r"D:\EdgeDownload\ultralytics-main\data\images",
        label_dir=r"D:\EdgeDownload\ultralytics-main\data\label",
        save_root=r"D:\EdgeDownload\ultralytics-main\data\split_data/",
        crop_size=512,
        overlap=0.1
    )
