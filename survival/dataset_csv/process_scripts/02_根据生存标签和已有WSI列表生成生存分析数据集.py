#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os
import glob
import pandas as pd

# ====== 输入输出文件名 ======
dataset_type = "CPTAC" # TCGA / CPTAC
survival_file = "./output_survival_labels/cptac_gbm_survival_labels.csv"
slide_file = "./tcga_slides_list/CPTAC_GBM_slides.csv"
output_file = "./output_survival_dataset/CPTAC_GBM_survival.csv"

# patch目录：里面是以 slide_id（不含 .svs）命名的文件夹
patch_root = 'data/Cancer_imaging_archive_datasets/CPTAC-GBM/PKG-CPTAC-GBM_v16/GBM/single/'

# ====== 1. 读取 CSV ======
survival_df = pd.read_csv(survival_file)
slide_df = pd.read_csv(slide_file)

# 去掉列名可能存在的空格
survival_df.columns = survival_df.columns.str.strip()
slide_df.columns = slide_df.columns.str.strip()

# 去掉字符串字段前后空格
if "patient_id" in survival_df.columns:
    survival_df["patient_id"] = survival_df["patient_id"].astype(str).str.strip()

if "slide_id" in slide_df.columns:
    slide_df["slide_id"] = slide_df["slide_id"].astype(str).str.strip()

if "label" in slide_df.columns:
    slide_df["label"] = slide_df["label"].astype(str).str.strip()

# ====== 2. 从 slide_id 提取 patient_id ======
# TCGA slide 常见格式前12位就是 patient_id，例如 TCGA-49-6745
if dataset_type == "TCGA":
    slide_df["patient_id"] = slide_df["slide_id"].str[:12]
elif dataset_type == "CPTAC":
    slide_df["patient_id"] = slide_df["slide_id"].str[:9]
else:
    ValueError("未知dataset_type")


# ====== 3. 统计每个 slide_id 的 patch 数量 ======
def count_patches_for_slide(slide_id: str, patch_root: str) -> int:
    """
    对于 slide_id，例如:
    TCGA-49-6745-01Z-00-DX3.xxx.svs

    对应目录名为去掉 .svs 后:
    TCGA-49-6745-01Z-00-DX3.xxx 或 TCGA-49-6745-01Z-00-DX3

    统计该目录下 .jpeg 文件个数
    """
    slide_dir_name_try1 = slide_id[:-4] if slide_id.endswith(".svs") else slide_id
    slide_dir_name_try2 = slide_id[:23]
    slide_dir_try1 = os.path.join(patch_root, slide_dir_name_try1)
    slide_dir_try2 = os.path.join(patch_root, slide_dir_name_try2)

    slide_dir = None
    if os.path.isdir(slide_dir_try1):
        slide_dir = slide_dir_try1
    if os.path.isdir(slide_dir_try2):
        slide_dir = slide_dir_try2
    if slide_dir is None:
        return 0

    jpeg_files = glob.glob(os.path.join(slide_dir, "*.jpeg"))
    return len(jpeg_files)


slide_df["patch_count"] = slide_df["slide_id"].apply(lambda x: count_patches_for_slide(x, patch_root))

# ====== 4. 如果一个病人有多张 WSI，打印所有 slide_id 及其 patch 数量 ======
slide_count = slide_df.groupby("patient_id")["slide_id"].nunique()
multi_slide_patients = slide_count[slide_count > 1]

if len(multi_slide_patients) > 0:
    print("\n以下 patient_id 对应多个 slide_id，将只保留 patch 数量最多的那一张：")
    for patient_id, count in multi_slide_patients.items():
        sub_df = slide_df[slide_df["patient_id"] == patient_id][["slide_id", "patch_count"]].copy()
        print(f"\n{patient_id}: {count} 张 WSI")
        print(sub_df.to_string(index=False))
else:
    print("\n没有 patient_id 对应多个 slide_id 的情况。")

# ====== 5. 对每个 patient_id，只保留 patch_count 最大的那张 WSI ======
# 若有并列最大值，默认保留排序后的第一条
slide_df = (
    slide_df.sort_values(
        by=["patient_id", "patch_count", "slide_id"],
        ascending=[True, False, True]
    )
    .drop_duplicates(subset=["patient_id"], keep="first")
    .copy()
)

# ====== 6. 合并 survival 标签 ======
survival_use = survival_df[["patient_id", "OS_time", "event"]].copy()

merged_df = pd.merge(
    slide_df[["patient_id", "slide_id", "label", "patch_count"]],
    survival_use,
    on="patient_id",
    how="left"
)

# ====== 7. 先检查未匹配样本 ======
unmatched_df = merged_df[merged_df["OS_time"].isna() | merged_df["event"].isna()].copy()
if len(unmatched_df) > 0:
    print(f"\n有 {len(unmatched_df)} 条 slide 未匹配到 survival_labels.csv 中的 patient_id，这些样本不会加入结果集：")
    print(unmatched_df[["patient_id", "slide_id", "patch_count"]].to_string(index=False))
else:
    print("\n所有保留下来的 slide_id 都成功匹配到了 survival 标签。")

# ====== 8. 删掉未匹配样本，不加入结果集 ======
merged_df = merged_df.dropna(subset=["OS_time", "event"]).copy()
merged_df["event"] = merged_df["event"].astype(int)

# ====== 9. 调整列顺序 ======
merged_df = merged_df[["patient_id", "slide_id", "label", "patch_count", "OS_time", "event"]]

# ====== 10. 保存结果 ======
merged_df.to_csv(output_file, index=False, encoding="utf-8-sig")

print(f"\n合并完成，结果已保存到: {output_file}")
print(f"结果总行数: {len(merged_df)}")
