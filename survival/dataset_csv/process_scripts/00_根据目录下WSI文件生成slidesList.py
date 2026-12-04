import os
import csv

def collect_svs_to_csv(root_dir, output_csv, label_value):
    """
    递归统计 root_dir 下所有 .svs 文件，
    提取去掉后缀的文件名作为 slide_id，
    并保存为包含 slide_id 和 label 两列的 CSV 文件。

    Args:
        root_dir (str): 根目录
        output_csv (str): 输出 CSV 文件路径
        label_value (str/int/float): 自定义标签值
    """
    results = []

    for current_root, _, files in os.walk(root_dir):
        for file_name in files:
            if file_name.lower().endswith(".svs"):

                results.append([file_name, label_value])

    # 可选：按 slide_id 排序
    results.sort(key=lambda x: x[0])

    with open(output_csv, mode="w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["slide_id", "label"])
        writer.writerows(results)

    print(f"共找到 {len(results)} 个 .svs 文件")
    print(f"结果已保存到: {output_csv}")


if __name__ == "__main__":
    root_dir = 'data/Cancer_imaging_archive_datasets/CPTAC-GBM/'                     # 替换成你的SVS根目录
    output_csv = "./tcga_slides_list/CPTAC_GBM_slides.csv"            # 输出 csv 文件名
    label_value = "GBM"                                        # 这里自定义 label

    collect_svs_to_csv(root_dir, output_csv, label_value)
