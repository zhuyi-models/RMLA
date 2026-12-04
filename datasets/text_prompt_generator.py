#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os
from typing import List, Dict
from multiprocessing import Process

import numpy as np
import threading
import pandas as pd
import requests
from fontTools.ttx import process
from pandas.core.interchange.dataframe_protocol import DataFrame
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
from PIL import Image
import multiprocessing
from functools import partial


patches_root_path = 'saved_data/cropping_patches_data/'
uuid_name_file = 'dataset_csv/uuid_name_file.xlsx'
question_template = """
If you are an English-speaking histopathology expert, please provide a concise description of the cropped image taken from the whole slide image. You can describe the captured image from the following key aspects:

1. Morphological characteristics of cells
- Nuclear characteristics: Describing the size, shape, chromatin distribution, and nucleolar features of the nucleus.
- Cytoplasm ic characteristics: Observe the richness, granular texture, color, etc. of the cytoplasm.
- Cell boundaries: Whether the cell boundaries are clear, and whether there is any fusion or overlap.

2. Organizational structure characteristics
- Arrangement pattern: Describes the arrangement of cells and tissues, such as tubular, nest-like, sheet-like, etc.
- Stromal component: Observe the abundance, degree of fibrosis, and inflammatory cell infiltration of the stroma.
- Angiogenesis: Evaluate the formation of blood vessels within the tumor, encompassing vessel density, morphology, and distribution.

3. Image feature analysis
- Color and Texture: The color and texture features of an image can reflect the staining characteristics and cell density of tissues.
"""

# LLM model service urls, workload balance
model_service_url_list = [
    os.environ.get(
        "RMLA_DESCRIPTION_SERVICE_URL",
        "http://127.0.0.1:8000/generate_image_description",
    )
]

class_name_map = np.array(pd.read_excel(uuid_name_file, engine='openpyxl', header=None))

headers = {
    'Content-Type': 'application/json'
}


def get_class_name(
    svs_filename
):
    """
    根据svs文件名，在 uuid_name_file 映射表中查找对应的癌症类型名称，例如 Kidney Chromophobe
    Args:
        svs_filename: svs文件名称，带.svs后缀
    """

    # 获取在self.class_name_map中svs_filename所在的行号
    target_row_id_list = np.where(class_name_map[:, 1] == svs_filename)[0]
    if len(target_row_id_list) == 0:
        return None
    target_row_id = target_row_id_list[0]

    # 第4列则为癌症类型名称对应的癌症类型名称
    return class_name_map[target_row_id][3]


def read_dataframe_from_csvfile(csv_filepath) -> DataFrame:
    if os.path.exists(csv_filepath):
        print(f"存在文件 '{csv_filepath}'，正在读取")
        df = pd.read_csv(csv_filepath)
        return df
    else:
        print(f"不存在文件 '{csv_filepath}'，返回空数据帧")
        return pd.DataFrame([])


def generate_description(
    model_service_url,
    patches_path,
    process_id=-1
):
    """
    Args:
        model_service_url: 模型请求地址，要先运行 LLM_service.py 启动模型服务
        patches_path: 切好的图片块所在的目录
        process_id:
    """
    print(f"当前线程task_id: {process_id}, patches_path: {patches_path}")


    img_paths = []
    for root, _, files in os.walk(patches_path):
        for file in files:
            if file.lower().endswith('.png'):
                img_paths.append(os.path.join(root, file))

    img_paths_len = len(img_paths)
    print(f'task_id: {process_id}, img_paths length: {img_paths_len}')


    res_csv_filepath = os.path.join(patches_path, 'text_prompt.csv')
    res_dataframe = read_dataframe_from_csvfile(res_csv_filepath)
    for j, img_path in enumerate(
        tqdm(img_paths, desc=f"Visualizing Images. task_id: {process_id}, patches_path: {patches_path}")):
        parent_path, img_filename = os.path.split(img_path)


        print(f'task_id: {process_id}, 正在处理{img_path}')

        # 判断该图片是否已有对应描述，避免重复生成
        if len(res_dataframe) != 0 and (res_dataframe['image_filename'] == img_filename).any():
            print('该图片已有对应描述，跳过')
        else:

            print('正在生成该图片描述')
            # 调用多模态大模型生成描述
            question_text = question_template


            # 请求数据
            data = {
                'img_path': img_path,  # Either a local path or an url
                'question_text': question_text
            }

            # 发送 POST 请求
            response_text = ''
            try:
                response = requests.post(model_service_url, headers=headers, json=data)
                response_text = response.text.strip('"')
            except Exception as e:
                print(f"task_id: {process_id}, 失败详情：{str(e)}")

            res_dict = {
                'image_filename': img_filename,
                'question_text': question_text,
                'text_prompt': response_text
            }
            res_dataframe = pd.concat(
                [res_dataframe, pd.DataFrame([res_dict])],
                ignore_index=True)  # 相当于 res_dataframe.append(res_dict)，但新版panda已移除append方法

        # 每处理30张图片块保存一次结果到csv文件，最后一次直接保存
        if j % 30 == 0 or j == img_paths_len - 1:
            res_dataframe.to_csv(os.path.join(patches_path, 'text_prompt.csv'), index=False)


# 包装任务函数
def task_function(data):
    process_name = multiprocessing.current_process().name
    process_id = int(process_name.split('-')[1]) - 1  # 解析进程编号
    generate_description(model_service_url_list[process_id], data, process_id)


if __name__ == '__main__':


    patch_folders = os.listdir(patches_root_path)
    patches_paths = [patches_root_path + patch_folder for patch_folder in patch_folders]


    # 创建一个包含 len(model_service_url_list) 个进程的进程池
    pool = multiprocessing.Pool(processes=len(model_service_url_list))

    # 使用 pool.map_async 异步执行任务
    result = pool.map_async(task_function, patches_paths)

    # 等待所有任务完成
    pool.close()  # 关闭进程池，不再接受新任务
    print('pool closed')
    pool.join()  # 等待所有子进程完成
    print('pool joined')

    # 获取结果
    results = result.get()
    print("All tasks completed. Results:")
