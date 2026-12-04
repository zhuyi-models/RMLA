#!/usr/bin/env python
# -*- coding: utf-8 -*-

import json
import pandas as pd
import numpy as np

pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)


def to_float(x):
    """把各种可能的数值安全转成 float，失败返回 np.nan"""
    if x is None:
        return np.nan
    if isinstance(x, (int, float)):
        return float(x)
    x = str(x).strip()
    if x == "" or x.lower() in {"not reported", "not available", "nan", "none"}:
        return np.nan
    try:
        return float(x)
    except ValueError:
        return np.nan


def get_max_from_diagnoses(case, key="days_to_last_follow_up"):
    vals = []
    diagnoses = case.get("diagnoses", [])
    if isinstance(diagnoses, list):
        for diag in diagnoses:
            if isinstance(diag, dict):
                v = to_float(diag.get(key))
                if not np.isnan(v):
                    vals.append(v)
    return max(vals) if vals else np.nan


def get_max_from_followups(case, key="days_to_follow_up"):
    vals = []
    follow_ups = case.get("follow_ups", [])
    if isinstance(follow_ups, list):
        for fu in follow_ups:
            if isinstance(fu, dict):
                v = to_float(fu.get(key))
                if not np.isnan(v):
                    vals.append(v)
    return max(vals) if vals else np.nan


def extract_survival_label(case):
    patient_id = case.get("submitter_id", None)

    project_id = None
    project = case.get("project", {})
    if isinstance(project, dict):
        project_id = project.get("project_id", None)

    demographic = case.get("demographic", {})
    if not isinstance(demographic, dict):
        demographic = {}

    vital_status = demographic.get("vital_status", None)
    days_to_death = to_float(demographic.get("days_to_death"))

    diag_last_fu = get_max_from_diagnoses(case, "days_to_last_follow_up")
    fu_last_fu = get_max_from_followups(case, "days_to_follow_up")

    # 存活病例的随访时间，优先取两者最大值
    follow_up_time_candidates = [v for v in [diag_last_fu, fu_last_fu] if not np.isnan(v)]
    last_follow_up = max(follow_up_time_candidates) if follow_up_time_candidates else np.nan

    vital = str(vital_status).strip().lower() if vital_status is not None else ""

    if vital == "dead":
        event = 1
        os_time = days_to_death
    elif vital == "alive":
        event = 0
        os_time = last_follow_up
    else:
        event = np.nan
        os_time = np.nan

    return {
        "patient_id": patient_id,
        "project_id": project_id,
        "vital_status": vital_status,
        "days_to_death": days_to_death,
        "diagnosis_days_to_last_follow_up": diag_last_fu,
        "followup_days_to_follow_up": fu_last_fu,
        "OS_time": os_time,
        "event": event,
    }


def main():
    input_json = "./clinical_json/clinical.project-tcga-XXXX.2026-03-18.json"
    output_csv = "./output_survival_labels/tcga_XXXX_survival_labels.csv"

    with open(input_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("你的 JSON 顶层应当是一个 list。")

    rows = [extract_survival_label(case) for case in data]
    df = pd.DataFrame(rows)

    # 去掉没有标签的数据
    to_drop = df[df[["patient_id", "OS_time", "event"]].isna().any(axis=1)]
    print(f"to_drop({len(to_drop)}): \n{to_drop}\n")
    df = df.dropna(subset=["patient_id", "OS_time", "event"]).copy()

    df["OS_time"] = df["OS_time"].astype(float)
    df["event"] = df["event"].astype(int)

    # 去掉 OS_time <= 0 的数据
    invalid_df = df[df["OS_time"] <= 0].copy()
    if len(invalid_df) > 0:
        print("以下样本的 OS_time <= 0，将被删除：")
        print(invalid_df)

    df = df[df["OS_time"] > 0].copy()

    # 一个患者保留一行
    df = df.drop_duplicates(subset=["patient_id"])

    df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    print(f"总患者数: {len(df)}")
    print(df.head())
    print(f"已保存到: {output_csv}")


if __name__ == "__main__":
    main()
