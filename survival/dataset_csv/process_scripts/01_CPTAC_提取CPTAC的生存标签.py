import pandas as pd
import cptac


def export_cptac_survival_labels(dataset_name: str, output_csv: str):
    if not hasattr(cptac, dataset_name):
        raise ValueError(f"cptac 中不存在数据集类: {dataset_name}")

    dataset_class = getattr(cptac, dataset_name)
    ds = dataset_class()
    clinical = ds.get_clinical("mssm")

    print("clinical 列名如下：")
    for col in clinical.columns:
        print(col)

    os_col = "Overall survival, days"
    event_col = "Survival status (1, dead; 0, alive)"

    if os_col not in clinical.columns or event_col not in clinical.columns:
        raise KeyError("没有找到目标生存字段，请根据打印出的列名手动确认。")

    result = clinical[[os_col, event_col]].copy().reset_index()
    result = result.rename(columns={
        result.columns[0]: "patient_id",
        os_col: "OS_time",
        event_col: "event"
    })

    result = result[["patient_id", "OS_time", "event"]]
    result = result.dropna(subset=["OS_time", "event"])

    result["OS_time"] = pd.to_numeric(result["OS_time"], errors="coerce")
    result["event"] = pd.to_numeric(result["event"], errors="coerce")
    result = result.dropna(subset=["OS_time", "event"])

    result["OS_time"] = result["OS_time"].astype(int)
    result["event"] = result["event"].astype(int)

    result.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"保存完成: {output_csv}")


if __name__ == "__main__":
    export_cptac_survival_labels("Gbm", "./output_survival_labels/cptac_gbm_survival_labels.csv")
