# RMLA survival prediction

The survival model combines LongCLIP features, InfMAE features, task prompts, and a learnable risk head. Training uses Cox partial likelihood and reports C-index.

Run from the code root. Use the same checkpoint configuration described in the [project README](../README.md).

```bash
export PYTHONPATH="$PWD"
CUDA_VISIBLE_DEVICES=0,1 python survival/main.py \
  --task task_tcga_brca_survival \
  --model_type RMLA \
  --mode transformer \
  --data_root_dir /path/to/features/TCGA-BRCA \
  --data_folder_s LongCLIP-L \
  --data_folder_mae InfMAE \
  --text_prompt_path survival/text_prompt/TCGA_BRCA_text_prompt.csv \
  --split_dir /path/to/splits \
  --results_dir results/survival \
  --exp_code rmla_brca \
  --prototype_number 16 \
  --k 5 \
  --seed 1 \
  --lr 1e-4 \
  --max_epochs 200 \
  --patience 20 \
  --stop_epoch 50 \
  --cox_update_interval 80 \
  --drop_out \
  --early_stopping
```

Supported cohorts are TCGA-BRCA, TCGA-LUAD, TCGA-LUSC, TCGA-KIRC, TCGA-KIRP, TCGA-KICH, CPTAC-UCEC, and CPTAC-GBM. See the task dictionaries in `main.py` for exact task names.

The data loader accepts `patient_id` or `case_id`, together with `slide_id`, `OS_time`, and `event`. Keep the patches in the same order across both feature branches.

Each update computes Cox loss using up to `cox_update_interval` slides as the risk set.

Results are saved under `<results_dir>/<exp_code>_s<seed>/`, including `s_<fold>_checkpoint.pt`, split CSVs, per-fold risk records, and metric summaries. Risk records contain train, validation, and test rows distinguished by the `split` column.

To generate new patient-stratified splits, run `create_splits_seq.py` from the `survival/` directory. Reuse the original split files when reproducing an existing experiment.

The script generates `k` independently stratified partitions, whose test sets can overlap. The summary row named `var` stores standard deviation.
