# RMLA

RMLA is a whole-slide pathology framework for classification and survival prediction. It combines LongCLIP and InfMAE patch features with learnable text prompts and multiple-instance learning.

## Project layout

```text
models/model_rmla.py                  Classification model
models/model_rmla_for_heatmap.py      Attention-map model
models/model_rmla_for_slide_feature.py Slide-feature model
main.py                              Classification training
eval.py                              Classification evaluation entry point
datasets/                            Classification data loading
survival/main.py                     Survival training and evaluation
survival/models/model_rmla.py         Survival model
survival/utils/core_utils.py          Cox loss and survival metrics
feature_extraction/                  Patch cropping and feature extraction
configs/model_config.py              Pretrained checkpoint configuration
MAE_And_CLIP_Joint_Pretrain/          Pretraining components
```

The model class is `RMLAModel`. Training and evaluation commands use `--model_type RMLA`.

## Environment

Core dependencies include PyTorch, torchvision, NumPy, pandas, SciPy, scikit-learn, h5py, Pillow, tqdm, ml-collections, ftfy, regex, timm, nmslib, and setuptools. Feature extraction uses torchsummary. WSI preprocessing uses OpenSlide, openslide-python, opencv-python, and openpyxl. Survival training uses torchsurv; TensorBoard logging uses tensorboardX.

Additional utilities use transformers, requests, torch-geometric, torch-sparse, and cptac.

Classification uses CUDA devices 0–3; survival prediction uses CUDA devices 0–1.

## Pretrained checkpoints

Download [MAE_And_CLIP_Joint_Pretrain_PT.zip](https://huggingface.co/zhuyi030405/RMLA/resolve/main/MAE_And_CLIP_Joint_Pretrain_PT.zip?download=true) from the [RMLA model repository on Hugging Face](https://huggingface.co/zhuyi030405/RMLA). Extract the ZIP into the code root; it contains the `MAE_And_CLIP_Joint_Pretrain_PT/` directory and the two pretrained encoder checkpoints.

```bash
curl --fail --location --retry 5 --continue-at - \
  "https://huggingface.co/zhuyi030405/RMLA/resolve/main/MAE_And_CLIP_Joint_Pretrain_PT.zip" \
  --output MAE_And_CLIP_Joint_Pretrain_PT.zip
unzip MAE_And_CLIP_Joint_Pretrain_PT.zip -d .
```

[SHA256SUMS.txt](https://huggingface.co/zhuyi030405/RMLA/resolve/main/SHA256SUMS.txt) provides checksums for the archive and the extracted checkpoints.

The extracted checkpoint paths are:

```text
Long_CLIP/checkpoints/trainVisionMLP_and_LastVit_on_all_data/
  rank0-09-14--03_39_52_epoch2-num_batches_per_epoch24922-loss11.357364654541016-longclip.pt
InfMAE/outputs/train_mae_all_data/checkpoint-299.pth
```

These paths are resolved relative to the code directory, independently of the
current working directory.

To use different checkpoints, override the defaults before starting Python:

```bash
export RMLA_LONGCLIP_WEIGHTS=/path/to/longclip.pt
export RMLA_INFMAE_WEIGHTS=/path/to/infmae.pth
```

These settings are read by `configs/model_config.py`. Absolute paths are used
directly; relative paths are resolved against the code directory. The weight
directory is excluded from Git tracking.

LongCLIP loads a model state dictionary. InfMAE loads model weights from the checkpoint's `model` key.

## Data

Classification label tables are included under `dataset_csv/`; class prompts are included under `text_prompt/`. A classification label table contains `case_id`, `slide_id`, and `label`.

Survival labels are stored under `survival/dataset_csv/` and prompts under `survival/text_prompt/`. Survival tables include `patient_id` (or `case_id`), `slide_id`, `OS_time`, and `event`. Use `event=1` for an observed event and `event=0` for censoring. Keep time units consistent.

Both model branches consume patch features with shape `[N, 768]`. Each extraction output is an HDF5 file containing `features` and `coords`:

```text
/path/to/features/TCGA-Lung/
├── LongCLIP-L/<slide_id>.h5
└── InfMAE/<slide_id>.h5
```

Keep the patches in the same order across both feature branches.

## Feature extraction

Run scripts from the code root and expose it on the Python path:

```bash
export PYTHONPATH="$PWD"

python feature_extraction/patch_extraction.py \
  --patches_path /path/to/patches \
  --library_path /path/to/features/LongCLIP-L \
  --model_name LongCLIP-L \
  --batch_size 64

python feature_extraction/patch_extraction.py \
  --patches_path /path/to/patches \
  --library_path /path/to/features/InfMAE \
  --model_name InfMAE \
  --batch_size 64
```

For WSI preprocessing, use `create_patches_fp.py` to generate coordinates, then set the input/output paths in `feature_extraction/patch_generation.py` and crop the patches.

## Classification training

Train on TCGA-Lung:

```bash
export PYTHONPATH="$PWD"
CUDA_VISIBLE_DEVICES=0,1,2,3 python main.py \
  --task task_tcga_lung_subtyping \
  --model_type RMLA \
  --mode transformer \
  --data_root_dir /path/to/features/TCGA-Lung \
  --data_folder_s LongCLIP-L \
  --data_folder_mae InfMAE \
  --text_prompt_path text_prompt/TCGA_Lung/TCGA_Lung_text_prompt.csv \
  --split_dir /path/to/splits \
  --results_dir results/classification \
  --exp_code rmla_lung \
  --prototype_number 16 \
  --k 5 \
  --seed 1 \
  --lr 1e-4 \
  --drop_out \
  --early_stopping
```

Other classification tasks are `task_tcga_rcc_subtyping`, `task_camelyon16_subtyping`, and `task_tcga_test_subtyping`. Match each task to its label table and prompt order.

Training saves model state dictionaries, split records, and fold metrics under `<results_dir>/<exp_code>_s<seed>/`.

## Classification evaluation

Standalone evaluation supports TCGA-RCC and TCGA-Lung. Evaluate the TCGA-Lung checkpoints with the training configuration:

```bash
export PYTHONPATH="$PWD"
CUDA_VISIBLE_DEVICES=0,1,2,3 python eval.py \
  --task task_tcga_lung_subtyping \
  --model_type RMLA \
  --mode transformer \
  --data_root_dir /path/to/features/TCGA-Lung \
  --data_folder_s LongCLIP-L \
  --data_folder_mae InfMAE \
  --text_prompt_path text_prompt/TCGA_Lung/TCGA_Lung_text_prompt.csv \
  --results_dir results/classification \
  --models_exp_code rmla_lung_s1 \
  --save_exp_code rmla_lung_test \
  --prototype_number 16 \
  --k 5 \
  --split test \
  --drop_out
```

By default, evaluation reads `splits_<fold>.csv` and `s_<fold>_checkpoint.pt` from the model directory. Use `--splits_dir` to select different split files. Results are written under `eval_results/EVAL_<save_exp_code>/`.

## Survival prediction

See [survival/README.md](survival/README.md) for the survival training command. Training includes validation and test evaluation, C-index, Cox loss, and per-slide risk exports.

## Third-party components

LongCLIP, InfMAE, and other third-party components retain their copyright and license notices in the corresponding directories.
