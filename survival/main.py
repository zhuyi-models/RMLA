from __future__ import print_function
import argparse
import os

from configs.model_config import ModelConfig
from utils.file_utils import save_pkl
from utils.utils import *
from utils.core_utils import train
from datasets.dataset_generic import Generic_MIL_Dataset
import torch
import pandas as pd
import numpy as np


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Generic training settings
parser = argparse.ArgumentParser(description='Configurations for WSI Training')
parser.add_argument('--data_root_dir', type=str, default=None, help='data directory')
parser.add_argument('--data_folder_s', type=str, default=None, help='dir under data directory')
parser.add_argument('--data_folder_mae', type=str, default=None, help='dir under data directory')
parser.add_argument('--max_epochs', type=int, default=200, help='maximum number of epochs to train (default: 200)')
parser.add_argument('--lr', type=float, default=1e-3, help='learning rate (default: 0.0001)')
parser.add_argument('--label_frac', type=float, default=1.0, help='fraction of training labels (default: 1.0)')
parser.add_argument('--seed', type=int, default=1, help='random seed for reproducible experiment (default: 1)')
parser.add_argument('--k', type=int, default=10, help='number of folds (default: 10)')
parser.add_argument('--k_start', type=int, default=-1, help='start fold (default: -1, last fold)')
parser.add_argument('--k_end', type=int, default=-1, help='end fold (default: -1, first fold)')
parser.add_argument('--results_dir', default='./results', help='results directory (default: ./results)')
parser.add_argument('--split_dir', type=str, default=None)
parser.add_argument('--log_data', action='store_true', default=False, help='log data using tensorboard')
parser.add_argument('--testing', action='store_true', default=False, help='debugging tool')
parser.add_argument('--early_stopping', action='store_true', default=False, help='enable early stopping')
parser.add_argument('--patience', type=int, default=20,
                    help='How long to wait after last time validation loss improved. (Default: 20)')
parser.add_argument('--stop_epoch', type=int, default=50,
                    help='stop_epoch (int): Earliest epoch possible for stopping. (Default: 50)')
parser.add_argument('--opt', type=str, choices=['adam', 'sgd'], default='adam')
parser.add_argument('--drop_out', action='store_true', default=False, help='enabel dropout (p=0.25)')
parser.add_argument('--model_type', type=str, choices=['RMLA'], default='RMLA', help='type of model')
parser.add_argument('--mode', type=str, choices=['transformer'], default='transformer')
parser.add_argument('--exp_code', type=str, help='experiment code for saving results')
parser.add_argument('--weighted_sample', action='store_true', default=False, help='enable weighted sampling')
parser.add_argument('--reg', type=float, default=1e-5, help='weight decay (default: 1e-5)')
parser.add_argument('--bag_loss', type=str, choices=['svm', 'ce', 'focal'], default='ce')
parser.add_argument('--task', type=str)
parser.add_argument('--cox_update_interval', type=int, default=80,
                    help='number of batches per Cox backward step (default: 80)')
parser.add_argument("--text_prompt", type=str, default=None)
parser.add_argument("--text_prompt_path", type=str, default=None)
parser.add_argument("--prototype_number", type=int, default=None)
parser.add_argument("--data_augmentation_index", type=int, default=None,
                    help='number of data augmentation wsi in train dataset (default: None)')
parser.add_argument("--data_augmentation_wsi_suffix", type=str, default="_generation_",
                    help="suffix of those newly generated wsi names")

args = parser.parse_args()

task_to_survival_csv = {
    'task_tcga_brca_survival': 'survival/dataset_csv/TCGA_BRCA_survival.csv',
    'task_tcga_luad_survival': 'survival/dataset_csv/TCGA_LUAD_survival.csv',
    'task_tcga_lusc_survival': 'survival/dataset_csv/TCGA_LUSC_survival.csv',
    'task_tcga_kirc_survival': 'survival/dataset_csv/TCGA_KIRC_survival.csv',
    'task_tcga_kirp_survival': 'survival/dataset_csv/TCGA_KIRP_survival.csv',
    'task_tcga_kich_survival': 'survival/dataset_csv/TCGA_KICH_survival.csv',
    'task_cptac_ucec_survival': 'survival/dataset_csv/CPTAC_UCEC_survival.csv',
    'task_cptac_gbm_survival': 'survival/dataset_csv/CPTAC_GBM_survival.csv',
}
task_to_default_prompt = {
    'task_tcga_brca_survival': 'survival/text_prompt/TCGA_BRCA_text_prompt.csv',
    'task_tcga_luad_survival': 'survival/text_prompt/TCGA_LUAD_text_prompt.csv',
    'task_tcga_lusc_survival': 'survival/text_prompt/TCGA_LUSC_text_prompt.csv',
    'task_tcga_kirc_survival': 'survival/text_prompt/TCGA_KIRC_text_prompt.csv',
    'task_tcga_kirp_survival': 'survival/text_prompt/TCGA_KIRP_text_prompt.csv',
    'task_tcga_kich_survival': 'survival/text_prompt/TCGA_KICH_text_prompt.csv',
    'task_cptac_ucec_survival': 'survival/text_prompt/CPTAC_UCEC_text_prompt.csv',
    'task_cptac_gbm_survival': 'survival/text_prompt/CPTAC_GBM_text_prompt.csv',
}

if args.task not in task_to_survival_csv:
    raise NotImplementedError('Unsupported survival task: {}'.format(args.task))

if args.text_prompt_path is None:
    args.text_prompt_path = task_to_default_prompt[args.task]
args.text_prompt = np.array(pd.read_csv(args.text_prompt_path, header=None)).squeeze(-1)


def seed_torch(seed=7):
    import random
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


seed_torch(args.seed)

settings = {
    'num_splits': args.k,
    'k_start': args.k_start,
    'k_end': args.k_end,
    'task': args.task,
    'max_epochs': args.max_epochs,
    'early_stopping': args.early_stopping,
    'patience': args.patience,
    'stop_epoch': args.stop_epoch,
    'results_dir': args.results_dir,
    'lr': args.lr,
    'reg': args.reg,
    'experiment': args.exp_code,
    'label_frac': args.label_frac,
    'seed': args.seed,
    'model_type': args.model_type,
    'mode': args.mode,
    "use_drop_out": args.drop_out,
    'weighted_sample': args.weighted_sample,
    'opt': args.opt,
    'cox_update_interval': args.cox_update_interval,
    # "data_augmentation_index": args.data_augmentation_index,
    "clip_model_path": ModelConfig.Long_CLIP_Model_Path
}

print('\nLoad Dataset')

args.n_classes = 1
dataset = Generic_MIL_Dataset(csv_path=task_to_survival_csv[args.task],
                              mode=args.mode,
                              data_dir_s=os.path.join(args.data_root_dir, args.data_folder_s),
                              data_dir_mae=os.path.join(args.data_root_dir, args.data_folder_mae),
                              shuffle=False,
                              print_info=True,
                              label_dict={},
                              patient_strat=False,
                              ignore=[])

if not os.path.exists(args.results_dir):
    os.makedirs(args.results_dir)

args.results_dir = os.path.join(args.results_dir, str(args.exp_code) + '_s{}'.format(args.seed))
if not os.path.exists(args.results_dir):
    os.makedirs(args.results_dir)

if args.split_dir is None:
    args.split_dir = os.path.join('splits', args.task + '_{}'.format(int(args.label_frac * 100)))
else:
    if not os.path.isabs(args.split_dir):
        args.split_dir = os.path.join('splits', args.split_dir)

print('split_dir: ', args.split_dir)
assert os.path.isdir(args.split_dir)

settings.update({'split_dir': args.split_dir})

with open(args.results_dir + '/experiment_{}.txt'.format(args.exp_code), 'w') as f:
    print(settings, file=f)
f.close()

print("################# Settings ###################")
for key, val in settings.items():
    print("{}:  {}".format(key, val))


def main(args):
    if args.k_start == -1:
        start = 0
    else:
        start = args.k_start
    if args.k_end == -1:
        end = args.k
    else:
        end = args.k_end

    all_test_cindex = []
    all_val_cindex = []
    all_test_cox_loss = []
    all_val_cox_loss = []
    folds = np.arange(start, end)
    for i in folds:
        seed_torch(args.seed)
        train_dataset, val_dataset, test_dataset = dataset.return_splits(from_id=False,
                                                                         csv_path='{}/splits_{}.csv'.format(
                                                                             args.split_dir, i))
        datasets = (train_dataset, val_dataset, test_dataset)
        results, risk_df = train(datasets, i, args)
        test_metrics = results['metrics']['test']
        val_metrics = results['metrics']['val']

        all_test_cindex.append(test_metrics['c_index'])
        all_val_cindex.append(val_metrics['c_index'])
        all_test_cox_loss.append(test_metrics['cox_loss'])
        all_val_cox_loss.append(val_metrics['cox_loss'])
        filename = os.path.join(args.results_dir, 'split_{}_results.pkl'.format(i))
        save_pkl(filename, results)
        risk_df.to_csv(os.path.join(args.results_dir, 'split_{}_risk_scores.csv'.format(i)), index=False)

        print(f"==========Fold {i} ended!==========")
        print(f"test_c_index: {test_metrics['c_index']}, test_cox_loss: {test_metrics['cox_loss']}")
        print(f"val_c_index: {val_metrics['c_index']}, val_cox_loss: {val_metrics['cox_loss']}")
        print(f"===================================")

    final_df = pd.DataFrame(
        {'folds': folds,
         'test_c_index': all_test_cindex,
         'val_c_index': all_val_cindex,
         'test_cox_loss': all_test_cox_loss,
         'val_cox_loss': all_val_cox_loss})
    result_df = pd.DataFrame({'metric': ['mean', 'var'],
                              'test_c_index': [np.mean(all_test_cindex), np.std(all_test_cindex)],
                              'val_c_index': [np.mean(all_val_cindex), np.std(all_val_cindex)],
                              'test_cox_loss': [np.mean(all_test_cox_loss), np.std(all_test_cox_loss)],
                              'val_cox_loss': [np.mean(all_val_cox_loss), np.std(all_val_cox_loss)],
                              })

    if len(folds) != args.k:
        save_name = 'summary_partial_{}_{}.csv'.format(folds[0], folds[-1])
        result_name = 'result_partial_{}_{}.csv'.format(folds[0], folds[-1])
    else:
        save_name = 'summary.csv'
        result_name = 'result.csv'

    result_df.to_csv(os.path.join(args.results_dir, result_name), index=False)
    final_df.to_csv(os.path.join(args.results_dir, save_name))


if __name__ == "__main__":
    results = main(args)
    print("finished!")
    print("end script")
