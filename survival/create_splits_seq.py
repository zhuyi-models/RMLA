import os
from datasets.dataset_generic import Generic_WSI_Classification_Dataset, save_splits
import argparse
import numpy as np

parser = argparse.ArgumentParser(description='Creating splits for whole slide survival prediction')
parser.add_argument('--label_frac', type=float, default=1.0,
                    help='fraction of labels (default: 1)')
parser.add_argument('--seed', type=int, default=1,
                    help='random seed (default: 1)')
parser.add_argument('--k', type=int, default=5,
                    help='number of splits (default: 5)')
parser.add_argument('--task', type=str)
parser.add_argument('--val_frac', type=float, default=0.2,
                    help='fraction of labels for validation (default: 0.1)')
parser.add_argument('--test_frac', type=float, default=0.2,
                    help='fraction of labels for test (default: 0.1)')
parser.add_argument('--split_root_dir', type=str)
parser.add_argument('--dataset', type=str, default='Yifuyuan')

args = parser.parse_args()

task_to_csv = {
    'task_tcga_brca_survival': 'dataset_csv/TCGA_BRCA_survival.csv',
    'task_tcga_luad_survival': 'dataset_csv/TCGA_LUAD_survival.csv',
    'task_tcga_lusc_survival': 'dataset_csv/TCGA_LUSC_survival.csv',
    'task_tcga_kirc_survival': 'dataset_csv/TCGA_KIRC_survival.csv',
    'task_tcga_kirp_survival': 'dataset_csv/TCGA_KIRP_survival.csv',
    'task_tcga_kich_survival': 'dataset_csv/TCGA_KICH_survival.csv',
    'task_cptac_ucec_survival': 'dataset_csv/CPTAC_UCEC_survival.csv',
    'task_cptac_gbm_survival': 'dataset_csv/CPTAC_GBM_survival.csv',
}

if args.task not in task_to_csv:
    raise NotImplementedError('Unsupported survival task: {}'.format(args.task))

dataset = Generic_WSI_Classification_Dataset(
    csv_path=task_to_csv[args.task],
    shuffle=False,
    seed=args.seed,
    print_info=True,
    label_dict={},
    patient_strat=True,
    patient_voting='maj',
    ignore=[]
)

args.n_classes = dataset.num_classes

num_slides_cls = np.array([len(cls_ids) for cls_ids in dataset.patient_cls_ids])
val_num = np.floor(num_slides_cls * args.val_frac).astype(int)
test_num = np.floor(num_slides_cls * args.test_frac).astype(int)

for i in range(len(num_slides_cls)):
    n = int(num_slides_cls[i])
    if n <= 2:
        val_num[i] = 0
        test_num[i] = 0
        continue

    if args.val_frac > 0 and val_num[i] == 0:
        val_num[i] = 1
    if args.test_frac > 0 and test_num[i] == 0 and n - val_num[i] >= 2:
        test_num[i] = 1

    # keep at least one sample for training in every stratum
    while val_num[i] + test_num[i] >= n:
        if test_num[i] > 0:
            test_num[i] -= 1
        elif val_num[i] > 0:
            val_num[i] -= 1
        else:
            break

if __name__ == '__main__':
    if args.label_frac > 0:
        label_fracs = [args.label_frac]
    else:
        label_fracs = [0.1, 0.25, 0.5, 0.75, 1.0]

    for lf in label_fracs:
        split_dir = os.path.join(args.split_root_dir, args.dataset, str(args.task) + '_{}'.format(int(lf * 100)))
        os.makedirs(split_dir, exist_ok=True)
        dataset.create_splits(k=args.k, val_num=val_num, test_num=test_num, label_frac=lf,
                              custom_test_ids=None)
        for i in range(args.k):
            dataset.set_splits()
            descriptor_df = dataset.test_split_gen(return_descriptor=True)
            splits = dataset.return_splits(from_id=True)
            save_splits(splits, ['train', 'val', 'test'], os.path.join(split_dir, 'splits_{}.csv'.format(i)))
            save_splits(splits, ['train', 'val', 'test'], os.path.join(split_dir, 'splits_{}_bool.csv'.format(i)),
                        boolean_style=True)
            descriptor_df.to_csv(os.path.join(split_dir, 'splits_{}_descriptor.csv'.format(i)))
