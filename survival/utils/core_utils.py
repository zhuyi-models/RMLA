import os
import numpy as np
import pandas as pd
import torch
import traceback

from utils.utils import get_optim, print_network, get_split_loader
from datasets.dataset_generic import save_splits
try:
    from torchsurv.loss.cox import neg_partial_log_likelihood
    from torchsurv.metrics.cindex import ConcordanceIndex
except ImportError:
    neg_partial_log_likelihood = None
    ConcordanceIndex = None


_TORCHSURV_CINDEX = None


def _ensure_torchsurv_available():
    if neg_partial_log_likelihood is None or ConcordanceIndex is None:
        raise ImportError(
            "TorchSurv is required but not installed. "
            "Please install it first, e.g. `pip install torchsurv`."
        )


def cox_partial_likelihood_loss(risk, time, event):
    _ensure_torchsurv_available()
    risk = risk.view(-1)
    time = time.view(-1)
    event = event.view(-1).bool()
    if event.sum() == 0:
        return risk.new_tensor(0.0)
    return neg_partial_log_likelihood(risk, event, time, reduction='mean')


def concordance_index(time, event, risk):
    _ensure_torchsurv_available()
    global _TORCHSURV_CINDEX
    if _TORCHSURV_CINDEX is None:
        _TORCHSURV_CINDEX = ConcordanceIndex()

    if not isinstance(time, torch.Tensor):
        time = torch.as_tensor(time, dtype=torch.float32)
    else:
        time = time.view(-1)
    if not isinstance(event, torch.Tensor):
        event = torch.as_tensor(event, dtype=torch.bool)
    else:
        event = event.view(-1).bool()
    if not isinstance(risk, torch.Tensor):
        risk = torch.as_tensor(risk, dtype=torch.float32)
    else:
        risk = risk.view(-1)

    value = _TORCHSURV_CINDEX(risk, event, time)
    return float(value.item())


class EarlyStopping:
    def __init__(self, patience=10, stop_epoch=50, verbose=False):
        print(f"EarlyStopping patience: {patience}")
        self.patience = patience
        self.stop_epoch = stop_epoch
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf

    def __call__(self, epoch, val_loss, model, ckpt_name='checkpoint.pt'):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, ckpt_name)
        elif score <= self.best_score:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience and epoch > self.stop_epoch:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, ckpt_name)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, ckpt_name):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), ckpt_name)
        self.val_loss_min = val_loss


def _collect_predictions(mode, model, loader, device):
    risks = []
    times = []
    events = []
    records = []

    slide_ids = loader.dataset.slide_data['slide_id']

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            if mode != 'transformer':
                raise NotImplementedError("Only transformer mode is supported for survival.")

            data_s, data_mae, coord_s, os_time, event = batch
            data_s = data_s.to(device)
            data_mae = data_mae.to(device)
            coord_s = coord_s.to(device)
            os_time = os_time.to(device)
            event = event.to(device)

            risk = model(data_s, data_mae, coord_s).view(-1)
            risks.extend(risk.detach().cpu().numpy().tolist())
            times.extend(os_time.detach().cpu().numpy().tolist())
            events.extend(event.detach().cpu().numpy().tolist())

            slide_id = slide_ids.iloc[batch_idx]
            records.append({
                'slide_id': slide_id,
                'OS_time': float(os_time.item()),
                'event': int(event.item()),
                'risk_score': float(risk.item())
            })

    risks = np.asarray(risks, dtype=np.float32)
    times = np.asarray(times, dtype=np.float32)
    events = np.asarray(events, dtype=np.float32)
    risk_df = pd.DataFrame(records)
    return risks, times, events, risk_df


def _build_metrics(risks, times, events):
    risk_t = torch.tensor(risks, dtype=torch.float32)
    time_t = torch.tensor(times, dtype=torch.float32)
    event_t = torch.tensor(events, dtype=torch.bool)

    cox_loss = float(cox_partial_likelihood_loss(risk_t, time_t, event_t).item())
    c_index = float(concordance_index(time_t, event_t, risk_t))
    metrics = {
        'cox_loss': cox_loss,
        'c_index': c_index,
        'n_samples': int(len(risks)),
        'n_events': int(events.sum()),
        'event_rate': float(events.mean()) if len(events) > 0 else float('nan'),
        'risk_mean': float(risks.mean()) if len(risks) > 0 else float('nan'),
        'risk_std': float(risks.std()) if len(risks) > 0 else float('nan'),
    }
    return metrics


def train(datasets, cur, args):
    print('\nTraining Fold {}!'.format(cur))
    writer_dir = os.path.join(args.results_dir, str(cur))
    if not os.path.isdir(writer_dir):
        os.mkdir(writer_dir)

    if args.log_data:
        from tensorboardX import SummaryWriter
        writer = SummaryWriter(writer_dir, flush_secs=15)
    else:
        writer = None

    print('\nInit train/val/test splits...', end=' ')
    train_split, val_split, test_split = datasets
    save_splits(datasets, ['train', 'val', 'test'], os.path.join(args.results_dir, 'splits_{}.csv'.format(cur)))
    print('Done!')
    print("Training on {} samples".format(len(train_split)))
    print("Validating on {} samples".format(len(val_split)))
    print("Testing on {} samples".format(len(test_split)))

    print('\nInit Model...', end=' ')
    if args.model_type == 'RMLA':
        import ml_collections
        from models.model_rmla import RMLAModel
        config = ml_collections.ConfigDict()
        config.input_size = 768
        config.hidden_size = 192
        config.text_prompt = args.text_prompt
        config.prototype_number = args.prototype_number
        model_dict = {'config': config, 'num_classes': args.n_classes, "dropout": args.drop_out}
        model = RMLAModel(**model_dict)
    else:
        raise NotImplementedError('Only RMLA is supported in survival training.')

    if hasattr(model, "relocate"):
        model.relocate()
    else:
        model = model.to(torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'))

    print('Done!')
    print_network(model)

    print('\nInit optimizer ...', end=' ')
    optimizer = get_optim(model, args)
    print('Done!')

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.1, patience=3, verbose=True)

    print('\nInit Loaders...', end=' ')
    train_loader = get_split_loader(train_split, training=True, testing=args.testing, weighted=False, mode=args.mode)
    train_eval_loader = get_split_loader(train_split, testing=args.testing, mode=args.mode)
    val_loader = get_split_loader(val_split, testing=args.testing, mode=args.mode)
    test_loader = get_split_loader(test_split, testing=args.testing, mode=args.mode)
    print('Done!')

    print('\nSetup EarlyStopping...', end=' ')
    if args.early_stopping:
        early_stopping = EarlyStopping(patience=args.patience, stop_epoch=args.stop_epoch, verbose=True)
    else:
        early_stopping = None
    print('Done!')

    for epoch in range(args.max_epochs):
        train_metrics = train_loop(args, epoch, model, train_loader, optimizer, writer=writer)
        stop, val_metrics = validate(cur, epoch, model, val_loader, early_stopping, writer, scheduler, args.results_dir)
        print('Epoch {} => train cox_loss: {:.4f}, train c-index: {:.4f}; val cox_loss: {:.4f}, val c-index: {:.4f}'.format(
            epoch, train_metrics['cox_loss'], train_metrics['c_index'], val_metrics['cox_loss'], val_metrics['c_index']
        ))
        if stop:
            break

    if args.early_stopping:
        model.load_state_dict(torch.load(os.path.join(args.results_dir, "s_{}_checkpoint.pt".format(cur))))
    else:
        torch.save(model.state_dict(), os.path.join(args.results_dir, "s_{}_checkpoint.pt".format(cur)))

    train_results, train_metrics, train_risk_df = summary(args.mode, model, train_eval_loader)
    val_results, val_metrics, val_risk_df = summary(args.mode, model, val_loader)
    test_results, test_metrics, test_risk_df = summary(args.mode, model, test_loader)

    print('Final Train => c-index: {:.4f}, cox_loss: {:.4f}'.format(train_metrics['c_index'], train_metrics['cox_loss']))
    print('Final Val   => c-index: {:.4f}, cox_loss: {:.4f}'.format(val_metrics['c_index'], val_metrics['cox_loss']))
    print('Final Test  => c-index: {:.4f}, cox_loss: {:.4f}'.format(test_metrics['c_index'], test_metrics['cox_loss']))

    if writer:
        writer.add_scalar('final/train_c_index', train_metrics['c_index'], 0)
        writer.add_scalar('final/val_c_index', val_metrics['c_index'], 0)
        writer.add_scalar('final/test_c_index', test_metrics['c_index'], 0)
        writer.add_scalar('final/train_cox_loss', train_metrics['cox_loss'], 0)
        writer.add_scalar('final/val_cox_loss', val_metrics['cox_loss'], 0)
        writer.add_scalar('final/test_cox_loss', test_metrics['cox_loss'], 0)
        writer.close()

    risk_df = pd.concat([
        train_risk_df.assign(split='train'),
        val_risk_df.assign(split='val'),
        test_risk_df.assign(split='test')
    ], ignore_index=True)

    results_dict = {
        'patient_results': {
            'train': train_results,
            'val': val_results,
            'test': test_results,
        },
        'metrics': {
            'train': train_metrics,
            'val': val_metrics,
            'test': test_metrics,
        }
    }
    return results_dict, risk_df


def train_loop(args, epoch, model, loader, optimizer, writer=None):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.train()

    update_interval = max(1, int(getattr(args, 'cox_update_interval', 10)))
    all_risk_list = []
    all_time_list = []
    all_event_list = []
    chunk_risk_list = []
    chunk_time_list = []
    chunk_event_list = []
    chunk_loss_values = []

    def _flush_chunk():
        nonlocal chunk_risk_list, chunk_time_list, chunk_event_list, chunk_loss_values
        if len(chunk_risk_list) == 0:
            return
        print("Current flush chunk size: {}".format(len(chunk_risk_list)))
        chunk_risks = torch.cat(chunk_risk_list, dim=0)
        chunk_times = torch.cat(chunk_time_list, dim=0)
        chunk_events = torch.cat(chunk_event_list, dim=0)
        loss = cox_partial_likelihood_loss(chunk_risks, chunk_times, chunk_events)
        chunk_loss_values.append(float(loss.item()))

        optimizer.zero_grad(set_to_none=True)
        if torch.isfinite(loss) and loss.requires_grad and chunk_events.bool().sum() > 0:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        chunk_risk_list = []
        chunk_time_list = []
        chunk_event_list = []

    for batch_idx, (data_s, data_mae, coord_s, os_time, event) in enumerate(loader):
        data_s = data_s.to(device)
        data_mae = data_mae.to(device)
        coord_s = coord_s.to(device)
        os_time = os_time.to(device)
        event = event.to(device)

        try:
            risk = model(data_s, data_mae, coord_s).view(-1)
            all_risk_list.append(risk.detach())
            all_time_list.append(os_time.detach().view(-1))
            all_event_list.append(event.detach().view(-1))
            chunk_risk_list.append(risk)
            chunk_time_list.append(os_time.view(-1))
            chunk_event_list.append(event.view(-1))
            if len(chunk_risk_list) >= update_interval:
                _flush_chunk()
        except Exception as e:
            print(f"该batch训练失败，已跳过：{str(e)}\n{traceback.print_exc()}")
            optimizer.zero_grad(set_to_none=True)

    _flush_chunk()

    if len(all_risk_list) == 0:
        metrics = {'cox_loss': float('nan'), 'c_index': float('nan')}
        return metrics

    risks = torch.cat(all_risk_list, dim=0)
    times = torch.cat(all_time_list, dim=0)
    events = torch.cat(all_event_list, dim=0)

    with torch.no_grad():
        c_index = concordance_index(
            times.detach().cpu(),
            events.detach().cpu().bool(),
            risks.detach().cpu()
        )
    avg_chunk_loss = float(np.mean(chunk_loss_values)) if len(chunk_loss_values) > 0 else float('nan')
    metrics = {'cox_loss': avg_chunk_loss, 'c_index': float(c_index)}
    if writer:
        writer.add_scalar('train/cox_loss', metrics['cox_loss'], epoch)
        writer.add_scalar('train/c_index', metrics['c_index'], epoch)
    return metrics


def validate(cur, epoch, model, loader, early_stopping=None, writer=None, scheduler=None, results_dir=None):
    model.eval()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    risks, times, events, _ = _collect_predictions('transformer', model, loader, device)
    metrics = _build_metrics(risks, times, events)

    if writer:
        writer.add_scalar('val/cox_loss', metrics['cox_loss'], epoch)
        writer.add_scalar('val/c_index', metrics['c_index'], epoch)

    print('\nVal Set => cox_loss: {:.4f}, c-index: {:.4f}, n_events: {}/{}'.format(
        metrics['cox_loss'], metrics['c_index'], metrics['n_events'], metrics['n_samples']
    ))

    if scheduler is not None:
        scheduler.step(metrics['cox_loss'])

    if early_stopping:
        assert results_dir
        early_stopping(epoch, metrics['cox_loss'], model, ckpt_name=os.path.join(results_dir, "s_{}_checkpoint.pt".format(cur)))
        if early_stopping.early_stop:
            print("Early stopping")
            return True, metrics

    return False, metrics


def summary(mode, model, loader):
    if mode != 'transformer':
        raise NotImplementedError("Only transformer mode is supported for survival.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    risks, times, events, risk_df = _collect_predictions(mode, model, loader, device)
    metrics = _build_metrics(risks, times, events)
    patient_results = {}
    for _, row in risk_df.iterrows():
        slide_id = row['slide_id']
        patient_results[slide_id] = {
            'slide_id': row['slide_id'],
            'risk_score': float(row['risk_score']),
            'OS_time': float(row['OS_time']),
            'event': int(row['event']),
        }

    return patient_results, metrics, risk_df
