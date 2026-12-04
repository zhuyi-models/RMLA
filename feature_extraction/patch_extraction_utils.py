### Dependencies
# Base Dependencies
import glob
import os
# LinAlg / Stats / Plotting Dependencies
import h5py
import numpy as np
from PIL import Image
from tqdm import tqdm

# Torch Dependencies
import torch
import torch.multiprocessing
import torchvision
from torch.utils.data.dataset import Dataset
from torchvision import transforms

from configs.model_config import ModelConfig

device = torch.device('cuda')
torch.multiprocessing.set_sharing_strategy('file_system')

# Model Architectures
from feature_extraction.encoder_model.nn_encoder_arch.vision_transformer import vit_small
from feature_extraction.encoder_model.nn_encoder_arch.resnet_trunc import resnet50_trunc_baseline


def eval_transforms_clip(pretrained=False):
    if pretrained:
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    else:
        mean, std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
    trnsfrms_val = transforms.Compose([transforms.ToTensor(),
                                       transforms.Resize((224, 224)),
                                       transforms.Normalize(mean=mean, std=std)
                                       ])
    return trnsfrms_val


def eval_transforms_infmae():
    trnsfrms_val = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((256, 256)),
        transforms.Normalize(mean=[0.662, 0.446, 0.605], std=[0.169, 0.190, 0.155])])
    return trnsfrms_val


def eval_transforms(pretrained=False):
    if pretrained:
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    else:
        mean, std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
    trnsfrms_val = transforms.Compose([transforms.ToTensor(),
                                       transforms.Normalize(mean=mean, std=std)])
    return trnsfrms_val


def torchvision_ssl_encoder(name: str, pretrained: bool = False, return_all_feature_maps: bool = False):
    pretrained_model = getattr(resnets, name)(pretrained=pretrained, return_all_feature_maps=return_all_feature_maps)
    pretrained_model.fc = Identity()
    return pretrained_model


def save_embeddings(model, fname, dataloader, enc_name, text_encoder=None,
                    overwrite=False):
    if os.path.isfile('%s.h5' % fname) and (overwrite == False):
        return None

    embeddings, coords, file_names = [], [], []

    for batch, coord in tqdm(dataloader):
        with torch.no_grad():
            batch = batch.to(device)
            if enc_name == 'clip_RN50' or enc_name == 'clip_ViTB32' or enc_name == 'LongCLIP-L':
                embeddings.append(model.encode_image(batch).detach().cpu().numpy().squeeze())
            elif enc_name == 'InfMAE':
                embeddings.append(model.forward_feature(batch)[1].detach().cpu().numpy().squeeze())
            else:
                embeddings.append(model(batch).detach().cpu().numpy().squeeze())
            file_names.append(coord)

    for file_name in file_names:
        for coord in file_name:
            # coord 为 'xxx_xxx.png'
            coord = os.path.basename(coord).split('_')
            coords.append([int(coord[0]), int(coord[1])])

    print(fname)

    embeddings = np.vstack(embeddings)
    coords = np.vstack(coords)

    f = h5py.File(fname + '.h5', 'w')
    f['features'] = embeddings
    f['coords'] = coords
    f.close()
    return None


def create_embeddings(embeddings_dir, enc_name, dataset, batch_size, save_patches=False,
                      patch_datasets='path/to/patch/datasets', assets_dir='./ckpts/',
                      disentangle=-1, stage=-1):
    print("Extracting Features for '%s' via '%s'" % (dataset, enc_name))
    if enc_name == 'resnet50_trunc':
        model = resnet50_trunc_baseline(pretrained=True)
        eval_t = eval_transforms(pretrained=True)

    elif enc_name == 'clip_RN50':
        import clip
        model, preprocess = clip.load("RN50", device=device)
        eval_t = eval_transforms_clip(pretrained=True)

    elif enc_name == 'clip_ViTB32':
        import clip
        model, preprocess = clip.load("ViT-B/32", device=device)
        eval_t = eval_transforms_clip(pretrained=True)

    elif enc_name == 'LongCLIP-L':
        from feature_extraction.encoder_model.Long_CLIP.model import longclip
        print(f"loading model weights from: {ModelConfig.Long_CLIP_Model_Path}")
        model, preprocess = longclip.load(ModelConfig.Long_CLIP_Model_Path, device=device)
        eval_t = eval_transforms_clip(pretrained=True)

    elif enc_name == 'InfMAE':
        from feature_extraction.encoder_model.InfMAE import models_infmae_skip4
        model = models_infmae_skip4.__dict__["infmae_vit_base_patch16"](norm_pix_loss=False)
        print(f"loading model weights from: {ModelConfig.InfMAE_Model_Path}")
        state_dict = torch.load(ModelConfig.InfMAE_Model_Path, map_location="cpu", weights_only=False)
        model.load_state_dict(state_dict["model"])
        eval_t = eval_transforms_infmae()

    elif enc_name == 'model_dino' or enc_name == 'dino_HIPT':
        ckpt_path = os.path.join(assets_dir, enc_name + '.pth')
        assert os.path.isfile(ckpt_path)
        model = vit_small(patch_size=16)
        state_dict = torch.load(ckpt_path, map_location="cpu")['teacher']
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        state_dict = {k.replace("backbone.", ""): v for k, v in state_dict.items()}
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)


        eval_t = eval_transforms(pretrained=False)

    elif enc_name == 'model_simclr':
        ckpt_path = os.path.join(assets_dir, enc_name + '.pt')
        assert os.path.isfile(ckpt_path)
        model = torchvision_ssl_encoder('resnet50', pretrained=True)
        missing_keys, unexpected_keys = model.load_state_dict(torch.load(ckpt_path), strict=False)
        eval_t = eval_transforms(pretrained=False)

    elif enc_name == 'model_simclr_histo_res18':
        ckpt_path = os.path.join(assets_dir, enc_name + '.ckpt')
        assert os.path.isfile(ckpt_path)

        model = torchvision.models.__dict__['resnet18'](pretrained=False)

        state = torch.load(ckpt_path, map_location='cpu')
        state_dict = state['state_dict']
        for key in list(state_dict.keys()):
            state_dict[key.replace('encoder_model.', '').replace('resnet.', '')] = state_dict.pop(key)

    else:
        pass

    if enc_name not in ['clip_ViTB32', 'clip_RN50', 'LongCLIP-L', 'InfMAE']:
        model = torch.nn.DataParallel(model)
    model = model.to(device)
    model.eval()

    if 'dino' in enc_name:
        _model = model
        if stage == -1:
            model = _model
        else:
            model = lambda x: torch.cat([x[:, 0] for x in _model.get_intermediate_layers(x, stage)], dim=-1)

    if stage != -1:
        _stage = '_s%d' % stage
    else:
        _stage = ''

    if dataset == 'TCGA':


        for wsi_name in tqdm(os.listdir(patch_datasets)):
            patches_dir = os.path.join(patch_datasets, wsi_name)
            if os.path.isdir(patches_dir):
                dataset = PatchesDataset(patches_dir, transform=eval_t)
                dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)
                fname = os.path.join(embeddings_dir, wsi_name)

                if (not os.path.exists(fname)):
                    save_embeddings(model, fname, dataloader, enc_name)
            else:
                print(f"不支持的patches目录，已跳过。patches_dir: {patches_dir}")


class PatchesDataset(Dataset):
    def __init__(
            self,
            file_path,
            transform=None,
            image_extensions=['*.jpg', '*.jpeg', '*.png', '*.gif', '*.bmp', '*.tiff']):

        imgs = []
        coords = []
        for ext in image_extensions:
            imgs_for_added = glob.glob(os.path.join(file_path, ext), recursive=True)
            imgs.extend(imgs_for_added)
            for img in imgs_for_added:
                coords.append(os.path.splitext(os.path.basename(img))[0])


        self.imgs = imgs
        self.coords = coords
        self.transform = transform

    def __getitem__(self, index):

        fn = self.imgs[index]
        img = Image.open(fn).convert('RGB')
        if self.transform is not None:
            img = self.transform(img)

        coord = self.coords[index]


        return img, coord

    def __len__(self):
        return len(self.imgs)
