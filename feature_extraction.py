from pathlib import Path
from typing import Tuple, Dict, Any
import time
import os
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import OxfordIIITPet, Food101
from torchvision import transforms

from models import create_feature_extractor
from preprocessing import create_single_dataloader, visualize_samples
from utils import save_json, format_time, save_numpy


def extract_features(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    print("Extracting features...")

    model.eval()
    features_list = []
    labels_list = []

    start_time = time.time()

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(dataloader):
            images = images.to(device)
            features = model(images)

            features_list.append(features.cpu().numpy())
            labels_list.append(labels.numpy())

            if (batch_idx + 1) % 10 == 0:
                print(f"Processed {(batch_idx + 1) * dataloader.batch_size} images")

    features_array = np.concatenate(features_list, axis=0)
    labels_array = np.concatenate(labels_list, axis=0)

    elapsed_time = time.time() - start_time
    print(f"Features extracted in {format_time(elapsed_time)}")
    print(f"Shape: {features_array.shape}")
    print(f"Avg time/image: {elapsed_time / len(labels_array):.4f}s")

    return features_array, labels_array


def run_feature_extraction(
    dataset_path: str,
    dataset_name: str,
    model_name: str,
    device: torch.device,
    batch_size: int,
    output_dir: Path
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    旧版：从本地文件夹读取数据集。
    如果你以后还想用本地数据，可以继续用这个函数。
    """
    print(f"Loading model: {model_name}")
    extractor = create_feature_extractor(model_name, device)
    input_size = extractor.get_input_size()

    print("Loading dataset from local path...")
    dataloader, dataset_info = create_single_dataloader(
        dataset_path=dataset_path,
        input_size=input_size,
        batch_size=batch_size,
        shuffle=False,
        augment=False,
        num_workers=4
    )

    sample_output_path = output_dir / 'figures' / 'sample_images_grid.png'
    visualize_samples(
        dataloader=dataloader,
        num_samples=min(16, len(dataloader.dataset)),
        output_path=sample_output_path,
        class_names=dataset_info['class_names']
    )

    features, labels = extract_features(
        model=extractor,
        dataloader=dataloader,
        device=device
    )

    feature_stats = {
        'mean': np.mean(features, axis=0).tolist(),
        'std': np.std(features, axis=0).tolist(),
        'min': np.min(features, axis=0).tolist(),
        'max': np.max(features, axis=0).tolist()
    }

    metadata = {
        'dataset_name': dataset_name,
        'dataset_path': str(dataset_path),
        'model_name': model_name,
        'feature_dim': extractor.get_feature_dim(),
        'input_size': input_size,
        'batch_size': batch_size,
        'num_samples': len(features),
        'num_classes': dataset_info['num_classes'],
        'class_names': dataset_info['class_names'],
        'features_shape': features.shape,
        'labels_shape': labels.shape,
        'feature_stats': feature_stats,
        'device': str(device)
    }

    save_json(metadata, output_dir / 'results', 'extraction_metadata.json')

    return features, labels, metadata


def run_feature_extraction_online(
    dataset_name: str,
    model_name: str,
    device: torch.device,
    batch_size: int,
    output_dir: Path
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    新版：从网上下载数据集（Oxford Pets / Food101 Top-10），
    风格与你发的单文件 main 一样。
    """
    print(f"Loading model: {model_name}")
    extractor = create_feature_extractor(model_name, device)
    input_size = extractor.get_input_size()

    # 图像预处理（和你原来脚本里的 trans 一致）
    transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    root = os.path.join('.', 'data')
    ds_name_lower = dataset_name.lower()

    if ds_name_lower in ['oxfordpets', 'oxford_pets', 'pets']:
        print("Downloading / loading Oxford-IIIT Pet dataset (trainval split)...")
        dataset = OxfordIIITPet(
            root=root,
            split='trainval',
            download=True,
            transform=transform
        )
        class_names = dataset.classes
        pretty_name = 'OxfordPets'

    elif ds_name_lower in ['food101_top10', 'food101', 'food']:
        print("Downloading / loading Food-101 dataset (train split, top-10 classes)...")
        full_food = Food101(
            root=root,
            split='train',
            download=True,
            transform=transform
        )

        NUM_FOOD_CLASSES = 10
        # 与你原来脚本一致：筛选 label < 10 的索引
        indices = [i for i, label in enumerate(full_food._labels) if label < NUM_FOOD_CLASSES]
        dataset = Subset(full_food, indices)
        class_names = full_food.classes[:NUM_FOOD_CLASSES]
        pretty_name = 'Food101_Top10'

    else:
        raise ValueError(f"Unsupported online dataset name: {dataset_name}")

    print(f"Samples: {len(dataset)}, Classes: {len(class_names)}")

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    # 可视化 sample
    sample_output_path = output_dir / 'figures' / f'{pretty_name}_sample_images_grid.png'
    # 这里简单取一批数据来画网格
    from preprocessing import visualize_samples as viz_samples_helper
    viz_samples_helper(
        dataloader=dataloader,
        num_samples=min(16, len(dataset)),
        output_path=sample_output_path,
        class_names=class_names
    )

    features, labels = extract_features(
        model=extractor,
        dataloader=dataloader,
        device=device
    )

    # 保存原始特征方便复用
    save_numpy(features, output_dir / 'features', f'{pretty_name}_{model_name}_features.npy')
    save_numpy(labels, output_dir / 'features', f'{pretty_name}_{model_name}_labels.npy')

    feature_stats = {
        'mean': np.mean(features, axis=0).tolist(),
        'std': np.std(features, axis=0).tolist(),
        'min': np.min(features, axis=0).tolist(),
        'max': np.max(features, axis=0).tolist()
    }

    metadata = {
        'dataset_name': pretty_name,
        'dataset_source': f'ONLINE ({ds_name_lower})',
        'model_name': model_name,
        'feature_dim': extractor.get_feature_dim(),
        'input_size': input_size,
        'batch_size': batch_size,
        'num_samples': len(features),
        'num_classes': len(class_names),
        'class_names': class_names,
        'features_shape': features.shape,
        'labels_shape': labels.shape,
        'feature_stats': feature_stats,
        'device': str(device)
    }

    save_json(metadata, output_dir / 'results', f'{pretty_name}_{model_name}_extraction_metadata.json')

    return features, labels, metadata
