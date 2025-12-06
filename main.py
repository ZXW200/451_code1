import sys
import traceback
from pathlib import Path

from utils import create_output_dir, get_device, print_device_info, calculate_batch_size
from feature_extraction import run_feature_extraction_online
from dimensionality import run_dimensionality_reduction
from cluster import run_clustering_pipeline
from classification import run_classification_pipeline


def main():
    print("\n=== Task 2: Image Analysis - Feature Extraction, Clustering & Classification ===\n")

    # 1. 创建输出目录 & 设备信息
    output_dir = create_output_dir('pipeline', 'history')
    device = get_device()
    batch_size = calculate_batch_size(device)

    print_device_info(device)
    print(f"Batch size: {batch_size}")
    print(f"Output directory: {output_dir}\n")

    # 2. 配置要跑的 数据集 + 模型
    #    和你单文件版的设计对应：
    #    - Oxford Pets + VGG16：只做特征+降维+聚类
    #    - Food101 Top-10 + ResNet50：再加分类任务
    dataset_configs = [
        {
            'dataset_name': 'oxfordpets',
            'pretty_name': 'OxfordPets',
            'model_name': 'vgg16',
            'do_classification': False
        },
        {
            'dataset_name': 'food101_top10',
            'pretty_name': 'Food101Top10',
            'model_name': 'resnet50',
            'do_classification': True
        }
    ]

    for cfg in dataset_configs:
        ds_name = cfg['dataset_name']
        pretty = cfg['pretty_name']
        model_name = cfg['model_name']
        do_cls = cfg['do_classification']

        print("\n" + "=" * 80)
        print(f"Dataset: {pretty} ({ds_name}) | Model: {model_name}")
        print("=" * 80 + "\n")

        dataset_dir = output_dir / pretty
        (dataset_dir / 'figures').mkdir(parents=True, exist_ok=True)
        (dataset_dir / 'results').mkdir(parents=True, exist_ok=True)
        (dataset_dir / 'features').mkdir(parents=True, exist_ok=True)

        # ---------- Stage 1: 在线数据集特征提取 ----------
        print("Stage 1: Feature Extraction (online dataset)")
        features, labels, metadata = run_feature_extraction_online(
            dataset_name=ds_name,
            model_name=model_name,
            device=device,
            batch_size=batch_size,
            output_dir=dataset_dir
        )
        class_names = metadata['class_names']

        # ---------- Stage 2: 降维 + 可视化 + 聚类 ----------
        print("\nStage 2: Dimensionality Reduction & Clustering")

        dim_results = run_dimensionality_reduction(
            features, labels, class_names, dataset_dir
        )

        features_reduced = dim_results.get('reduced_features', None)
        if features_reduced is not None:
            run_clustering_pipeline(
                features_reduced, labels, class_names, dataset_dir
            )

        # ---------- Stage 3: 分类（只在 Food101 跑） ----------
        if do_cls:
            print("\nStage 3: Classification")
            run_classification_pipeline(
                features, labels, class_names,
                device, dataset_dir,
                methods=['linear', 'knn']
            )

        print(f"\nDataset {pretty} completed. Results saved under: {dataset_dir}\n")

    print("\nAll datasets completed. Full pipeline done.")


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f"ERROR: {str(e)}")
        traceback.print_exc()
        sys.exit(1)
