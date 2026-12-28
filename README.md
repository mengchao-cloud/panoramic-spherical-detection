# 360Indoor 球面检测复现

本仓库提供两个入口。使用发布的 **FCOS 权重**复现推理，或使用配置自行训练其他检测头。使用者可以指定自己的环境、数据和模型文件位置。

## 环境

安装命令、依赖版本和运行资源目录见 [环境配置](ENVIRONMENT.md)。球面 IoU 的算法与参考实现见 [Sph2Pob 官方仓库](https://github.com/AntXinyuan/sph2pob)。

使用 Linux 和支持 CUDA 的 NVIDIA GPU。实验环境为 Python 3.12、PyTorch 2.11.0+cu128 和 TorchVision 0.26.0+cu128。正式训练每组使用一张 48 GB GPU。请将 `CUDA_VISIBLE_DEVICES` 改成分配给你的 GPU。

```bash
ASSETS=/path/to/runtime-assets
DATASET=/path/to/360indoor
PY=python
export CUDA_VISIBLE_DEVICES=0
export SPHERICAL_IOU_LIB=/path/to/sph2pob-library
```

运行资源目录下需要 `pager_repository/`、`vendor/` 和 `native_ops/`。它们分别提供兼容的骨干实现、检测头依赖和匹配 PyTorch/CUDA ABI 的编译算子。训练时还需要 `weights/` 中的初始化文件，FCOS 推理使用完整模型权重，可跳过初始化权重加载。

数据目录需要 `annotations/train_full.json`、`annotations/val_full.json`、`images/train2017/` 和 `images/val2017/`。BFoV 输入标注依次为经度、余纬和横纵 FoV，单位为度。经度范围为 [0, 360)，余纬范围为 [0, 180)。

## 360Indoor 验证结果

下表采用最终复测记录。Ours 各检测头使用十视图设置。数值以百分数表示。

| 方法 | 检测头 | AP | AP50 |
|---|---|---:|---:|
| Ours | RetinaNet | 20.46 | 39.51 |
| Ours | Deformable DETR | 14.24 | 33.47 |
| Ours | Cascade R-CNN | **23.30** | 45.89 |
| Ours | ATSS | 19.72 | 40.22 |
| Ours | FCOS | 21.98 | 44.75 |
| Ours | Faster R-CNN | 22.29 | **46.56** |

## 1. FCOS 推理与评估

```bash
RUN=/path/to/new-runs/fcos
"$PY" run_experiment.py prepare --head fcos --run-dir "$RUN" --runtime "$ASSETS"
"$PY" run_experiment.py infer --head fcos --run-dir "$RUN" --dataset "$DATASET" \
  --checkpoint "$ASSETS/fcos_inference/fcos_epoch10_model.pth" \
  --output /path/to/new-evaluation/fcos
```

FCOS 推理所需文件为 `fcos_epoch10_model.pth`，包含已训模型的全部必要参数。SHA-256 为 `f2ded81e5b0c6e2d6e88e3e75c719a356f8deceff92af964357bf1a029555cea`。公开下载地址待发布。评估输出包括 BFoV 预测、真值、实际图像 ID 和 AP 指标。该权重的原始评估记录为 AP 21.4774、AP50 44.3385。表中 FCOS 复测结果对应的权重和评估配置尚待确认。

## 2. 自行训练其他检测头

将 `HEAD` 设为 `retinanet`、`detr`、`faster_rcnn`、`cascade_rcnn` 或 `atss`。各组从共同初始化出发，使用独立的输出目录。

```bash
HEAD=retinanet
RUN=/path/to/new-runs/$HEAD
"$PY" run_experiment.py prepare --head "$HEAD" --run-dir "$RUN" --runtime "$ASSETS"
"$PY" run_experiment.py preflight --head "$HEAD" --run-dir "$RUN" --dataset "$DATASET"
"$PY" run_experiment.py train --head "$HEAD" --run-dir "$RUN" --dataset "$DATASET"
```

训练配置位于 `configs/<head>/finetune_config.json`。默认训练 10 轮，有效 batch 为 4，在第 5、10 轮做全量验证。训练使用独立输出目录和配置指定的初始化。
