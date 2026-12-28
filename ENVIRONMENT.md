# 运行环境

使用 Linux、Python 3.12 和支持 CUDA 12.8 的 NVIDIA GPU。六组正式训练每组使用一张 48 GB GPU，记录的 PyTorch 峰值显存约为 25 GiB。推理使用 batch 1。

## 安装 Python 依赖

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 torchvision==0.26.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda); assert torch.cuda.is_available()'
```

实验记录中的版本为 PyTorch 2.11.0+cu128 和 TorchVision 0.26.0+cu128。`requirements.txt` 固定本项目直接使用的公开 Python 包。骨干依赖的额外 Python 包以对应上游源码的版本要求为准。

## 准备额外运行依赖

```text
runtime-assets/
  pager_repository/
  vendor/detr_reference/
  native_ops/pager_native_ops.so
  fcos_inference/fcos_epoch10_model.pth
  weights/                                  # 仅训练
```

| 资源 | 用途 |
|---|---|
| `pager_repository/` | 兼容的 PaGeR 骨干源码，提供带跨视图注意力的 DINOv2 接口及 CameraEnc |
| `vendor/detr_reference/` | 查询式检测头使用的 Deformable DETR 实现。FCOS 不调用该源码。 |
| `native_ops/pager_native_ops.so` | 球面评估及训练所需的旋转框算子，也包含查询式检测头使用的可变形注意力算子 |
| `SPHERICAL_IOU_LIB` | 环境变量，指向包含 `sph2pob_efficient.py` 的 Sph2Pob 实现目录 |
| `fcos_inference/` | FCOS 完整推理权重，包含骨干、相机编码器、特征适配器和检测头 |
| `weights/` | 训练时所用的共享初始化及校验文件。FCOS 推理可跳过此项。 |

编译扩展需与 Linux 平台、PyTorch 版本、CUDA 版本和 GPU 架构兼容。安装 Python 包后仍需准备上表所列的外部资源。

### 球面 IoU 与旋转框算子来源

- **球面框几何与 IoU 方法**见 [Sph2Pob 官方代码](https://github.com/AntXinyuan/sph2pob) 和 [IJCAI 2023 论文](https://www.ijcai.org/proceedings/2023/137)。FCOS 在球面 NMS 和验证评估中使用该几何变换。
- **平面旋转框 IoU 算子**参考 [MMCV 的 box_iou_rotated](https://mmcv.readthedocs.io/en/latest/api/generated/mmcv.ops.box_iou_rotated.html)。本仓库入口使用适配的 native_ops 扩展。直接安装上游 MMCV 不会生成该扩展。

上游链接提供算法和算子来源。与本仓库接口完全匹配的几何模块版本及 native_ops 构建说明待补。

## 数据和运行检查

按 [README](README.md) 设置 `DATASET` 为包含 `annotations/` 与 `images/` 的 360Indoor 根目录。该路径独立于 `runtime-assets/`。配置 `SPHERICAL_IOU_LIB` 后，先执行 `prepare` 检查运行依赖，再按所需用途执行 FCOS 推理或训练预检。
