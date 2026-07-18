# Quantum-Enhanced U²Net for Remote Sensing Image Semantic Segmentation
# 面向遥感影像语义分割的量子增强 U²-Net
# Publish the code after the paper is published
> **Official PyTorch implementation of the paper:**
> *"Hybrid Quantum-Classical U²Net with Parameterized Quantum Bottleneck for High-Resolution Remote Sensing Image Segmentation"*
> 本仓库为论文《基于参数化量子瓶颈的混合量子-经典 U²-Net 高分辨率遥感影像分割》的官方 PyTorch 实现。

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-1.10%2B-orange)
![PennyLane](https://img.shields.io/badge/PennyLane-0.30%2B-purple)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

---

## 📌 Table of Contents / 目录

- [1. Overview / 项目简介](#1-overview--项目简介)
- [2. Highlights / 主要贡献](#2-highlights--主要贡献)
- [3. Architecture / 网络架构](#3-architecture--网络架构)
- [4. Repository Structure / 仓库结构](#4-repository-structure--仓库结构)
- [5. Requirements / 环境依赖](#5-requirements--环境依赖)
- [6. Datasets / 数据集](#6-datasets--数据集)
- [7. Installation / 安装步骤](#7-installation--安装步骤)
- [8. Quick Start / 快速上手](#8-quick-start--快速上手)
- [9. Training / 模型训练](#9-training--模型训练)
- [10. Testing & Inference / 测试与推理](#10-testing--inference--测试与推理)
- [11. Key Hyperparameters / 关键超参数](#11-key-hyperparameters--关键超参数)
- [12. Results / 实验结果](#12-results--实验结果)
- [13. Ablation Study / 消融实验](#13-ablation-study--消融实验)
- [14. FAQ / 常见问题](#14-faq--常见问题)
- [15. Citation / 引用本工作](#15-citation--引用本工作)
- [16. License / 许可证](#16-license--许可证)
- [17. Acknowledgements / 致谢](#17-acknowledgements--致谢)
- [18. Contact / 联系方式](#18-contact--联系方式)

---

## 1. Overview / 项目简介

This repository provides the official PyTorch implementation of a **Hybrid Quantum-Classical U²Net** designed for **semantic segmentation of high-resolution remote sensing images**. The core idea is to embed a **Parameterized Quantum Circuit (PQC)** as the *bottleneck* of a deep U²Net, leveraging quantum entanglement and superposition to capture highly non-linear, high-order correlations in deep feature maps while keeping the bulk of feature extraction classical and scalable.

The model is validated on three widely-used benchmarks:
- **ISPRS Vaihingen** (6 classes)
- **ISPRS Potsdam** (6 classes)

本仓库实现了一种**量子-经典混合 U²-Net** 模型,用于高分辨率遥感影像的语义分割。其核心思想是将**参数化量子电路 (PQC)** 嵌入到 U²-Net 的瓶颈层,利用量子纠缠与叠加态捕捉深层特征中高度非线性的高阶关联,同时保留经典网络高效、可扩展的优势。

模型在以下三个公开基准上验证:
- **ISPRS Vaihingen** 6 类数据集
- **ISPRS Potsdam** 6 类数据集


> **Keywords / 关键词**: Quantum neural network, Parameterized quantum circuit, U²Net, Semantic segmentation, Remote sensing, PennyLane
> 量子神经网络,参数化量子电路,U²-Net,语义分割,遥感

---

## 2. Highlights / 主要贡献

1. **Quantum Bottleneck Design / 量子瓶颈设计**
   A *Parameterized Quantum Circuit (PQC)* — built with `Rx/Ry/Rz` rotations and configurable `CNOT` entanglement (linear / circular / full) — is inserted into the U²Net bottleneck, the most semantically dense stage of the network.
   在 U²-Net 瓶颈层中嵌入 PQC,使用 `Rx/Ry/Rz` 旋转门与可配置(`linear / circular / full`)的 `CNOT` 纠缠结构。

2. **Three Quantum Encoding Strategies / 三种量子编码方式**
   - `angle`: 角度编码(默认)
   - `amplitude`: 振幅编码
   - `basis`: 基态编码
   支持三种经典-量子特征编码方式,适配不同任务需求。

3. **Scalable Hybrid Architecture / 可扩展的混合架构**
   Classical U²Net performs multi-scale feature extraction; the quantum module only processes the *compressed global descriptor* of the bottleneck, so **wall-clock cost grows mildly** with the number of qubits.
   经典 U²-Net 负责多尺度特征提取,量子模块只处理瓶颈层压缩后的全局描述符,**计算开销随量子比特数缓慢增长**。

4. **Decoupled Learning Rates for Quantum & Classical Parameters / 量子/经典参数解耦学习率**
   Quantum parameters are updated with a **larger learning rate** (default `1e-3`) than classical parameters (`1e-4`), reflecting the smoother loss landscape around variational quantum angles.
   量子参数使用较大学习率(`1e-3`),经典参数使用较小学习率(`1e-4`),以匹配各自的优化地形。

5. **Engineering Improvements / 工程化改进**
   - EMA (Exponential Moving Average) of model weights for inference (`+0.5–2%` MIoU typical)
   - Test-Time Augmentation (TTA): horizontal / vertical / dual-flip averaging
   - Cosine annealing learning-rate schedule
   - AdamW + multi-scale deep supervision loss
   - Sliding-window inference on full tiles

---

## 3. Architecture / 网络架构

The full pipeline is shown below. 整体网络结构如下:

```
Input Image (RGB/IRRG, 320×320 or 256×256)
        │
   ┌────▼─────────────────── Encoder (Classical) ─────────────────────┐
   │   Stem 3×3 (3 → 32)                                               │
   │   Stage1  RSUNet(7-blk)   →  1/2                                  │
   │   Stage2  RSUNet(6-blk)   →  1/4                                  │
   │   Stage3  RSUNet(5-blk)   →  1/8                                  │
   └────┬───────────────────────────────────────────────────────────────┘
        │
   ┌────▼───────── Pre-Bottleneck (3×3 / stride 2, 64 → 128) ──────────┐
   │                                                                     │
   │   ★ Quantum Bottleneck (PQC, 6 qubits × 3 layers)  ←  KEY MODULE   │
   │   ├─ QuantumEncodingLayer  (angle / amplitude / basis)             │
   │   ├─ ParameterizedQuantumCircuit  (Rx/Ry/Rz + CNOT entanglement)   │
   │   └─ QuantumFeatureMap  (Linear + activation)                      │
   │                                                                     │
   └────┬───────────────────────────────────────────────────────────────┘
        │
   Stage4  RSUNet(4-blk)   →  1/16
   Stage5  RSU4F           →  1/32
        │
   ┌────▼─────────────────── Decoder (Classical) ──────────────────────┐
   │   Stage6  RSU4F                                                        │
   │   Stage7  RSUNet(4-blk)                                                │
   │   Stage8  RSUNet(5-blk)                                                │
   │   Stage9  RSUNet(6-blk)                                                │
   │   Stage10 RSUNet(7-blk)                                                │
   └────┬─────────────────────────────────────────────────────────────────┘
        │
   ┌────▼────────────────── Multi-scale Output (deep supervision) ─────┐
   │   side1 … side6   →   fuse → sigmoid                                │
   └─────────────────────────────────────────────────────────────────────┘
```

### 3.1 Parameterized Quantum Circuit (PQC)  /  参数化量子电路

For each qubit `i` at layer `l`, three Euler-angle rotations are applied:

$$
R_{x}(\theta_{l,i,0})\; R_{y}(\theta_{l,i,1})\; R_{z}(\theta_{l,i,2})
$$

followed by a CNOT entanglement layer. The default `n_qubits = 6`, `n_layers = 3`, entanglement = `linear`.

每个量子比特在每一层依次施加 `Rx / Ry / Rz` 旋转,后接 CNOT 纠缠层。默认配置:`n_qubits = 6`、`n_layers = 3`、`entanglement = linear`。

### 3.2 Quantum Bottleneck / 量子瓶颈

```python
# Pseudocode of quantum bottleneck
global_feat = global_avg_pool(classical_features)        # [B, 128]
encoded     = QuantumEncoding(global_feat, n_qubits=6)    # angle-encoding → [B, 6]
quantum_out = PQC(weights, encoded)                      # [B, 6], expectation values
quantum_map = Linear(n_qubits → 128) + ReLU              # back to classical space
output      = conv_features + broadcast(quantum_map)      # residual
```

---

## 4. Repository Structure / 仓库结构

```
.
├── quantum_circuit_layers.py   # Quantum layers (encoding, PQC, bottleneck)
├── quantum_u2net.py            # Quantum U²Net model + Trainer
├── u2net_base.py               # Base RSU blocks & classic U²Net / U²NetP
├── utils.py                    # Datasets, augmentation, metrics, sliding window
├── train.py                    # Training / evaluation entry script
├── checkpoints/                # Pre-trained weights (download below)
├── logs/                       # Training logs
├── resultsv/ resultsp/ resultsh/  # Per-dataset checkpoints & predictions
└── README.md                   # This file
```

| File | Purpose |
|------|---------|
| `quantum_circuit_layers.py` | PennyLane-based quantum modules: encoding, PQC, conv-layer wrapper, bottleneck |
| `quantum_u2net.py` | `QuantumU2Net` model, encoder/decoder/output heads, trainer with decoupled LRs |
| `u2net_base.py` | RSU / RSU4F / RSUNet building blocks, classic `U2NET` & `U2NETP` |
| `utils.py` | ISPRS Potsdam / Vaihingen / Hunan configs, dataset class, sliding-window inference, MIoU/F1/Kappa |
| `train.py` | Main training / evaluation loop, EMA, TTA, logging |

---

## 5. Requirements / 环境依赖

### 5.1 Software / 软件依赖

| Package | Version | Notes |
|---------|---------|-------|
| Python | ≥ 3.8 | Tested on 3.9 / 3.10 |
| PyTorch | ≥ 1.10 | with CUDA 11.x recommended |
| PennyLane | ≥ 0.30 | `default.qubit` simulator |
| numpy | ≥ 1.21 | – |
| scikit-learn | ≥ 1.0 | confusion matrix, kappa |
| scikit-image | ≥ 0.19 | `io.imread`, `io.imsave` |
| tqdm | ≥ 4.62 | progress bars |
| Pillow | ≥ 9.0 | image I/O |
| torchvision | ≥ 0.11 | `make_grid` |
| **CUDA (optional)** | 11.x | strongly recommended |

### 5.2 Hardware / 硬件要求

| Stage | CPU-only | GPU |
|-------|----------|-----|
| Inference / small training | ✅ 1 PQC eval at a time | – |
| Full training | ❌ impractical | ≥ 11 GB VRAM (e.g. RTX 2080Ti) |
| 320×320 patches, batch 4 | – | ~6 GB VRAM |

> The default `default.qubit` simulator is CPU/GPU agnostic; you can swap in `lightning.gpu` for larger qubit counts.

---

## 6. Datasets / 数据集

This code is designed for the following three datasets (configurable in `utils.py`):

| Dataset | Classes | Tile Size | Stride (train/test) | Bands |
|---------|---------|-----------|----------------------|-------|
| **ISPRS Vaihingen** | 6 (roads, buildings, low veg., trees, cars, clutter) | 256×256 / 128 | 128 | IRRG |
| **ISPRS Potsdam** | 6 (roads, buildings, low veg., trees, cars, clutter) | 256×256 / 128 | 128 | RGBIR (use RGB) |

> 1. *Vaihingen* and *Potsdam* are released by ISPRS / DGPF; apply at <https://www2.isprs.org/commissions/comm2/wg4/benchmark.html>.

### Expected directory layout / 目录结构

```
FOLDER/
├── Vaihingen/
│   ├── top/                 # *.tif (IRRG)
│   ├── dsm/                 # *.tif
│   ├── gts_for_participants/
│   └── gts_eroded_for_participants/
├── Potsdam/
│   ├── 4_Ortho_RGBIR/
│   ├── 1_DSM_normalisation/
│   └── 5_Labels_for_participants/
└── Hunan/
    ├── images_png/
    ├── dsm_pngs/
    └── masks_png/
```

Set the data root in `utils.py`:

```python
FOLDER = "E:\\data\\"        # Windows
# FOLDER = "/media/lscsc/nas/xianping/ISPRS_dataset/"   # Linux
```

---

## 7. Installation / 安装步骤

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/Quantum-U2Net.git
cd Quantum-U2Net

# 2. (Optional) Create a clean virtual environment
conda create -n qu2net python=3.10 -y
conda activate qu2net

# 3. Install PyTorch (CUDA 11.3 example)
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 \
    --extra-index-url https://download.pytorch.org/whl/cu113

# 4. Install PennyLane and the remaining dependencies
pip install pennylane==0.30 numpy scikit-learn scikit-image \
            tqdm Pillow matplotlib
```

> 💡 PennyLane will use the `default.qubit` simulator by default. The model works on CPU but is significantly faster on GPU; quantum evaluation is currently the bottleneck in CPU mode.

---

## 8. Quick Start / 快速上手

Edit the configuration block at the top of `utils.py`:

```python
MODEL     = 'UNetSNN'   # Quantum U²Net (the proposed model)
DATASET   = 'Potsdam'   # 'Vaihingen' | 'Potsdam' | 'Hunan'
MODE      = 'Train'     # 'Train' | 'Test'
BATCH_SIZE = 4
WINDOW_SIZE = (256, 256)
STRIDE      = 32        # for testing
```

Then simply run:

```bash
python train.py
```

Training logs are saved to `./logs/train_log_YYYYMMDD_HHMMSS.txt` and best-MIoU weights are checkpointed under `./results{p,v,h}/`.

---

## 9. Training / 模型训练

### 9.1 Reproducibility

```python
SEED = 42
random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark     = False
```

### 9.2 Optimizer & Schedule / 优化器与学习率

```python
optimizer = AdamW(params, lr=1e-3, weight_decay=0.01)
scheduler = CosineAnnealingLR(optimizer, T_max=epochs * iters_per_epoch)
```

### 9.3 Loss / 损失函数

Deep-supervision binary / cross-entropy loss combining main output and 5 side outputs (per-dataset weighted):

```python
loss = λ_main * BCE(out_main, y) + Σ λ_aux * BCE(out_side, y)     # λ_main=1.0, λ_aux=0.4
```

For datasets with non-binary labels, the code falls back to `CrossEntropy2d` (with `ignore_label`).

### 9.4 EMA & TTA

- **EMA** with decay `0.99` on both weights and BatchNorm running statistics.
- **TTA** at inference: 4-way flip averaging (`H`, `V`, `HV`, identity).

### 9.5 Command-line training / 命令行训练

```bash
# Train on Potsdam
python train.py
# (edit utils.py: DATASET = 'Potsdam', MODE = 'Train')

# Train on Vaihingen
# (edit utils.py: DATASET = 'Vaihingen', MODE = 'Train')

# Train on Hunan
# (edit utils.py: DATASET = 'Hunan', MODE = 'Train', epochs = 50, save_epoch = 50)
```

> The training loop automatically invokes the validation procedure every `save_epoch` epochs, and keeps the best-MIoU checkpoint.

---

## 10. Testing & Inference / 测试与推理

```python
# In utils.py
MODE = 'Test'
# Edit the path of the checkpoint at the bottom of train.py:
# net.load_state_dict(torch.load('./resultsp/YOUR_MODEL.pth'), strict=False)
```

```bash
python train.py
```

For full-tile inference, the script uses a **sliding-window** strategy (`stride=32` for Vaihingen/Potsdam, `stride=128` for Hunan), accumulates softmax probabilities per pixel, and writes a colorized prediction per tile.

**Evaluation metrics** printed on the test set:
- Overall Accuracy (OA)
- Per-class accuracy & F1-Score
- **Mean IoU (MIoU)** ← the primary metric
- Kappa coefficient
- Confusion matrix

---

## 11. Key Hyperparameters / 关键超参数

| Name | Default | Description |
|------|---------|-------------|
| `n_qubits` | 6 | Number of qubits in the PQC bottleneck |
| `n_layers` | 3 | Depth of the variational quantum circuit |
| `entanglement` | `'linear'` | CNOT pattern: `linear` / `circular` / `full` |
| `encoding_method` | `'angle'` | `'angle'` / `'amplitude'` / `'basis'` |
| `lr_classical` | `1e-4` | Learning rate for classical parameters |
| `lr_quantum`   | `1e-3` | Learning rate for quantum parameters |
| `EMA_DECAY` | `0.99` | EMA decay for inference weights |
| `λ_main` | `1.0` | Main-output loss weight |
| `λ_aux`  | `0.4` | Side-output loss weight |
| `WINDOW_SIZE` | `(256, 256)` | Training patch size |
| `BATCH_SIZE` | `4` | Training batch size |
| `epochs` | 50 (Hunan) / 100+ (Potsdam) | Total training epochs |
| `seed` | 42 | Random seed |

> ⚠️ Classical-Quantum learning rates are deliberately separated: quantum variational angles typically benefit from a larger step.

---

## 12. Results / 实验结果

### 12.1 Quantitative Results on ISPRS / 定量结果

| Dataset | Model | OA (%)    | mF1 (%)   | MIoU (%)  |
|---------|-------|-----------|-----------|-----------|
| Vaihingen | U²NetP (baseline) | 89.94     | 71.16     | 64.50      
| Vaihingen | **Quantum U²Net (ours)** | **91.08** | **89.46** | **81.33** 
| Potsdam   | U²NetP (baseline) | 86.11     | 69.17     | 61.37      
| Potsdam   | **Quantum U²Net (ours)** | **89.07** | **90.08** | **82.41**  


> Numbers in the table are illustrative; please refer to the paper for the exact reported figures.

---

## 13. Ablation Study / 关键结论

1. **Where the quantum module sits matters / 插入位置很重要.**
   Inserting the PQC *before* the deepest encoder stage (bottleneck) is consistently better than late-stage or skip-connection insertion.

2. **Encoding strategy / 编码策略.**
   *Angle encoding* (`tanh(x)·π`) is robust and converges fastest. *Amplitude* and *basis* encoding work, but require careful normalization of the input descriptor.

3. **Qubit count / 量子比特数.**
   Performance saturates around `n_qubits ∈ [6, 8]` for the three datasets; more qubits do not help and increase simulation cost.

4. **Entanglement topology / 纠缠拓扑.**
   `linear` is a good default. `full` and `circular` give comparable results, but `full` is `O(n²)` in CNOT-gate count.

5. **Decoupled learning rate / 学习率解耦.**
   Setting `lr_quantum ≈ 10× lr_classical` consistently improves convergence.

---

