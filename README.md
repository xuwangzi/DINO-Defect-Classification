# DINO 缺陷分类项目

基于 DINOv2 的建筑工程缺陷分类系统。

## 📋 项目概述

本项目使用 DINOv2 作为特征提取器，结合 MLP 分类头进行建筑工程缺陷的自动分类。支持多种 DINOv2 模型变体（Small、Base、Large、Giant），并提供完整的训练和推理功能。

### 核心功能

- **模型训练**：支持冻结/解冻 backbone，多种学习率调度策略
- **模型推理**：单张图片或批量图片推理，支持 Top-K 预测
- **评估指标**：准确率、Pass@K、分类报告、混淆矩阵
- **灵活配置**：支持类别权重平衡、多种数据增强策略

## 🛠️ 安装与使用

### 1. 环境准备

```bash
# 创建虚拟环境
conda create -n dino-defect python=3.10
conda activate dino-defect

# 安装依赖
pip install -r requirements.txt
```

### 2. 准备数据

数据格式要求：
- CSV 文件包含 `defect_category_text` 字段（缺陷类别）
- CSV 文件包含 `all_image_paths` 字段（图片路径列表，JSON 格式）
- 图片文件需要实际存在

示例数据结构：
```
datasets/
├── images/
│   ├── image1.jpg
│   └── image2.jpg
└── metadata_with_image.csv
```

### 3. 下载预训练模型

DINOv2 预训练模型需要从官方仓库下载，或使用项目中已包含的模型权重。

模型应放置在：`models/pretrained_models/dinov2_vitg14_reg4_pretrain/`

### 4. 训练模型

#### 基础训练（冻结 backbone）

```bash
python src/diinov2.py \
  --model_name dinov2_vitg14 \
  --state_dict_path models/pretrained_models/dinov2_vitg14_reg4_pretrain/dinov2_vitg14_reg4_pretrain.pth \
  --data_dir datasets \
  --csv_file metadata_with_image.csv \
  --epochs 50 \
  --batch_size 32 \
  --lr 1e-4
```

#### 使用类别权重平衡

```bash
python src/diinov2.py \
  --model_name dinov2_vitg14 \
  --state_dict_path models/pretrained_models/dinov2_vitg14_reg4_pretrain/dinov2_vitg14_reg4_pretrain.pth \
  --data_dir datasets \
  --csv_file metadata_with_image.csv \
  --use_class_weights \
  --scheduler plateau \
  --patience 2 \
  --epochs 50
```

#### 使用 Warmup 余弦退火调度器

```bash
python src/diinov2.py \
  --model_name dinov2_vitg14 \
  --state_dict_path models/pretrained_models/dinov2_vitg14_reg4_pretrain/dinov2_vitg14_reg4_pretrain.pth \
  --data_dir datasets \
  --csv_file metadata_with_image.csv \
  --scheduler cosine_warmup \
  --warmup_epochs 3 \
  --min_lr 1e-5 \
  --epochs 50
```

### 5. 评估模型

```bash
python src/diinov2.py \
  --model_name dinov2_vitg14 \
  --state_dict_path models/pretrained_models/dinov2_vitg14_reg4_pretrain/dinov2_vitg14_reg4_pretrain.pth \
  --eval_from_checkpoint checkpoints/best_model.pth \
  --data_dir datasets \
  --csv_file metadata_with_image.csv \
  --pass_k 3
```

### 6. 推理

#### 单张或多张图片推理

```bash
python src/diinov2_inf.py \
  --checkpoint_path models/finetuned_models/best_model.pth \
  --state_dict_path models/pretrained_models/dinov2_vitg14_reg4_pretrain/dinov2_vitg14_reg4_pretrain.pth \
  --image_paths path/to/image1.jpg path/to/image2.jpg \
  --top_k 3
```

#### 从 JSON 文件读取图片列表

```bash
python src/diinov2_inf.py \
  --checkpoint_path models/finetuned_models/best_model.pth \
  --state_dict_path models/pretrained_models/dinov2_vitg14_reg4_pretrain/dinov2_vitg14_reg4_pretrain.pth \
  --image_list_file src/test_images.json \
  --output_file results.json
```

## 📁 项目结构

```
DINO-Defect-Classification/
├── src/                          # 源代码
│   ├── diinov2.py                # 训练和评估脚本
│   ├── diinov2_inf.py            # 推理脚本
│   ├── dinov2/                   # DINOv2 源码
│   └── test_images.json          # 测试图片列表示例
├── models/                       # 模型文件
│   ├── pretrained_models/        # 预训练模型
│   └── finetuned_models/         # 微调后的模型
├── datasets/                     # 数据集目录
├── checkpoints/                  # 训练检查点
├── requirements.txt              # 依赖列表
└── README.md                     # 项目说明
```

## ⚙️ 主要参数说明

### 训练参数

- `--model_name`: DINOv2 模型名称（dinov2_vits14, dinov2_vitb14, dinov2_vitl14, dinov2_vitg14）
- `--state_dict_path`: DINOv2 预训练权重路径
- `--data_dir`: 数据集根目录
- `--csv_file`: CSV 元数据文件路径
- `--batch_size`: 批次大小（默认：32）
- `--epochs`: 训练轮数（默认：30）
- `--lr`: 学习率（默认：1e-4）
- `--freeze_backbone`: 是否冻结 DINOv2 权重（默认：True）
- `--use_class_weights`: 是否使用类别权重平衡
- `--scheduler`: 学习率调度器类型（cosine, plateau, cosine_warmup, step）
- `--pass_k`: Pass@K 评估中的 K 值（默认：3）

### 推理参数

- `--checkpoint_path`: 模型检查点路径（必需）
- `--image_paths`: 图片路径列表
- `--image_list_file`: 包含图片路径的 JSON 文件
- `--top_k`: 返回 Top-K 预测结果（默认：3）
- `--output_file`: 输出结果 JSON 文件路径

## 🔧 技术特点

- **模块化设计**：训练、评估、推理功能分离
- **灵活配置**：支持多种学习率调度策略和训练选项
- **完整评估**：提供准确率、Pass@K、分类报告等多种指标
- **易于扩展**：支持自定义数据集和模型配置

## 📝 注意事项

1. **数据格式**：确保 CSV 文件中的 `all_image_paths` 字段为有效的 JSON 格式列表
2. **模型路径**：如果使用项目内的 dinov2 源码，无需指定 `--dinov2_repo_dir` 参数
3. **GPU 支持**：建议使用 GPU 进行训练和推理，CPU 模式速度较慢
4. **内存管理**：大批次训练时注意 GPU 内存限制

## 🙏 致谢

- DINOv2 模型：Meta AI Research
- 原始项目：RisKVA

