# ViT-Tiny Learning Lab

从零实现面向 CIFAR-10 的轻量级 Vision Transformer（ViT-Tiny），记录张量维度推导、模型训练、检查点管理、注意力可视化和实验分析。

## 默认配置

| 参数 | 值 |
|---|---:|
| 输入 | 32×32 RGB |
| Patch size | 4×4 |
| Patch 数量 | 64 |
| Embedding dimension | 192 |
| Attention heads | 3 |
| Head dimension | 64 |
| Transformer depth | 6 |
| MLP ratio | 2 |
| 类别数 | 10 |

张量路径：`[B,3,32,32]` → `[B,192,8,8]` → `[B,64,192]` → `[B,65,192]` → Transformer Encoder → CLS → `[B,10]`。

## 目录

- `src/`：模型、训练和评估代码
- `configs/`：默认实验配置
- `docs/`：架构、PyTorch、训练调试、注意力、RAG 与面试笔记
- `tests/`：张量形状测试

## 运行

```bash
pip install -r requirements.txt
python -m src.train --config configs/default.json
python -m unittest discover -s tests
```

首次运行会自动下载 CIFAR-10。GPU 用户请根据 CUDA 环境安装匹配的 PyTorch。

## 实验说明

原始 Notebook 一组 30 Epoch 日志记录的最高测试准确率为 66.46%，训练准确率约 96.85%，最终分类报告准确率约 65%。原 Notebook 曾使用测试集选择最佳 Epoch，因此该数字不能视为无偏的最终测试成绩。新训练流程应使用验证集选择模型、测试集只做最终评估。整理版完整训练尚未重新运行。

RAG、LoRA、Agent 内容属于配套学习笔记，不代表本仓库已实现完整 RAG 或微调系统。
