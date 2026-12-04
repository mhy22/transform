# Attention Map 与 Attention Rollout

## Attention Map
ViT 每个 Block 的注意力矩阵形状为 [B, heads, tokens, tokens]。当前配置为 [B,3,65,65]。

取 CLS 对图像 Patch 的注意力：
```python
cls_to_patches = attention[0, head_index, 0, 1:]
heatmap = cls_to_patches.reshape(8, 8)
```
其中 0 选择第一张图，head_index 选择注意力头，Query 索引 0 选择 CLS，1: 排除 CLS 自身。64 个 Patch 权重 reshape 成 8×8 网格。

## Attention Rollout
单层 Attention Map 只展示当前层关系。Rollout 尝试把各层注意力与残差路径结合，近似追踪跨层信息流：对每层多个头做融合、加入单位矩阵、行归一化、将各层矩阵按顺序连乘，最后取 CLS 对 Patch Token 的权重并 reshape 成热图。

## Notebook 中的误分类观察
原 Notebook 记录过一张真实类别为 airplane、模型预测为 ship 的样本，预测 ship 概率约 99.71%，airplane 约 0.28%。可结合原图和注意力热图观察背景、纹理或类别相似性是否值得进一步分析。

## 解释边界
注意力权重不是严格的特征重要性或因果解释。高注意力区域不一定是模型唯一依赖的区域。Rollout 是近似分析方法，不能替代消融实验、遮挡实验或梯度归因。
