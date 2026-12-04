# ViT-Tiny 架构与张量维度

## Patch Embedding

输入图像为 `[B,3,32,32]`。使用 `Conv2d(3,192,kernel_size=4,stride=4)` 得到 `[B,192,8,8]`，即 8×8=64 个 Patch。

```python
x = self.proj(x)       # [B,192,8,8]
x = x.flatten(2)       # [B,192,64]
x = x.transpose(1, 2)  # [B,64,192]
```

`flatten(2)` 从维度索引 2 开始合并 H、W；`transpose(1,2)` 将张量转成 `[Batch, Tokens, Embedding]`。192 是设定的 embedding 超参数。当前 3 个注意力头，因此每头维度为 192/3=64。

## CLS Token 与位置编码

在 `[B,64,192]` 序列开头拼接可学习 CLS Token，得到 `[B,65,192]`。CLS 用于汇总整张图像表示。Self-Attention 本身不直接编码明确的空间位置信息，因此加入 `[1,65,192]` 位置嵌入。

## Q、K、V

线性层一次生成 Q、K、V，reshape 和 transpose 后均为 `[B,3,65,64]`。

`Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) V`

Q 与 K 点积得到 Token 相关性分数；缩放项控制数值尺度，Softmax 转为权重，再对 V 加权聚合。注意力矩阵为 `[B,3,65,65]`。多个头拼接回 192 维后，还需 Linear 投影混合不同头的信息。

## Transformer Block

本项目使用 Pre-LayerNorm：

```python
x = x + attention(norm1(x))
x = x + mlp(norm2(x))
```

Attention 负责 Token 间交互；MLP 在每个 Token 的特征维度上做非线性变换。MLP 隐藏维度为 192×2=384，激活为 GELU。残差连接保留输入路径并改善梯度传播。

## LayerNorm 与分类头

`LayerNorm(192)` 对每个样本的每个 Token 内部 192 个特征归一化，不是在 Token 之间归一化。最后取 CLS Token `x[:,0]`，映射为 10 个类别 logits。CrossEntropyLoss 直接接收 logits 和整数标签。

## 形状速查

| 操作 | 形状 |
|---|---|
| 输入 | `[B,3,32,32]` |
| Patch Embedding | `[B,64,192]` |
| 加 CLS | `[B,65,192]` |
| Q/K/V | `[B,3,65,64]` |
| Attention | `[B,3,65,65]` |
| MLP 隐藏层 | `[B,65,384]` |
| logits | `[B,10]` |

Attention Map / Rollout 可帮助观察模型内部信息交互，但不能直接证明模型决策的因果依据。
