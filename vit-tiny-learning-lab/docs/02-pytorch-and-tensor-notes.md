# PyTorch 与张量操作笔记

## nn.Module、__init__、self、super
自定义网络层通常继承 torch.nn.Module。super().__init__() 初始化父类内部状态；self 指向当前实例；__init__ 用于创建子模块和参数。

## nn.Parameter
nn.Parameter 会将 Tensor 注册为可学习参数，例如 ViT 的 CLS Token 和位置嵌入。它们会被优化器更新；普通 Tensor 赋给普通属性不会自动注册为模型参数。

## nn.Linear
nn.Linear(in_features,out_features) 对输入最后一个维度做线性变换，前面的维度保持不变。例如 Linear(192,768) 将 [B,N,192] 映射为 [B,N,768]。

## reshape、flatten、transpose、unbind
- reshape：按指定形状重新组织元素，元素总数必须一致。
- flatten(start_dim)：合并指定维度及之后的维度。
- transpose(a,b)：交换两个维度。
- unbind(dim)：沿某维拆分张量。
维度索引从 0 开始。flatten(2) 对 [B,C,H,W] 得到 [B,C,H×W]。

## train、eval、no_grad
- model.train()：训练模式，Dropout 生效，BatchNorm 使用训练批次统计量。
- model.eval()：评估模式，Dropout 关闭，BatchNorm 使用运行统计量。
- torch.no_grad()：关闭梯度记录，减少评估时开销。它与 eval 作用不同，评估时通常两者一起使用。

## 训练循环
```python
optimizer.zero_grad(set_to_none=True)
logits = model(images)
loss = criterion(logits, labels)
loss.backward()
optimizer.step()
```
PyTorch 默认累积梯度，因此每步训练前通常要清空梯度。Forward 得到预测，Loss 衡量误差，Backward 计算梯度，Optimizer 更新参数。

## Batch、Iteration、Epoch
Batch 是一次送入模型的一批样本；Iteration/Step 是一次 Batch 完成训练更新；Epoch 是完整遍历训练集一次。

## LayerNorm 与 BatchNorm
LayerNorm(192) 对单个样本的每个 Token 的最后 192 个特征归一化。BatchNorm2d(C) 通常针对每个通道，跨 Batch 和空间位置计算统计量。Transformer 常使用 LayerNorm，因为它不依赖 Batch 大小。
