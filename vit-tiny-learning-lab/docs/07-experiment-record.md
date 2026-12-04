# 实验记录与结果说明

## 任务配置
- 数据集：CIFAR-10
- 任务：10 类图像分类
- 输入：32×32 RGB
- 模型：个人实现的 ViT-Tiny
- 结构：Patch 4、Embedding 192、3 heads、6 Blocks、MLP ratio 2

## 原始 Notebook 中可核对的记录
一组 30 Epoch 日志中：第 1 Epoch 测试准确率 0.4688；第 10 Epoch 0.6512；第 15 Epoch 0.6646（当时记录的最高值）；第 30 Epoch 0.6516；训练集准确率 0.9685；分类报告整体 Accuracy 约 0.65。

类别 F1：
| 类别 | F1 |
|---|---:|
| airplane | 0.69 |
| automobile | 0.74 |
| bird | 0.54 |
| cat | 0.46 |
| deer | 0.58 |
| dog | 0.56 |
| frog | 0.74 |
| horse | 0.68 |
| ship | 0.78 |
| truck | 0.72 |

## 结果解释与限制
训练准确率明显高于测试准确率，存在较大泛化差距。Cat、Dog、Bird 等类别相对困难。原 Notebook 每轮都查看测试准确率并据此选择最佳 Epoch，因此 66.46% 不是严格独立测试集下的无偏最终泛化估计。

整理版脚本的完整训练实验尚未运行，不应将新配置的潜在结果写成已取得的成绩。

## 后续实验
| 实验 | 变量 | 观察指标 |
|---|---|---|
| Baseline | 当前结构 | Val Acc、Test Acc、Loss |
| 数据增强 | 开 / 关 | 泛化差距 |
| Patch Size | 4、8 | 精度、计算量 |
| Embedding dim | 192、256 | 参数量、精度 |
| Dropout / Weight Decay | 不同组合 | 验证集表现 |
| Scheduler | 固定、Cosine | 收敛速度与稳定性 |
| 模型对比 | ViT-Tiny、ResNet | 精度、参数量、训练时间 |

建议固定随机种子并重复多次，报告均值和标准差。模型选择基于验证集，最终测试集只在方案固定后使用。
