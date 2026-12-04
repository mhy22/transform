# LLM、RAG、LoRA 与 Agent 学习笔记

本篇是学习笔记，不代表本仓库已实现完整 RAG 或大模型微调系统。

## RAG：检索增强生成

RAG（Retrieval-Augmented Generation）让大语言模型在生成答案前先检索外部知识，再把相关内容作为上下文交给模型。

### 离线知识库构建

1. 文档加载：PDF、Word、网页、Markdown。
2. 解析与清洗：处理乱码、页眉页脚和重复内容，尽量保留结构。
3. Chunking：将长文档切成可检索文本块。
4. Embedding：将文本块编码成向量。
5. 向量存储：保存向量、原文和元数据。

### 在线问答

1. 用户提问并将问题向量化。
2. 检索 Top-K 候选文本。
3. 可选 Reranker 重排序。
4. 将问题、检索结果和回答约束组合成 Prompt。
5. LLM 基于上下文生成答案，可返回来源引用。

### 关键概念

- Chunk Size：文本块大小；太大可能带入无关内容，太小可能丢失上下文。
- Overlap：相邻块重叠长度，缓解切分边界处上下文断裂。
- Embedding：把文本编码成稠密向量，语义相近内容通常在向量空间更接近。
- Vector Database：存储向量并支持近邻检索，如 FAISS、Chroma、Milvus。
- Cosine Similarity：衡量向量方向相似程度。
- Top-K：初次检索返回候选数量。
- Rerank：对候选文档进行更精细排序。
- Hybrid Search：结合关键词检索与向量检索。

### RAG 与 Fine-tuning

RAG 通过检索外部知识增强回答，适合私有知识和频繁更新资料。Fine-tuning 更新模型参数，更适合行为、风格、格式或任务能力适配。两者可以结合。

## LoRA / PEFT

LoRA 是参数高效微调方法，在冻结大部分预训练权重的同时加入可训练低秩更新矩阵：`W' = W + BA`。常见参数包括 rank、alpha、dropout、learning rate、epochs、batch size、scheduler 和 max length。配置需结合模型、数据量、任务和硬件。

## Agent 与工具调用

Agent 通常围绕目标执行多步处理，按需调用工具并根据工具结果继续决策。销售查询 Agent 的链路：自然语言问题 → LLM 生成 SQL → SQL 安全校验 → SQLite 执行 → 结果检查 → 自然语言回答。评估需检查 SQL 正确率、结果准确率、多轮追问、异常输入和工具调用成功率。

## MCP

MCP（Model Context Protocol）是连接 AI 应用与外部工具、资源和上下文的标准化协议，不是模型本身，也不是 Agent 推理算法。仍需做好权限控制、参数校验、错误处理和审计。
