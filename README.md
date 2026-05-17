# Zhengzhi QA (思政领域 GraphRAG 数据抽取与入库引擎)

本项目是一个专门针对“思政（思想政治）”领域文档的 GraphRAG（Graph Retrieval-Augmented Generation）后端数据处理流水线。项目集成了向量数据库（Qdrant）和图数据库（Neo4j），通过大模型 API 实现文本的向量化及知识图谱三元组抽取。

## 项目架构与功能

本项目主要包含以下两个核心脚本与环境配置：

1. **`ingest.py` (文档切分与向量化入库)**
   - **功能**：读取 `docs` 目录下的所有 PDF 文档，提取全文并进行文本清洗与分块（Chunking）。
   - **向量化**：调用 [硅基流动 (SiliconFlow)](https://siliconflow.cn/) API，使用 `BAAI/bge-m3` 模型对文本块进行向量化处理。
   - **存储**：将带有元数据的文本向量化表示存入 **Qdrant** 向量数据库中。

2. **`extract_kg.py` (知识图谱三元组抽取)**
   - **功能**：从 Qdrant 中分页读取文本块。
   - **抽取**：调用 **DeepSeek** 大模型 API（`deepseek-chat`），通过精心设计的 Prompt 从每个文本块中精准抽取符合预定义实体类型和关系类型的知识三元组。
   - **存储**：将提取到的实体和关系（包含来源出处）写入 **Neo4j** 图数据库，构建领域知识图谱。

3. **基础设施 (`docker-compose.yml`)**
   - 一键启动所需的基础数据库服务：`Neo4j`（含 APOC 插件）和 `Qdrant`。
   - 配置了数据持久化挂载卷。

## 快速开始

### 1. 环境准备

确保本机已安装 Docker 与 Docker Compose。

启动基础设施（Neo4j 和 Qdrant）：
```bash
docker-compose up -d neo4j qdrant
```

此时可以通过浏览器访问：
- Neo4j Browser: `http://localhost:7474` (默认账户: `neo4j` / `Zhengzhi2026`)
- Qdrant Dashboard: `http://localhost:6333/dashboard`

### 2. 准备数据源

在项目根目录下创建 `docs` 文件夹，并将需要处理的思政领域 PDF 文档放入其中。

### 3. 配置环境变量与运行

脚本设计在 Docker 容器 `zhengzhi-backend` 内运行（基于 `python:3.11-slim`），也可在本地 Python 环境下运行（需安装相应的依赖，如 `pdfplumber`, `qdrant_client`, `neo4j`, `requests`, `tqdm` 等）。

#### 运行 `ingest.py`
需要提供硅基流动的 API KEY：
```bash
export SILICONFLOW_API_KEY="your_siliconflow_api_key"
python backend/ingest.py
```

#### 运行 `extract_kg.py`
需要提供 DeepSeek 的 API KEY：
```bash
export DEEPSEEK_API_KEY="your_deepseek_api_key"
python backend/extract_kg.py
```
*(支持使用 `--limit` 和 `--offset` 参数进行局部调试测试)*

## 知识图谱 Schema 约束

为保证图谱质量，大模型抽取被严格限制在以下范围内：
- **实体类型 (Entity Types)**: 理论, 人物, 著作, 概念, 事件, 政策, 组织, 方法
- **关系类型 (Relation Types)**: 提出, 包含, 影响, 引用, 批判, 属于, 发生于, 主张, 应用于, 源于

## 注意事项

- **API 限流**：脚本内部已实现基础的重试机制与调用延时（`time.sleep`），防止触发 API 并发限制。
- **数据持久化**：数据库的数据被挂载在 `./neo4j/data` 和 `./qdrant/storage` 等本地目录中，请勿随意删除以防数据丢失。
