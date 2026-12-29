# 商品售后政策 RAG 问答助手

基于 RAG（检索增强生成）构建的商品售后政策智能问答系统，支持售后知识库管理、文档检索和自然语言问答，帮助用户快速查询退换货、保修及售后服务政策。

## 项目功能

- **知识库管理**：支持 PDF、Word、TXT、Markdown、CSV 等文档上传与管理。
- **智能问答**：基于知识库检索结果生成售后政策回答。
- **混合检索**：结合向量检索与 BM25 关键词检索，提升召回效果。
- **结果重排**：通过 Rerank 模型优化检索结果相关性。
- **流式响应**：支持 SSE 实时输出回答内容。
- **来源追溯**：展示回答引用的知识文档及相关片段。
- **会话管理**：支持独立会话上下文，避免不同用户或会话之间的数据混淆。

## 技术栈

| 模块 | 技术 |
|---|---|
| 前端 | Vue 3、TypeScript、Vite、Element Plus |
| 后端 | Python、FastAPI |
| AI 应用 | LangChain、RAG |
| 大模型 | DashScope |
| 向量数据库 | Chroma |
| 检索 | Vector Search、BM25 |
| 重排 | DashScope Rerank |
| 数据存储 | SQLite |

## 系统架构

```text
Vue 3 + TypeScript
        │
        │ HTTP / SSE
        ▼
     FastAPI
        │
        ▼
   RAG 应用层
        │
   ┌────┴─────┐
   │          │
知识库检索   Prompt 构建
   │          │
   └────┬─────┘
        ▼
    Rerank
        │
        ▼
   LLM 生成回答
        │
        ▼
  回答内容 + 引用来源
```

## 项目结构

```text
project/
├── backend/             # FastAPI 接口层
├── frontend/            # Vue3 前端
├── knowledge/           # 知识库相关模块
├── custom_loader.py     # 文档加载与切分
├── knowledge.py         # 知识库构建与检索
├── combine_client.py    # RAG 问答链
├── models.py            # 模型封装
├── main.py              # 原有 Gradio 入口
├── requirements.txt     # Python 依赖
└── README.md
```

## 环境要求

- Python 3.10+
- Node.js 18+
- npm
- DashScope API Key

## 快速启动

### 1. 克隆项目

```bash
git clone <repository-url>
cd <project-directory>
```

### 2. 启动后端

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

配置 `.env`：

```env
DASHSCOPE_API_KEY=your_api_key
```

启动服务：

```bash
uvicorn backend.app:app --reload
```

### 3. 启动前端

```bash
cd frontend
npm install
npm run dev
```

## 核心技术设计

- **文档处理**：解析多种格式的售后政策文档，并进行文本切分与元数据提取。
- **知识检索**：采用向量检索与 BM25 混合检索，提高不同表达方式下的召回能力。
- **检索优化**：使用 Rerank 模型对候选文档进行相关性排序。
- **答案生成**：通过专用 Prompt 约束模型依据检索资料回答，降低无依据生成。
- **来源追溯**：将检索片段及文档元数据关联至最终回答。
- **流式交互**：通过 SSE 实现前后端实时通信。

## 项目状态

项目正在进行前后端解耦及交互层改造，逐步完善 API 接口、会话隔离、检索质量与异常处理。

## 后续规划

- 完善知识库管理与文档更新机制。
- 优化 RAG 检索效果及回答准确性。
- 完善会话管理、异常处理与安全机制。
- 增加检索效果评估与自动化测试。