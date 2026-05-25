# 👁️ Vision-Language RAG: 多模态智能检索与问答系统

基于 Docker 容器化部署的多模态 RAG (Retrieval-Augmented Generation) 本地知识库系统。本项目结合了 OpenAI CLIP 的跨模态检索能力与本地视觉大模型（如 Qwen2-VL / LLaVA）的问答推理能力，实现了针对海量本地图片的“语义搜索 + 智能问答”闭环。

## ✨ 核心特性

* **🔍 跨模态语义检索**: 打破传统关键词搜索，支持使用自然语言（中/英文）直接搜索图片内容（基于 `CLIP` 与 `deep-translator` 翻译中间件）。
* **💬 深度视觉问答 (VQA)**: 结合 `Ollama` 部署的本地大模型，不仅能搜图，还能针对检索到的图片进行多轮对话与细节分析。
* **🐳 工业级容器化部署**: 采用 Docker 与 Docker Compose 统一下发环境，解决复杂依赖冲突，实现“一键启动，到处运行”。
* **⚡ 硬件自适应 Fallback**: 针对最新架构 GPU (如 RTX 50 系) 优化，在底层指令集不兼容时自动平滑降级处理，保障系统绝对稳定。
* **🎨 极简交互界面**: 基于 `Streamlit` 构建的现代化 Web 交互前端。

## 🛠️ 技术栈

* **核心算法**: OpenAI `CLIP` (ViT-B/32), `Qwen2-VL` (via Ollama)
* **向量数据库**: `ChromaDB` (持久化本地存储)
* **后端引擎**: `Python 3.10`, `PyTorch`
* **前端框架**: `Streamlit`
* **部署运维**: `Docker`, `Docker Compose`

## 🚀 快速开始

### 1. 环境准备
* 安装并启动 [Docker Desktop](https://www.docker.com/products/docker-desktop/)。
* 本地安装并启动 [Ollama](https://ollama.com/)，并拉取视觉模型：
  ```bash
  ollama run qwen2-vl
  ```

### 2. 克隆项目
```bash
git clone https://github.com/hjryydd-lab/Vision-Language-RAG.git
cd Vision-Language-RAG
```

### 3. 一键部署
```bash
docker-compose up --build
```
*启动成功后，浏览器访问 `http://localhost:8501` 即可体验。*

## 📁 目录结构

```text
Vision-Language-RAG/
├── src/                # 核心引擎代码 (检索引擎与问答引擎)
├── app.py              # Streamlit Web 前端交互逻辑
├── main.py             # 纯终端/本地运行入口
├── Dockerfile          # 容器构建蓝图
├── docker-compose.yml  # 容器服务编排
├── CLIP-main.zip       # CLIP 离线依赖包 (保护底层环境)
└── .gitignore          # Git 忽略配置
```

## 👨‍💻 作者
**Hu Jingrun** 
