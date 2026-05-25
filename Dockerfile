# 使用支持 CUDA 12.4 的 PyTorch 基础镜像
FROM pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel

# 设置工作目录
WORKDIR /app

# ... 前面的 FROM 和 WORKDIR 保持不变 ...

# 第一步：升级 pip 自身（这是解决很多安装错误的前提）
RUN pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple

# 第二步：安装基础工具类库
# 拆分安装可以让你清楚地看到是哪一个包导致了失败
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple \
    requests \
    pillow \
    streamlit \
    deep-translator

# 第三步：安装数据库和向量检索相关依赖
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple \
    chromadb

# 第四步：离线安装 CLIP (方案二)
# 1. 先用清华源安装 CLIP 必须的底层依赖
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple \
    ftfy \
    regex \
    tqdm

# 2. 把刚刚下载的 zip 包复制进容器的临时目录
COPY CLIP-main.zip /tmp/

# 3. 让 pip 直接从本地 zip 包安装
RUN pip install --no-deps /tmp/CLIP-main.zip

# 第五步：复制项目里的所有其他代码 (注意这一步必须在装完环境后)
COPY . /app

# 暴露 Streamlit 默认端口
EXPOSE 8501

# 启动命令
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]