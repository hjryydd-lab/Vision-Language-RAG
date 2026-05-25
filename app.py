import streamlit as st
from src.core import VisionSearchEngine
from src.qa_engine import VisionQA
import os
from PIL import Image

# 页面配置
st.set_page_config(page_title="Vision-RAG 智能图文助手", layout="wide")


# 使用 st.cache_resource 确保模型只加载一次，避免重复占用显存
@st.cache_resource
def load_engines():
    search_engine = VisionSearchEngine()
    qa_engine = VisionQA()
    return search_engine, qa_engine


search_engine, qa_engine = load_engines()

# 侧边栏：图片库管理
with st.sidebar:
    st.title("📂 数据管理")

    # --- 新增：图片上传功能 ---
    st.subheader("上传新图片")
    uploaded_files = st.file_uploader("选择图片文件", type=['png', 'jpg', 'jpeg'], accept_multiple_files=True)

    if uploaded_files:
        if st.button("开始上传并索引"):
            new_count = 0
            for uploaded_file in uploaded_files:
                # 1. 保存到本地 data 目录
                save_path = os.path.join("data", uploaded_file.name)
                with open(save_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                new_count += 1

            # 2. 触发数据库索引更新
            with st.spinner(f"正在索引 {new_count} 张新图片..."):
                search_engine.encode_images("data")
            st.success(f"成功上传并索引 {new_count} 张图片！")

    st.divider()  # 分割线

    st.subheader("🗑️ 库管理与删除")

    # 从数据库获取所有图片的 ID
    # 注意：如果你的 search_engine 还没完全切换到 ChromaDB，这行会报错
    try:
        all_data = search_engine.collection.get()
        all_ids = all_data['ids']

        if all_ids:
            # 创建下拉选择框
            selected_img = st.selectbox("选择要删除的图片:", all_ids)

            # 使用 type="primary" 让删除按钮变成红色（危险操作提醒）
            if st.button("确认删除", type="primary"):
                success = search_engine.delete_image(selected_img)
                if success:
                    st.success(f"已删除: {selected_img}")
                    # 删除后必须重启页面，否则下拉列表还会有旧数据
                    st.rerun()
                else:
                    st.error("删除失败")
        else:
            st.write("库中暂无图片")
    except Exception as e:
        st.warning("请先点击下方按钮初始化数据库")

    st.divider()

    # 原有的重新索引按钮
    if st.button("全量重新索引"):
        with st.spinner("正在重新扫描整个图片库..."):
            search_engine.encode_images("data")
        st.success("同步完成！")

    st.info(f"当前库中图片总数: {search_engine.collection.count()}")

# 主界面
st.title("🔍 Vision-Language RAG 智能检索与问答")
st.markdown("---")

# 第一部分：检索
col1, col2 = st.columns([1, 1])

with col1:
    query = st.text_input("请输入搜索关键词或问题 (英文):", placeholder="e.g. a photo of a cat")
    search_button = st.button("开始检索与问答")

if search_button and query:
    # 1. 执行检索
    results = search_engine.search(query, top_k=1)

    if results:
        img_name, score = results[0]
        img_path = os.path.join("data", img_name)

        with col1:
            st.write(f"**最佳匹配:** {img_name} (得分: {score:.2f})")
            st.image(Image.open(img_path), use_container_width=True)

        # 2. 执行问答
        with col2:
            st.write("### 🤖 AI 深度理解")
            with st.spinner("LLaVA 正在思考中..."):
                answer = qa_engine.ask(query, img_path)
            st.info(answer)
    else:
        st.error("未找到相关图片。")