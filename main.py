from src.core import VisionSearchEngine
from src.qa_engine import VisionQA
import os


def run_rag_system():
    # 1. 初始化两个引擎
    search_engine = VisionSearchEngine()
    qa_engine = VisionQA()

    # 2. 索引图片库
    search_engine.encode_images("data")

    # 3. 模拟用户提问
    # 比如：用户问 "How many people are in the picture of the beach?"
    user_query = input("\n请输入你的问题 (关于图片内容): ")

    # --- RAG 核心步骤 ---
    # A. 检索：先找到最相关的图片
    print("正在检索相关图像...")
    search_results = search_engine.search(user_query, top_k=1)

    if search_results:
        best_img_name, score = search_results[0]
        best_img_path = os.path.join("data", best_img_name)
        print(f"找到最匹配的图片: {best_img_name} (得分: {score:.2f})")

        # B. 增强生成：让 LLaVA 看着这张图回答问题
        print("大模型思考中...")
        answer = qa_engine.ask(user_query, best_img_path)

        print("-" * 30)
        print(f"系统回答: {answer}")
        print("-" * 30)
    else:
        print("未找到相关图片。")


if __name__ == "__main__":
    run_rag_system()