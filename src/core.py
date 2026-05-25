import torch
import clip
from PIL import Image
import os
import chromadb
from chromadb.utils.embedding_functions import EmbeddingFunction
from deep_translator import GoogleTranslator

class VisionSearchEngine:
    '''def __init__(self, model_name="ViT-B/32"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # 1. 关键修改：强制先在 CPU 上加载模型（规避 GPU 强制初始化 FP16 的问题）
        self.model, self.preprocess = clip.load(model_name, device="cpu")

        # 2. 在安全的 CPU 环境下，将模型转为标准的 FP32 单精度
        self.model = self.model.float()

        # 3. 转换完毕后，再将整个健康的 FP32 模型推送到你的 RTX 5060 显卡上
        self.model = self.model.to(self.device)'''

    def __init__(self, model_name="ViT-B/32"):
        # 1. 强制设定为 CPU 模式，绕过显卡架构不兼容问题
        self.device = "cpu"

        # 2. 在 CPU 上加载模型并保持为 FP32 精度
        self.model, self.preprocess = clip.load(model_name, device=self.device)
        self.model = self.model.float()

        # 下面初始化 ChromaDB 的代码保持不变
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db")

        # 1. 初始化 ChromaDB 持续化客户端 (下面保持不变)
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db")

        # 2. 创建或获取一个名为 "image_vectors" 的集合
        # 这里的 metadata 指定使用余弦相似度 (cosine)
        self.collection = self.chroma_client.get_or_create_collection(
            name="image_vectors",
            metadata={"hnsw:space": "cosine"}
        )

    # src/core.py

    def delete_image(self, img_id):
        """
        根据 ID (文件名) 同时从数据库和磁盘中删除图片
        """
        try:
            # 1. 从 ChromaDB 中删除向量索引
            self.collection.delete(ids=[img_id])

            # 2. 从磁盘 data 文件夹中删除物理文件
            file_path = os.path.join("data", img_id)
            if os.path.exists(file_path):
                os.remove(file_path)

            print(f"成功删除图片及其索引: {img_id}")
            return True
        except Exception as e:
            print(f"删除失败: {e}")
            return False

    def encode_images(self, folder_path):
        """扫描文件夹，提取特征并存入 ChromaDB"""
        for img_name in os.listdir(folder_path):
            if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                # 检查是否已经索引过，避免重复处理
                existing = self.collection.get(ids=[img_name])
                if existing['ids']:
                    continue

                path = os.path.join(folder_path, img_name)
                image = self.preprocess(Image.open(path)).unsqueeze(0).to(self.device)

                with torch.no_grad():
                    features = self.model.encode_image(image)
                    features /= features.norm(dim=-1, keepdim=True)

                # 3. 将特征存入数据库
                # ids: 图片名, embeddings: 特征列表, metadatas: 存储图片路径方便后续读取
                self.collection.add(
                    embeddings=[features.cpu().numpy().flatten().tolist()],
                    metadatas=[{"path": path}],
                    ids=[img_name]
                )
        print(f"目前数据库中共有 {self.collection.count()} 张图片。")

    def search(self, query_text, top_k=1):
        """利用 ChromaDB 进行向量检索"""
        '''text_tokens = clip.tokenize([query_text]).to(self.device)
        with torch.no_grad():
            text_features = self.model.encode_text(text_tokens)
            text_features /= text_features.norm(dim=-1, keepdim=True)'''
        """利用 ChromaDB 进行向量检索（支持中文输入）"""

        # --- 新增：中文转英文翻译逻辑 ---
        try:
            # 自动检测输入语言并翻译为英文
            # 这里使用 GoogleTranslator (需联网)，如果容器无法联网，下文有备选方案
            translated_text = GoogleTranslator(source='auto', target='en').translate(query_text)
            print(f"DEBUG: 原始输入: {query_text} -> 翻译结果: {translated_text}")
        except Exception as e:
            print(f"翻译失败，使用原句: {e}")
            translated_text = query_text
        # -----------------------------

        # 使用翻译后的文本进行 tokenize
        text_tokens = clip.tokenize([translated_text]).to(self.device)

        with torch.no_grad():
            text_features = self.model.encode_text(text_tokens)
            text_features /= text_features.norm(dim=-1, keepdim=True)
        # 4. 直接调用数据库的检索接口
        query_embeddings = text_features.cpu().numpy().flatten().tolist()
        results = self.collection.query(
            query_embeddings=[query_embeddings],
            n_results=top_k
        )

        # 格式化返回结果，保持与 main.py 兼容
        # results['ids'][0] 是文件名，results['distances'][0] 是相似度距离
        formatted_results = []
        if results['ids'][0]:
            for i in range(len(results['ids'][0])):
                # 注意：ChromaDB 在 cosine 空间下返回的是 1 - cosine_similarity
                score = 1 - results['distances'][0][i]
                formatted_results.append((results['ids'][0][i], score))

        return formatted_results