import requests
import base64


class VisionQA:
    def __init__(self, model_name="llava"):
        #self.url = "http://localhost:11434/api/generate"
        self.url = "http://host.docker.internal:11434/api/generate"
        self.model_name = model_name

    def encode_image_to_base64(self, image_path):
        """将图片转为 Base64 编码，以便传给模型"""
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')

    '''def ask(self, query, image_path):
        """核心问答逻辑"""
        image_base64 = self.encode_image_to_base64(image_path)

        payload = {
            "model": self.model_name,
            "prompt": query,
            "images": [image_base64],
            "stream": False
        }

        response = requests.post(self.url, json=payload)
        return response.json().get("response", "模型没理你...")'''

    def ask(self, query, image_path):
        """核心问答逻辑 - 增加中文引导"""
        image_base64 = self.encode_image_to_base64(image_path)

        # --- [关键修改] 构造强力的中文指令提示词 ---
        # 通过 System Prompt 的方式，明确要求模型使用中文
        system_instruction = "你是一个智能视觉助手，请根据提供的图片内容，使用简洁专业的中文来回答用户的问题。"
        formatted_prompt = f"{system_instruction}\n\n用户问题：{query}"
        # ---------------------------------------

        payload = {
            "model": self.model_name,  # 确保这里已经改成了 "qwen2-vl"
            "prompt": formatted_prompt,  # 使用构造好的中文提示词
            "images": [image_base64],
            "stream": False
        }

        try:
            response = requests.post(self.url, json=payload)
            response.raise_for_status()  # 检查网络请求是否成功
            return response.json().get("response", "模型没理你...")
        except Exception as e:
            return f"问答引擎连接失败: {str(e)}"