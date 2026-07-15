"""
测试 LLM 连接
"""
import sys
from pathlib import Path

# 将项目根目录添加到 Python 路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import HumanMessage
from app.config import settings

load_dotenv()


def test_llm_connection():
    """测试 LLM 模型连接"""

    print(f"测试模型 {settings.qwen_model_name} 连接...")

    try:
        # 初始化模型
        model = ChatTongyi(
            model=settings.qwen_model_name,
            api_key=settings.dashscope_api_key,
            temperature=0.7
        )

        # 发送测试消息
        response = model.invoke([
            HumanMessage(content="你好，请用一句话介绍你自己。")
        ])

        print(f"连接成功！模型回复：\n{response.content}")

    except Exception as e:
        print(f"连接失败：{e}")
        raise


if __name__ == "__main__":
    test_llm_connection()
