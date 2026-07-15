"""
配置管理模块
"""
import os
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 项目根目录


class Settings(BaseSettings):
    """应用配置"""

    # ============== 应用基础配置 ==============
    app_env: str = Field(default="development", alias="APP_ENV")           # 运行环境: development/production/test
    app_host: str = Field(default="0.0.0.0", alias="APP_HOST")             # 服务监听地址, 0.0.0.0 表示接受所有连接
    app_port: int = Field(default=8000, alias="APP_PORT")                  # 服务监听端口
    debug: bool = Field(default=False, alias="DEBUG")                      # 调试模式开关, 开启后显示详细日志

    # ============== LLM 配置 ==============
    dashscope_api_key: str = Field(alias="DASHSCOPE_API_KEY")              # 阿里云 DashScope API 密钥
    qwen_model_name: str = Field(default="deepseek-v4-flash", alias="QWEN_MODEL_NAME")  # 千问模型名称: deepseek-v4-flash
    qwen_base_url: str = Field(                                             # 千问 API 地址
        default="https://dashscope.aliyuncs.com/compatible-mode/v1",
        alias="QWEN_BASE_URL"
    )
    qwen_temperature: float = 0.7                                           # 生成温度, 0-1 之间, 越高越随机
    qwen_max_tokens: int = 8000                                             # 单次回复最大 token 数

    # ============== LangSmith 配置 ==============
    langsmith_api_key: str = Field(alias="LANGSMITH_API_KEY")              # LangSmith API 密钥, 用于链路追踪
    langsmith_project: str = Field(default="travel-planner-dev", alias="LANGSMITH_PROJECT")  # LangSmith 项目名称
    langsmith_tracing: bool = Field(default=True, alias="LANGSMITH_TRACING")  # 是否开启链路追踪
    langsmith_endpoint: str = Field(                                         # LangSmith API 地址
        default="https://api.smith.langchain.com",
        alias="LANGSMITH_ENDPOINT"
    )

    # ============== 数据库配置 ==============
    postgres_host: str = Field(default="localhost", alias="POSTGRES_HOST") # PostgreSQL 主机地址
    postgres_port: int = Field(default=5432, alias="POSTGRES_PORT")        # PostgreSQL 端口
    postgres_user: str = Field(default="langchain", alias="POSTGRES_USER") # PostgreSQL 用户名
    postgres_password: str = Field(default="langchain123", alias="POSTGRES_PASSWORD")  # PostgreSQL 密码
    postgres_db: str = Field(default="langchain_memory", alias="POSTGRES_DB")  # PostgreSQL 数据库名

    # ============== Redis 配置 ==============
    redis_host: str = Field(default="localhost", alias="REDIS_HOST")       # Redis 主机地址
    redis_port: int = Field(default=6379, alias="REDIS_PORT")              # Redis 端口
    redis_db: int = Field(default=0, alias="REDIS_DB")                     # Redis 数据库编号 (0-15)
    redis_password: str = Field(default="", alias="REDIS_PASSWORD")        # Redis 密码, 空表示无密码

    # ============== MCP 服务配置 ==============
    amap_api_key: str = Field(default="", alias="AMAP_API_KEY")            # 高德地图 API 密钥, 用于天气和地图查询
    tavily_api_key: str = Field(default="", alias="TAVILY_API_KEY")        # Tavily 搜索 API 密钥, 用于网络搜索
    variflight_api_key: str = Field(default="", alias="VARIFLIGHT_API_KEY")  # 飞常准航班 API 密钥, 用于航班查询
    aigohotel_mcp_api: str = Field(default="", alias="AIGOHOTEL_MCP_API")  # AIGOHOTEL 酒店 API 密钥, 用于酒店查询

    model_config = SettingsConfigDict(
        env_file=os.path.join(BASE_DIR, ".env"),     # 自动拼接路径，不管代码在哪运行都能找到
        env_file_encoding="utf-8",                   # .env 文件编码
        case_sensitive=False,                        # 环境变量名不区分大小写
        extra="ignore"                               # 忽略 .env 中多余的字段，防止报错
    )

    @property
    def database_url(self) -> str:
        """生成 PostgreSQL 连接字符串"""
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def redis_url(self) -> str:
        """生成 Redis 连接字符串"""
        if self.redis_password:
            return f"redis://:{self.redis_password}@{self.redis_host}:{self.redis_port}/{self.redis_db}"
        return f"redis://{self.redis_host}:{self.redis_port}/{self.redis_db}"


@lru_cache
def get_settings() -> Settings:
    """获取配置单例（缓存）"""
    return Settings()


# 全局配置对象
settings = get_settings()

# 测试
if __name__ == '__main__':
    print(f"App: {settings.app_host}:{settings.app_port} (env={settings.app_env}, debug={settings.debug})")
    print(f"Database URL: {settings.database_url}")
    print(f"Redis URL: {settings.redis_url}")
    print(f"Qwen: model={settings.qwen_model_name}, temp={settings.qwen_temperature}, max_tokens={settings.qwen_max_tokens}")
    print(f"LangSmith: project={settings.langsmith_project}, tracing={settings.langsmith_tracing}")
