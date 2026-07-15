"""
FastAPI 应用入口
集成 Checkpointer 和 Store 的生命周期管理
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.config import settings
from app.utils.logger import app_logger
from app.core.checkpointer import checkpointer_lifespan
from app.core.store import store_lifespan


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""

    app_logger.info("🚀 启动应用...")

    # 初始化 Checkpointer
    async with checkpointer_lifespan():
        app_logger.info("✅ Checkpointer 已就绪")

        # 初始化 Store
        async with store_lifespan():
            app_logger.info("✅ Store 已就绪")

            # 应用运行期间
            yield

    app_logger.info("关闭应用...")


# 创建 FastAPI 应用
app = FastAPI(
    title="LangGraph 旅行规划系统",
    description="企业级多 Agent 旅行规划服务",
    version="1.0.0",
    lifespan=lifespan
)

# CORS 配置（允许前端跨域）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应指定具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    """健康检查"""
    return {
        "status": "healthy",
        "service": "LangGraph Travel Planner",
        "version": "1.0.0"
    }


@app.get("/api/health")
async def health_check():
    """详细健康检查"""
    from app.core.checkpointer import get_checkpointer
    from app.core.store import get_store

    try:
        # 检查 Checkpointer
        checkpointer = await get_checkpointer()

        # 检查 Store
        store = await get_store()

        return {
            "status": "healthy",
            "components": {
                "checkpointer": "ready",
                "store": "ready",
                "llm": "configured"
            }
        }
    except Exception as e:
        app_logger.error(f"健康检查失败: {e}")
        return {
            "status": "unhealthy",
            "error": str(e)
        }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.debug
    )
