"""FastAPI 应用初始化和生命周期管理。"""

import asyncio
import logging
from contextlib import asynccontextmanager

import asyncpg
from fastapi import FastAPI
from fastapi.responses import RedirectResponse

logger = logging.getLogger(__name__)

from app.agents.agent import Agent
from app.api.chat import DEFAULT_SESSION_ID
from app.api.chat import router as chat_router
from app.config.settings import get_settings
from app.llm.client import LLMClient
from app.memory.long_term import LongTermMemory, get_collection
from app.memory.short_term import ShortTermMemory, init_short_term_schema
from app.tools import build_default_tools


@asynccontextmanager
async def lifespan(app: FastAPI):
    """在应用启动和关闭时做初始化和清理工作。"""
    # 启动时初始化各种组件
    settings = get_settings()
    
    # 创建 LLM 客户端
    llm_client = LLMClient()
    
    # 初始化向量数据库（用于长期记忆）
    chroma_collection = get_collection(settings.chroma_persist_dir)
    long_term_memory = LongTermMemory(chroma_collection)
    
    # 构建所有可用的工具
    tools = build_default_tools(long_term_memory)
    
    # 创建 Agent 实例，作为应用的全局状态
    app.state.agent = Agent(llm_client, tools)

    # 初始化 PostgreSQL 连接池（用于短期记忆），带重试以应对 Docker DNS 延迟
    pg_pool = None
    for attempt in range(5):
        try:
            pg_pool = await asyncpg.create_pool(settings.database_url)
            break
        except OSError:
            if attempt == 4:
                raise
            logger.warning("PostgreSQL 连接失败，%d 秒后重试...", 2 ** attempt)
            await asyncio.sleep(2 ** attempt)
    
    # 创建必要的数据库表
    await init_short_term_schema(pg_pool)
    
    # 保存到应用状态供后续使用
    app.state.pg_pool = pg_pool
    app.state.short_term_memory = ShortTermMemory(pg_pool, DEFAULT_SESSION_ID)

    # 这里 yield，然后启动应用
    try:
        yield
    finally:
        # 应用关闭时，清理数据库连接
        await pg_pool.close()


def create_app():
    """创建并配置 FastAPI 应用。"""
    app = FastAPI(title="Multi-Step AI Agent Service", lifespan=lifespan)
    
    # 注册 API 路由（所有 /api 开头的请求会由 chat_router 处理）
    app.include_router(chat_router, prefix="/api")

    @app.get("/", include_in_schema=False)
    async def root():
        return RedirectResponse(url="/docs")

    return app


# 这是应用的入口
app = create_app()
