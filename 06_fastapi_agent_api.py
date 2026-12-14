import json
import os
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from openai import APITimeoutError, AsyncOpenAI
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

MODEL_NAME = os.getenv("MODEL_NAME", "deepseek-chat")


# ========================
# 第一部分：用 lifespan 管理全局连接池生命周期
# ========================
# 【为什么不在每个接口函数里每次 new 一个 AsyncOpenAI？】
# 每次新建客户端都要重新做 TCP 握手和 TLS 加密协商，既慢又浪费内存。
# 用 lifespan 在“服务启动时建好唯一客户端、服务关闭时优雅释放”，是工业界标准写法。
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    # --- 服务启动前执行 ---
    app.state.llm_client = AsyncOpenAI(
        api_key=os.getenv("API_KEY"),
        base_url=os.getenv("BASE_URL"),
    )
    yield  # yield 之前是启动逻辑；服务运行期间停在这里；按 Ctrl+C 退出时继续往下走
    # --- 服务关闭前执行 ---
    await app.state.llm_client.close()


# 创建 FastAPI 应用实例，挂载生命周期钩子和文档元信息
app = FastAPI(
    title="Agent Backend Bridge API",
    description="将大模型结构化提取与流式对话封装为标准异步 HTTP 接口",
    version="0.1.0",
    lifespan=lifespan,
)


# ========================
# 第二部分：用 Pydantic 定义接口的“进门安检”和“出门契约”
# ========================
# FastAPI 和 Pydantic 是原生绝配：只要把请求参数类型标成下面这个类，
# FastAPI 会自动解析 JSON 请求体；如果字段缺失或长度不合规，
# 甚至不需要进你的业务代码，框架直接挡在门外返回 HTTP 422 错误。
class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=5, max_length=2000, description="待分析的原始需求文本")
    temperature: float = Field(default=0.2, ge=0.0, le=1.5, description="模型采样温度")


class AnalyzeResponse(BaseModel):
    intent: str = Field(..., description="一句话核心意图")
    category: Literal["技术问题", "业务需求", "闲聊"] = Field(..., description="意图分类")
    action_items: list[str] = Field(..., min_length=1, max_length=5, description="建议执行动作")


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000, description="用户提问内容")


# ========================
# 第三部分：Day 2 核心 —— 常规 JSON 异步接口
# ========================
@app.get("/health")
async def health_check() -> dict[str, str]:
    """健康检查接口：云平台或 Docker 部署后用来探测服务是否存活。"""
    return {"status": "ok", "model": MODEL_NAME}


# response_model=AnalyzeResponse 会强制校验并过滤接口返回值，保证前端拿到的数据结构绝对稳定
@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze_text(req: AnalyzeRequest) -> AnalyzeResponse:
    """接收杂乱文本，异步调用大模型返回严格符合 Pydantic 契约的结构化 JSON。"""
    client: AsyncOpenAI = app.state.llm_client
    schema_str = json.dumps(AnalyzeResponse.model_json_schema(), ensure_ascii=False)

    try:
        # 提示：真实项目中可以把 Day 3 写的“校验失败自愈重试循环”改成 async 版本插在这里
        completion = await client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "你是精准的意图分析器。请严格按以下 JSON Schema 只输出合法 JSON：\n"
                        f"{schema_str}"
                    ),
                },
                {"role": "user", "content": req.text},
            ],
            temperature=req.temperature,
            timeout=20.0,
            response_format={"type": "json_object"},
        )
        raw_content = completion.choices[0].message.content or "{}"
        return AnalyzeResponse.model_validate_json(raw_content)

    except APITimeoutError:
        # 把上游超时翻译成标准 HTTP 504（Gateway Timeout），让前端知道可以稍后重试
        raise HTTPException(status_code=504, detail="上游大模型响应超时，请稍后重试。")
    except ValidationError as e:
        # 模型吐出的 JSON 没过 Pydantic 安检，返回 502（Bad Gateway：上游返回无效响应）
        raise HTTPException(status_code=502, detail=f"模型输出结构校验失败：{e.errors()}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"服务内部异常：{e}")


# ========================
# 第四部分：Day 3 核心 —— AI 必备的 SSE 流式推送接口
# ========================
@app.post("/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    """
    使用 SSE（Server-Sent Events）协议把大模型的流式输出实时推给客户端。
    前端网页、移动端或另一个 Agent 都能一边收包一边渲染打字机效果。
    """
    client: AsyncOpenAI = app.state.llm_client

    # 定义一个“异步生成器（Async Generator）”：
    # 普通函数用 return 一次性交卷；带 yield 的函数像水龙头一样，每生成一小块就往外吐一小块
    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            stream = await client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": "你是一名简洁的 AI 工程助手。"},
                    {"role": "user", "content": req.prompt},
                ],
                stream=True,
                timeout=30.0,
            )

            # 注意这里是 async for（异步迭代网络流），每来一个数据包就立刻 yield 推出去
            async for chunk in stream:
                if not chunk.choices:
                    continue
                piece = chunk.choices[0].delta.content
                if piece:
                    # 【SSE 协议铁律】每条消息必须以 "data: " 开头，以两个换行符 "\n\n" 结尾。
                    # 把 piece 包装成 JSON 再发，可以防止模型输出里的换行符破坏 SSE 帧边界。
                    payload = json.dumps({"delta": piece}, ensure_ascii=False)
                    yield f"data: {payload}\n\n"

            # 行业约定：流全部吐完后发一个 [DONE] 结束标志，通知前端停止转圈
            yield "data: [DONE]\n\n"

        except Exception as e:
            # 一旦流已经开始吐字，HTTP 状态码（200）已经发出没法改了，
            # 所以中途出错必须通过一条特殊的 error 事件包通知客户端
            err_payload = json.dumps({"error": str(e)}, ensure_ascii=False)
            yield f"data: {err_payload}\n\n"

    # StreamingResponse 接管异步生成器，media_type 必须设为 text/event-stream
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",  # 禁止代理或浏览器缓存流数据
            "Connection": "keep-alive",
        },
    )