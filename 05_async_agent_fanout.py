import asyncio
import os
import time

from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

API_KEY = os.getenv("API_KEY")
BASE_URL = os.getenv("BASE_URL")
MODEL_NAME = os.getenv("MODEL_NAME", "deepseek-chat")


# 1. 带 async 关键字的函数叫“协程函数（Coroutine）”
# 调用它时不会立刻执行代码，而是返回一个待调度的协程对象，必须配合 await 或 asyncio.gather 才会运行
async def ask_subtask(
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    topic: str,
) -> dict[str, str | float]:
    """
    单个异步子任务：向大模型发起一次独立调研请求。
    参数 semaphore（信号量）是并发闸门，用来限制“同一时刻最多放行几个请求”。
    """
    start = time.perf_counter()

    # 【生产级细节】如果不加信号量，Week 2 跑 50 条 Evals 时瞬间同时发 50 个请求，
    # 极易触发大模型厂商的 429 RateLimitError 限流报错。
    # async with semaphore 表示“先领一张通行证，没空位就在门口异步排队，用完自动归还”
    async with semaphore:
        print(f"  [开始] 发出请求：{topic}")

        # 【核心机制】await 代表“我这里要等网络 I/O，先交出 CPU 控制权”，
        # 事件循环（Event Loop）会立刻切去启动下一个等待中的子任务，对应图右侧的异步模式
        response = await client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": ""},
                {"role": "user", "content": f"解释 AI 工程概念：{topic}，不超过 50 字。"},
            ],
            temperature=0.2,
            timeout=20.0,
        )

        elapsed = round(time.perf_counter() - start, 2)
        answer = (response.choices[0].message.content or "").strip()
        print(f"  [完成] 收到回复：{topic}（单次耗时 {elapsed}s）")
        return {"topic": topic, "answer": answer, "elapsed": elapsed}


async def main() -> None:
    topics = [
        "RAG 混合检索中的重排（Rerank）",
        "AI Agent 的上下文工程（Context Engineering）",
        "HTTP SSE 流式推送协议",
    ]

    # 【必须用异步客户端】如果这里误用了 Week 1 的同步 OpenAI()，
    # 它会锁死整个事件循环，async/await 就会退化成伪异步串行
    # async with 确保所有请求结束后自动关闭底层 HTTP 连接池，防止资源泄漏
    async with AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL) as client:
        # 限制最大并发数为 3（实际跑大批量评测时通常设为 5~10）
        semaphore = asyncio.Semaphore(3)

        # -------------------------------------------------
        # 对照实验 A：串行执行（逐个 await，等价于同步阻塞）
        # -------------------------------------------------
        print("=== 实验 A：串行逐个执行 ===")
        t0 = time.perf_counter()
        for topic in topics:
            await ask_subtask(client, semaphore, topic)
        seq_time = time.perf_counter() - t0
        print(f"-> 串行总耗时：{seq_time:.2f} 秒\n")

        # -------------------------------------------------
        # 对照实验 B：真正并发执行（asyncio.gather 同时起跑）
        # -------------------------------------------------
        print("=== 实验 B：asyncio.gather 并发执行 ===")
        t1 = time.perf_counter()

        # 把 3 个协程对象打包丢给 gather，事件循环会同时把 3 个请求全部发出去
        # 【关键容错参数】return_exceptions=True 表示：
        # 即使其中 1 个任务超时报错，也把异常当作结果返回，绝不连累另外 2 个正常任务崩溃
        tasks = [ask_subtask(client, semaphore, t) for t in topics]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        conc_time = time.perf_counter() - t1
        print(f"-> 并发总耗时：{conc_time:.2f} 秒（提速 {seq_time / conc_time:.1f} 倍）\n")

        # 统一清点结果：分别处理成功字典与异常对象
        for item in results:
            if isinstance(item, Exception):
                print(f"[任务失败] 捕获异常：{type(item).__name__}: {item}")
            else:
                print(f"[结果] {item['topic']} -> {item['answer']}")


if __name__ == "__main__":
    # asyncio.run() 负责在程序入口创建事件循环，运行 main() 协程，结束后清理现场
    asyncio.run(main())