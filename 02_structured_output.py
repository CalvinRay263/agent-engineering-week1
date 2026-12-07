import json
import os
import re
import time
from typing import Literal

from dotenv import load_dotenv
from openai import APIConnectionError, APITimeoutError, OpenAI, RateLimitError
from pydantic import BaseModel, Field, ValidationError

# 1. 加载 .env 里的密钥与模型配置
load_dotenv()

client = OpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
)
MODEL_NAME = os.getenv("MODEL_NAME", "deepseek-chat")


# ========================
# 第一部分：用 Pydantic 打造“数据模具”（数据契约）
# ========================
# 只要数据通过了这个类的校验，下游代码就可以 100% 放心用 plan.steps[0] 取值，
# 绝不会出现 KeyError（缺字段）或 TypeError（把文字当数字算）
class TaskPlan(BaseModel):
    intent: str = Field(
        ...,
        min_length=2,
        description="用一句话精准概括用户的核心目标",
    )
    # Literal 把取值死锁在枚举范围内，模型输出 "非常高" 或 "Urgent" 都会被当场拦截
    priority: Literal["高", "中", "低"] = Field(
        ...,
        description="任务优先级，只能从 高、中、低 中选一个",
    )
    # 强制规定必须拆成 2 到 5 步，防止模型偷懒只吐出一句话或者啰嗦十几条
    steps: list[str] = Field(
        ...,
        min_length=2,
        max_length=5,
        description="拆解后的具体可执行步骤列表（2到5步）",
    )
    # ge = greater or equal (>=), le = less or equal (<=)，锁死数值区间
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="模型对本次任务拆解准确度的自评置信度，范围 0.0 到 1.0",
    )


# ========================
# 第二部分：清洗脏文本（对应图中的“抠出 JSON”）
# ========================
def extract_json_text(raw_text: str) -> str:
    """剥离模型偶尔夹带的 ```json 围栏或前后解释文字，只留下最外层 JSON。"""
    text = raw_text.strip()

    # 优先匹配 Markdown 代码块里的内容
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if fenced:
        text = fenced.group(1).strip()

    # 兜底策略：直接定位第一个 '{' 和最后一个 '}'，截掉前后所有废话
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]

    return text


# ========================
# 第三部分：带“网络容错 + 校验自愈”的解析主循环
# ========================
def parse_task_with_retry(
    user_text: str,
    max_retries: int = 3,
    timeout_seconds: float = 15.0,
    simulate_bad_first_reply: bool = True,
) -> TaskPlan | None:
    """
    把一段杂乱的自然语言稳定转化为 TaskPlan 对象。
    参数 simulate_bad_first_reply 用于反黑盒实验：设为 True 会强行在第 1 轮注入一条错误 JSON，
    让你亲眼看到 Pydantic 抓错并指挥大模型自我修复的全过程。
    """
    # 【高阶技巧】直接让 Pydantic 自动生成标准 JSON Schema 说明书，
    # 以后你改了 TaskPlan 的字段，提示词会自动同步，不用手动维护两份定义
    schema_json = json.dumps(
        TaskPlan.model_json_schema(),
        ensure_ascii=False,
        indent=2,
    )

    messages = [
        {
            "role": "system",
            "content": (
                "你是一个严谨的任务拆解引擎。请从用户的杂乱描述中提取结构化执行计划。\n"
                "你必须严格遵守以下 JSON Schema，只输出合法的 JSON 对象，不要包含任何解释文字：\n"
                f"{schema_json}"
            ),
        },
        {"role": "user", "content": user_text},
    ]

    for attempt in range(1, max_retries + 1):
        print(f"\n--- [第 {attempt}/{max_retries} 次尝试] ---")

        # -------------------------------------------------
        # 阶段 A：发起网络请求（专门捕获网络与限流异常）
        # -------------------------------------------------
        if simulate_bad_first_reply and attempt == 1:
            # 故意构造一份“格式合法但规则全错”的脏数据：
            # 1) priority 不在枚举里  2) steps 少于 2 步  3) confidence 超出 1.0
            raw_content = json.dumps(
                {
                    "intent": "准备AI实习",
                    "priority": "超级紧急",
                    "steps": ["直接海投"],
                    "confidence": 1.8,
                },
                ensure_ascii=False,
            )
            print(f"[故障注入] 模拟模型第 1 轮吐出违规 JSON:\n{raw_content}")
        else:
            try:
                response = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=messages,
                    temperature=0.2,  # 结构化提取需要低随机度，保证稳定
                    timeout=timeout_seconds,  # 必须设超时，防止网络卡死程序永远挂起
                    # 开启 JSON 模式（DeepSeek、通义千问、OpenAI 均兼容）
                    response_format={"type": "json_object"},
                )
                raw_content = response.choices[0].message.content or ""
            except (APITimeoutError, APIConnectionError, RateLimitError) as net_err:
                # 属于“可恢复的临时故障”：采用指数退避（等 2 秒、4 秒...）再重试
                wait_sec = 2**attempt
                print(f"[网络/限流异常] {type(net_err).__name__}: {net_err}")
                if attempt < max_retries:
                    print(f"等待 {wait_sec} 秒后自动重试...")
                    time.sleep(wait_sec)
                    continue
                print("[熔断退出] 多次网络重试仍失败，放弃本次请求。")
                return None
            except Exception as fatal_err:
                # 属于“不可恢复故障”（例如 API Key 填错报 401、余额不足报 402）
                # 这种错误重试一百次也没用，必须立刻止损退出
                print(f"[致命接口异常] {type(fatal_err).__name__}: {fatal_err}")
                return None

        # -------------------------------------------------
        # 阶段 B：抠出 JSON 并交给 Pydantic 严格安检
        # -------------------------------------------------
        clean_json = extract_json_text(raw_content)

        try:
            # model_validate_json 一步完成“JSON 语法解析 + 字段类型/范围校验 + 实例化对象”
            plan = TaskPlan.model_validate_json(clean_json)
            print("[校验通过] 成功获得类型安全的 TaskPlan 对象！")
            return plan

        except ValidationError as val_err:
            # 【核心自愈机制】不直接崩溃，而是把模型错在哪原封不动贴回对话历史，让它改卷子
            print(f"[Pydantic 校验拦截] 捕获到结构/约束错误：\n{val_err}")

            if attempt < max_retries:
                # 必须先把模型刚才犯错的回复放进上下文，模型才知道自己在改什么
                messages.append({"role": "assistant", "content": raw_content})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "你上一次输出的 JSON 未通过严格校验，具体错误如下：\n"
                            f"{val_err}\n"
                            "请逐条对照错误修正，重新输出完全符合 JSON Schema 的合法 JSON 对象。"
                        ),
                    }
                )
                print("已将报错信息回传给模型，准备发起自愈重试...")
            else:
                print("[熔断退出] 已达最大重试次数，仍未产出合规 JSON。")
                return None

    return None


if __name__ == "__main__":
    messy_input = (
        "哎呀我这周真的太乱了，既要把毕业论文开题框架理出来，"
        "又得抓紧把本地 MCP Server 写完推上 GitHub，下周一还想开始投两家 AI 创业公司实习，"
        "帮我理个头绪，感觉这事挺紧迫的。"
    )

    print("=== 实验 1：正常解析杂乱自然语言 ===")
    result = parse_task_with_retry(messy_input)
    if result:
        # 体验真正的“类型安全”：可以直接像普通对象一样点出属性和切片索引
        print(f"核心意图：{result.intent}")
        print(f"优先级  ：{result.priority}")
        print(f"置信度  ：{result.confidence:.2f}")
        print(f"第一步  ：{result.steps[0]}")
        print(f"完整步骤：{result.steps}")

    print("\n=== 实验 2：故障注入，亲眼见证自愈重试闭环 ===")
    healed = parse_task_with_retry(messy_input, simulate_bad_first_reply=True)
    if healed:
        print(f"自愈后结果 -> 优先级：{healed.priority} | 步数：{len(healed.steps)} | 置信度：{healed.confidence}")