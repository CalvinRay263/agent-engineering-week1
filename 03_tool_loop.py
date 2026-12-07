import json
import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
)
MODEL_NAME = os.getenv("MODEL_NAME", "deepseek-chat")

# 锁定允许 AI 访问的沙盒目录，防止路径穿越读到系统敏感文件
NOTES_DIR = Path("./test_notes").resolve()


def init_sample_notes() -> None:
    """如果本地还没有 test_notes 目录，自动创建两篇测试笔记，保证脚本开箱即用。"""
    if NOTES_DIR.exists():
        return
    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    (NOTES_DIR / "ai_plan.md").write_text(
        "# 第1周AI工程计划\n核心目标：打通流式对话、结构化输出、Function Calling 与本地 MCP Server。\n原则：不碰重型框架，逐行看懂底层原理。",
        encoding="utf-8",
    )
    (NOTES_DIR / "reading_notes.md").write_text(
        "# 读书笔记\n陀思妥耶夫斯基擅长在短对话中展开四层心智博弈与自尊防御机制。",
        encoding="utf-8",
    )


# ========================
# 第一部分：定义真实干活的本地 Python 函数（对应图中步骤 3）
# ========================

def list_md_files() -> str:
    """列出沙盒目录下所有的 Markdown 文件名。"""
    files = [p.name for p in sorted(NOTES_DIR.glob("*.md"))]
    # 工具返回给大模型的内容最终必须是字符串，这里转成 JSON 字符串最清晰
    return json.dumps(files, ensure_ascii=False)


def read_md_file(filename: str) -> str:
    """读取指定 Markdown 文件的内容，并带路径安全校验。"""
    target_path = (NOTES_DIR / filename).resolve()

    # 【安全红线】校验最终解析出的绝对路径是否仍在 NOTES_DIR 内部
    # 防止模型传入 "../.env" 这类参数把你的 API 密钥偷读出来
    if not target_path.is_relative_to(NOTES_DIR):
        return "错误：无权访问 test_notes 目录之外的文件。"
    if not target_path.exists():
        return f"错误：找不到文件 {filename}。"

    return target_path.read_text(encoding="utf-8")


# 工具路由表：把大模型吐出来的“函数名字符串”映射到真正的 Python 函数对象
TOOL_REGISTRY = {
    "list_md_files": list_md_files,
    "read_md_file": read_md_file,
}


# ========================
# 第二部分：写给大模型看的“工具说明书”（对应图中步骤 1 的 Tool Definitions）
# ========================
# 模型看不到你上面的 Python 源码，它完全靠这里的 name 和 description 决定何时调用
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_md_files",
            "description": "列出本地 test_notes 笔记目录中所有的 Markdown 文件名。"
                            "注意：仅在用户明确要求查看或检索本地笔记时调用；普通常识或闲聊问题严禁调用此工具。",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_md_file",
            "description": "根据文件名读取 test_notes 目录中某篇 Markdown 笔记的完整内容。"
                            "注意：仅在用户明确要求查看或检索本地笔记时调用；普通常识或闲聊问题严禁调用此工具。",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "要读取的文件名，例如 ai_plan.md",
                    }
                },
                "required": ["filename"],
            },
        },
    },
]


# ========================
# 第三部分：零框架 Agent 核心执行循环（串联图中步骤 1 -> 5）
# ========================

def run_agent(user_query: str, max_steps: int = 5) -> None:
    messages = [
        {
            "role": "system",
            "content": (
                "你是一个通用智能助手，同时具备查阅用户本地 test_notes 笔记的能力。\n"
             "工具使用原则：\n"
             "1. 仅当用户明确提到“笔记”、“文件”、“test_notes”或询问其个人计划/记录时，才调用工具。\n"
             "2. 对于常识问答、技术概念、闲聊等与本地文件无关的问题，直接用你的通用知识回答，严禁调用任何工具。"
            ),
        },
        {"role": "user", "content": user_query},
    ]

    print(f"用户提问：{user_query}\n")

    # 【安全阀】用 max_steps 限制最大循环轮数，防止模型抽风陷入死循环刷光余额
    for step in range(1, max_steps + 1):
        print(f"--- [第 {step} 轮请求模型] ---")

        # 对应图中步骤 1（及后续的步骤 4）：把完整历史消息 + 工具说明书一起发给模型
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",  # 让模型自主决定“直接回答”还是“调用工具”
        )

        assistant_msg = response.choices[0].message

        # 判断出口：如果模型没有发出 tool_calls，说明信息已够，进入图中步骤 5（Final Response）
        if not assistant_msg.tool_calls:
            print(f"\n[最终回答]\n{assistant_msg.content}")
            return

        # 【极易踩坑点】如果模型决定调用工具，必须先把模型发出的“工具调用指令本身”存进 messages！
        # 这里手动组装干净字典，避免部分兼容 OpenAI 的国产模型接口因多余空字段报 400 错误
        messages.append(
            {
                "role": "assistant",
                "content": assistant_msg.content or "",
                "tool_calls": [tc.model_dump() for tc in assistant_msg.tool_calls],
            }
        )

        # 对应图中步骤 2 & 3：遍历模型发来的每一条工具调用指令（模型有时会一次并行调用多个工具）
        for tc in assistant_msg.tool_calls:
            func_name = tc.function.name
            raw_args = tc.function.arguments or "{}"
            print(f"-> 模型决定调用工具: {func_name} | 参数: {raw_args}")

            # 容错：解析模型吐出的 JSON 参数字符串
            try:
                func_args = json.loads(raw_args)
            except json.JSONDecodeError as e:
                tool_result = f"参数 JSON 解析失败：{e}"
            else:
                func = TOOL_REGISTRY.get(func_name)
                if not func:
                    tool_result = f"错误：未注册的工具 {func_name}"
                else:
                    try:
                        # 【Python 语法关键】**func_args 会把字典 {"filename": "ai_plan.md"}
                        # 自动解包为关键字参数 read_md_file(filename="ai_plan.md")
                        tool_result = func(**func_args)
                    except Exception as e:
                        # 不要让工具报错直接崩掉整个程序，把报错当结果告诉模型，让它自己纠错
                        tool_result = f"工具执行出错：{e}"

            print(f"<- 本地执行返回: {tool_result}")

            # 对应图中步骤 4：把本地执行结果包装成 role="tool" 追加进历史
            # 【核心概念】tool_call_id 相当于快递单号，必须与 tc.id 严格一致，
            # 这样下一轮模型才知道这条结果对应的是哪一次工具请求
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": str(tool_result),
                }
            )

    print(f"\n[熔断退出] 已达到最大步数限制 ({max_steps})，强制终止循环。")


if __name__ == "__main__":
    init_sample_notes()
    # 这个复合指令会强迫模型完成“先列目录 -> 再读文件 -> 最后总结”的两步连续调用
    run_agent("请向我这个没学过高等数学的人详细讲讲什么是递归")