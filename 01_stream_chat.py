import os
from dotenv import load_dotenv
from openai import OpenAI

# 1. 从当前目录的 .env 文件加载环境变量到内存
# 这样代码里永远不会出现明文密钥，防止提交到 GitHub 时泄漏
load_dotenv()

# 2. 初始化 OpenAI 兼容客户端
# 目前 DeepSeek、通义千问、OpenAI 等主流模型都遵循这套统一协议，换模型只需改 .env
client = OpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
)
MODEL_NAME = os.getenv("MODEL_NAME", "deepseek-chat")

# 3. 维护“对话记忆”的核心数据结构
# 【核心原理】大模型本身是无状态（Stateless）的，根本记不住上一轮说过什么。
# 所谓的“多轮记忆”，本质是我们的程序把历史记录全塞进这个列表，每轮打包重新发给它。
messages = [
    {
        "role": "system",
        "content": "你是一名简洁、硬核的 AI 工程导师，回答尽量直击重点。",
    }
]

print(f"已连接模型：{MODEL_NAME}（输入 quit 或 exit 退出对话）")

# 4. 用死循环维持终端持续交互
while True:
    user_input = input("\n你: ").strip()

    if not user_input:
        continue
    if user_input.lower() in {"quit", "exit"}:
        print("对话结束。")
        break

    # 把用户的新提问追加到历史列表末尾
    messages.append({"role": "user", "content": user_input})

    print("AI: ", end="", flush=True)

    # 用于把流式返回的碎片重新拼接成完整回复，方便一会儿存入记忆
    full_reply = ""

    # 5. 发起流式请求（stream=True）
    # 如果不开 stream，程序会一直卡住，直到模型把几百字全部生成完才一次性返回
    stream = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=1,  # 随机度：0.0 最严谨稳定，越高越发散（Day 2 实验就改这里）
        stream=True,
    )

    # 6. 像接自来水一样，逐块（chunk）读取模型吐出来的文字碎片
    for chunk in stream:
        # 兼容性保护：部分模型商在流结束时会发一个只包含 Token 统计的空 choices 包
        if not chunk.choices:
            continue

        # delta 代表“这一瞬间新增的增量内容”，而不是全文
        piece = chunk.choices[0].delta.content

        # 第一个数据包有时只含角色信息，content 为 None，需要过滤掉
        if piece:
            # end="" 取消默认换行；flush=True 强制立刻刷新屏幕缓冲区，实现打字机效果
            print(piece, end="", flush=True)
            full_reply += piece

    print()  # 这一轮打印完毕，手动换个行

    # 7. 【关键闭环】把模型刚说完的完整回答也追加进 messages
    # 如果漏掉这一行，下一轮模型就会完全失忆，不知道自己刚才回答过什么
    messages.append({"role": "assistant", "content": full_reply})
    print(f"[当前记忆条数: {len(messages)}]")
