import json
import logging
import sys
import io
from datetime import datetime
from pathlib import Path

# 【版本兼容处理】2026 年安装的 mcp[cli] 默认为 v2.x，核心类名为 MCPServer；
# 如果环境是旧版 v1.x，则自动回退到 FastMCP，两者的装饰器用法完全一致
try:
    from mcp.server import MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer


if sys.platform == "win32":
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")


# ========================
# 第一部分：日志红线与沙盒路径锚定
# ========================

# 【致命红线】本地 MCP 默认走 stdio（标准输入/输出）通道传输 JSON-RPC 协议报文。
# 严禁在服务端代码里随便写 print()！一旦 print 把普通文字吐进 stdout，
# 就会直接污染协议通道导致宿主客户端解析崩溃。所有调试日志必须输出到 stderr。
logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="[MCP-Server] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

# 【工程细节】为什么不用 Day 4 的 Path("./test_notes")？
# 因为当外部宿主（如 Cursor、桌面客户端或 MCP Inspector）拉起这个脚本时，
# 它的“当前工作目录”往往不是你的项目文件夹！
# 用 __file__ 锚定“当前脚本文件所在的绝对目录”，才能确保不管从哪启动都找得到笔记。
# 此处是用__file__先锚定当前脚本文件所在的目录，然后在该目录下创建创建NOTES_DIR文件夹
BASE_DIR = Path(__file__).resolve().parent
NOTES_DIR = (BASE_DIR / "test_notes").resolve()
NOTES_DIR.mkdir(parents=True, exist_ok=True)


def _resolve_safe_path(relative_path: str, must_be_markdown: bool = False) -> Path:
    """
    核心路径安全校验守卫（供所有 Tool 和 Resource 共用）：
    1. 阻止绝对路径与 '../' 路径穿越攻击（防止模型偷读或篡改 .env 密钥）
    2. 按需强制限制只能读写 .md 文件（防止模型往项目里写入恶意 .py 脚本）
    """
    # 此函数有安全分层防御设计，作用是（1）通用的路径安全守卫，防止读写位置越界（2）在特定场景下叠加业务类型约束
    # 1.先检验是否有输入路径参数，这一步是快速失败的输入验证，只能拦截空字符串，避免无意义的文件系统操作
    # 2.如果有的话把相对路径拼接到NOTES_DIR目录下。这一步已经可以防止用户一开始输入绝对路径，当/右侧是绝对路径时，运算符会直接抛弃左侧，返回右侧的绝对路径。而resolve()将路径标准化为绝对路径。
    # 3.用.is_relative_to()再次检验最终绝对路径是否处于NOTES_DIR内部，防的是读写位置越界
    # 4.must_be_markdown的默认值为False意味着“仅执行基础沙盒隔离”。当某个 Tool调用此函数时，传入 must_be_markdown=True，可以拦截其他后缀，业务语义是只允许Markdown文件。
    # 这种 flag + 条件判断 的模式，本质上是将一个通用安全中间件和一个业务验证器合并在了一起


    cleaned = relative_path.strip()
    if not cleaned:
        raise ValueError("路径参数不能为空。")

    # 将用户/模型传入的相对路径拼接到沙盒目录下，并由 resolve() 消解掉所有 '..'
    target = (NOTES_DIR / cleaned).resolve()

    # 校验最终绝对路径是否依然严格处于 NOTES_DIR 内部
    if not target.is_relative_to(NOTES_DIR):
        logger.warning("拦截到越权路径访问尝试: %s", relative_path)
        raise ValueError(f"安全拦截：禁止访问 test_notes 目录之外的路径（{relative_path}）。")

    if must_be_markdown and target.suffix.lower() != ".md":
        raise ValueError("安全拦截：仅允许操作以 .md 结尾的 Markdown 笔记文件。")

    return target


# ========================
# 第二部分：初始化 MCP 服务端实例
# ========================
# 注意：实例变量名建议保持为 mcp（或 server / app），
# 这样 mcp dev 命令行工具就能自动发现并加载它
mcp = MCPServer("local-notes-assistant")


# ========================
# 第三部分：注册 2 个带安全校验的 Tools（供模型主动触发执行）
# ========================

@mcp.tool()
def search_notes(keyword: str, subfolder: str = "") -> str:
    """
    在本地 test_notes 笔记目录（或其子目录）中，按关键词检索包含该内容的 Markdown 笔记。

    使用边界：
    - 仅在用户明确要求搜索本地笔记、查找个人记录或计划时调用。
    - 对于通用编程常识、日常闲聊等与本地笔记无关的问题，严禁调用此工具。

    Args:
        keyword: 要检索的关键词（不区分大小写）。
        subfolder: 可选的子文件夹相对路径，默认为空表示搜索整个 test_notes 根目录。
    """
    # 1. 如果传入了子目录，先过路径安全守卫；没传则直接锁定根目录
    search_root = _resolve_safe_path(subfolder) if subfolder.strip() else NOTES_DIR
    if not search_root.exists() or not search_root.is_dir():
        return f"未找到目录：{subfolder or 'test_notes'}"

    kw = keyword.strip().lower()
    if not kw:
        return "错误：搜索关键词不能为空。"

    matches = []
    # rglob("*.md") 会递归扫描当前目录及所有子目录下的 Markdown 文件
    for md_file in sorted(search_root.rglob("*.md")):
        # 二次防线：防止目录下藏有指向外部的符号链接（Symlink）绕过校验
        resolved_file = md_file.resolve()
        if not resolved_file.is_relative_to(NOTES_DIR):
            continue

        content = resolved_file.read_text(encoding="utf-8")
        if kw in content.lower():
            # 提取包含关键词的第一行作为预览摘要，减少返回给模型的冗余 Token
            preview = next(
                (line.strip() for line in content.splitlines() if kw in line.lower()),
                "",
            )
            matches.append(
                {
                    "file": resolved_file.relative_to(NOTES_DIR).as_posix(),
                    "preview": preview[:120],
                }
            )

    logger.info("执行 search_notes(keyword=%r)，命中 %d 篇笔记", keyword, len(matches))
    return json.dumps(matches, ensure_ascii=False, indent=2)


@mcp.tool()
def append_note(filename: str, content: str) -> str:
    """
    向本地 test_notes 目录中的指定 Markdown 笔记末尾追加一条带时间戳的记录。
    如果目标 .md 文件尚不存在，则会在安全目录内自动创建。

    使用边界：
    - 仅在用户明确要求“记录”、“写入”、“追加”或“保存复盘”到笔记时调用。
    - 属于写操作，请确保 filename 仅包含合法的相对 .md 文件名。

    Args:
        filename: 目标笔记文件名，例如 ai_plan.md 或 daily/2026-11-30.md。
        content: 要追加的正文内容。
    """
    body = content.strip()
    if not body:
        return "错误：追加的笔记内容不能为空。"

    # 强制过双道安检：必须在 NOTES_DIR 内 + 必须是 .md 后缀
    target_file = _resolve_safe_path(filename, must_be_markdown=True)

    # 如果包含合法子目录（如 daily/log.md），自动创建父文件夹
    target_file.parent.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    entry = f"\n- [{timestamp}] {body}\n"

    # 使用 "a"（append 追加模式）打开文件，不会覆盖原有内容
    with target_file.open("a", encoding="utf-8") as f:
        f.write(entry)

    rel_name = target_file.relative_to(NOTES_DIR).as_posix()
    logger.info("已向笔记 %s 追加 %d 字符", rel_name, len(body))
    return f"写入成功：已在 {rel_name} 末尾追加记录（时间：{timestamp}）。"


# ========================
# 第四部分：注册 1 个 Resource（以 URI 形式暴露只读上下文数据）
# ========================

@mcp.resource("notes://{filename}")
def read_note_resource(filename: str) -> str:
    """
    通过标准资源 URI（例如 notes://ai_plan.md）只读获取某篇本地 Markdown 笔记的完整正文。
    """
    target_file = _resolve_safe_path(filename, must_be_markdown=True)

    if not target_file.exists():
        raise FileNotFoundError(f"找不到笔记文件：{filename}")

    logger.info("读取资源 notes://%s", filename)
    return target_file.read_text(encoding="utf-8")


# ========================
# 第五部分：服务端启动入口
# ========================
# 【为什么要放进 if __name__ == "__main__" 里面？】
# 当你运行 uv run mcp dev 04_mcp_server.py 时，CLI 工具会以“模块导入”的方式加载这个文件。
# 如果不加这层保护，文件被导入的瞬间就会卡死在阻塞循环里，导致调试器启动失败。
if __name__ == "__main__":
    logger.info("本地笔记 MCP Server 启动中（沙盒目录：%s）...", NOTES_DIR)
    # 无参数调用 mcp.run() 默认使用 stdio 传输协议，静默监听 stdin 等待宿主握手
    mcp.run()