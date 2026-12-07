\# Agent Engineering Week 1: From Raw API to Local MCP Server



从零搭建的轻量级 AI Agent 底层工程实战仓库。本项目刻意避开重型黑盒框架，仅使用原生 Python（`openai`、`pydantic`、`pathlib`、`logging` 与官方 `mcp` SDK），完整走通 \*\*流式对话 → 结构化输出自愈 → 原生 Function Calling 闭环 → 标准化本地 MCP Server 与 IDE 联调\*\* 四级演进路径。



\## 架构演进总览



```mermaid

flowchart LR

&#x20;   A\[01\_stream\_chat.py<br/>无状态多轮记忆 + 流式输出] --> B\[02\_structured\_output.py<br/>Pydantic契约 + 分类重试与自愈]

&#x20;   B --> C\[03\_tool\_loop.py<br/>零框架 ReAct 循环 + max\_steps熔断]

&#x20;   C --> D\[04\_mcp\_server.py<br/>标准化 MCP Server + 路径沙盒]

&#x20;   D -->|stdio JSON-RPC 2.0| E\[MCP Inspector / Cursor Host]

```



\## 模块清单与核心工程设计



| 脚本 | 核心能力 | 关键工程考量（Design Trade-offs） |

| :--- | :--- | :--- |

| `01\_stream\_chat.py` | 终端流式多轮对话 | 显式维护 `messages` 列表理解大模型无状态本质；流式读取 `delta.content` 降低首字延迟 |

| `02\_structured\_output.py` | 强类型结构化提取与容错 | 以 Pydantic `model\_json\_schema()` 作为单一事实来源；区分网络瞬态故障（指数退避重试）与 `ValidationError`（报错回传上下文触发模型自愈）；内建故障注入实验 |

| `03\_tool\_loop.py` | 零框架原生 Function Calling | 手写 `while` 工具调度循环与 `tool\_call\_id` 映射；加入 `max\_steps` 熔断阀防止死循环刷爆额度；在提示词与工具描述中引入负向边界抑制工具误触发 |

| `04\_mcp\_server.py` | 本地笔记 MCP 服务端 | 暴露 `search\_notes` / `append\_note` 两个 Tool 与 `notes://{filename}` 只读 Resource；抽离 `\_resolve\_safe\_path` 守卫拦截 `../` 路径穿越、符号链接绕过与非 `.md` 写入；强制将 `logging` 定向至 `sys.stderr` 防止污染 `stdio` 协议通道 |



\## 实测运行效果



\### 1. MCP Inspector 协议调试与越权拦截验证

!\[MCP Inspector 调试截图](./assets/mcp\_inspector.png)



\### 2. 接入 Cursor（MCP Host）端到端读写实测

!\[Cursor 联调截图](./assets/cursor\_mcp\_demo.png)



\## 快速启动



环境要求：Python 3.12+、\[`uv`](https://docs.astral.sh/uv/)、Node.js LTS（仅用于启动 MCP Inspector）。



```bash

\# 1. 克隆仓库并安装精确锁定依赖

git clone \[https://github.com/](https://github.com/)<你的GitHub用户名>/agent-engineering-week1.git

cd agent-engineering-week1

uv sync



\# 2. 配置环境变量（支持任意 OpenAI 兼容接口，如 DeepSeek / Qwen / OpenAI）

cp .env.example .env

\# 编辑 .env，填入你的 API\_KEY、BASE\_URL 和 MODEL\_NAME



\# 3. 依次运行各阶段脚本

uv run python 01\_stream\_chat.py

uv run python 02\_structured\_output.py

uv run python 03\_tool\_loop.py



\# 4. 启动 MCP Inspector 调试本地服务端

uv run mcp dev 04\_mcp\_server.py

```



\## 接入 MCP Host（以 Cursor 为例）



在 Cursor 的 `Tools \& MCP` 配置中添加以下 JSON（Windows 路径需使用双反斜杠或正斜杠）：



```json

{

&#x20; "mcpServers": {

&#x20;   "local-notes": {

&#x20;     "command": "你的uv绝对路径（通过 where.exe uv 获取）",

&#x20;     "args": \[

&#x20;       "--directory",

&#x20;       "你的项目根目录绝对路径",

&#x20;       "run",

&#x20;       "04\_mcp\_server.py"

&#x20;     ]

&#x20;   }

&#x20; }

}

```



\## 后续迭代计划（Week 2+）

\- \[ ] 在工具循环前置引入 Pydantic 意图路由器，量化评测工具误触发率与漏触发率（Mini Evals）

\- \[ ] 推进端到端生产级垂直 Agent 项目（复杂文档解析 + 混合检索 RAG + MCP 工具链）

