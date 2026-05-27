"""
LangGraph 고급 챗봇
- 도구 호출 (계산기, 날짜/시간, 날씨)
- 스트리밍 출력
- 대화 자동 요약 (컨텍스트 압축)
- MemorySaver 세션 체크포인팅
- Rich 컬러 터미널 UI
"""

import math
import datetime
from typing import Annotated, Literal

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
)
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from typing_extensions import TypedDict

load_dotenv()

console = Console()

# ── 도구 정의 ──────────────────────────────────────────────

@tool
def calculator(expression: str) -> str:
    """수학 계산을 수행합니다. 예: '2 + 3 * 4', 'sqrt(16)', 'sin(3.14)'"""
    try:
        allowed = {k: v for k, v in math.__dict__.items() if not k.startswith("_")}
        allowed.update({"abs": abs, "round": round})
        result = eval(expression, {"__builtins__": {}}, allowed)  # noqa: S307
        return f"{expression} = {result}"
    except Exception as e:
        return f"계산 오류: {e}"


@tool
def get_current_datetime() -> str:
    """현재 날짜와 시간을 반환합니다."""
    now = datetime.datetime.now()
    weekdays = ["월", "화", "수", "목", "금", "토", "일"]
    day = weekdays[now.weekday()]
    return now.strftime(f"%Y년 %m월 %d일 ({day}요일) %H시 %M분 %S초")


@tool
def get_weather(city: str) -> str:
    """도시의 날씨를 조회합니다. (데모용 모의 데이터)"""
    mock = {
        "서울": ("맑음 ☀️", "22°C", "55%"),
        "부산": ("구름 조금 ⛅", "25°C", "70%"),
        "제주": ("흐림 ☁️", "20°C", "80%"),
        "도쿄": ("비 🌧️", "18°C", "90%"),
        "뉴욕": ("맑음 ☀️", "15°C", "45%"),
        "런던": ("안개 🌫️", "12°C", "85%"),
    }
    sky, temp, humidity = mock.get(city, ("맑음 ☀️", "20°C", "60%"))
    note = "" if city in mock else f" ('{city}' 실측 데이터 없음, 기본값 사용)"
    return f"{city} 날씨: {sky}, 기온 {temp}, 습도 {humidity}{note}"


TOOLS = [calculator, get_current_datetime, get_weather]

# ── 상태 정의 ──────────────────────────────────────────────

class State(TypedDict):
    messages: Annotated[list, add_messages]
    summary: str


SUMMARIZE_AFTER = 12  # 메시지 수 초과 시 요약

SYSTEM_TEMPLATE = """\
당신은 친절하고 유능한 AI 어시스턴트입니다.
사용자의 질문에 명확하고 도움이 되는 답변을 제공하세요.
한국어로 대화하는 것을 선호하지만, 사용자가 다른 언어를 사용하면 그 언어로 응답하세요.

사용 가능한 도구: calculator(수학 계산), get_current_datetime(현재 시간), get_weather(날씨 조회)
{summary_block}\
"""

# ── LLM ────────────────────────────────────────────────────

llm = ChatAnthropic(model="claude-haiku-4-5-20251001", temperature=0.7)
llm_with_tools = llm.bind_tools(TOOLS)

# ── 노드 ───────────────────────────────────────────────────

def build_system_prompt(summary: str) -> str:
    block = f"\n이전 대화 요약:\n{summary}\n" if summary else ""
    return SYSTEM_TEMPLATE.format(summary_block=block)


def chatbot_node(state: State) -> State:
    system = SystemMessage(content=build_system_prompt(state.get("summary", "")))
    response = llm_with_tools.invoke([system] + state["messages"])
    return {"messages": [response]}


def summarize_node(state: State) -> State:
    """오래된 메시지를 요약하고 삭제해 컨텍스트를 압축합니다."""
    messages = state["messages"]
    existing = state.get("summary", "")
    old_msgs = messages[:-4]  # 최근 4개 제외한 나머지를 요약

    dialog_text = "\n".join(
        f"{'사용자' if isinstance(m, HumanMessage) else 'AI'}: {m.content}"
        for m in old_msgs
        if isinstance(m, (HumanMessage, AIMessage)) and isinstance(m.content, str)
    )

    prefix = f"기존 요약:\n{existing}\n\n추가 대화:\n" if existing else "대화:\n"
    prompt = f"{prefix}{dialog_text}\n\n위 내용을 3~5문장으로 핵심만 요약해주세요."
    new_summary = llm.invoke([HumanMessage(content=prompt)]).content

    # 오래된 메시지 삭제 (LangGraph RemoveMessage 패턴)
    deletions = [RemoveMessage(id=m.id) for m in old_msgs]
    return {"messages": deletions, "summary": new_summary}


# ── 라우터 ──────────────────────────────────────────────────

def route_after_chatbot(state: State) -> Literal["tools", "summarize", "__end__"]:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
        return "tools"
    if len(state["messages"]) > SUMMARIZE_AFTER:
        return "summarize"
    return "__end__"


# ── 그래프 구성 ─────────────────────────────────────────────

tool_node = ToolNode(TOOLS)

builder = StateGraph(State)
builder.add_node("chatbot", chatbot_node)
builder.add_node("tools", tool_node)
builder.add_node("summarize", summarize_node)

builder.add_edge(START, "chatbot")
builder.add_conditional_edges(
    "chatbot",
    route_after_chatbot,
    {"tools": "tools", "summarize": "summarize", "__end__": END},
)
builder.add_edge("tools", "chatbot")
builder.add_edge("summarize", END)

memory = MemorySaver()
graph = builder.compile(checkpointer=memory)

# ── CLI 실행 ────────────────────────────────────────────────

def print_header():
    console.print(
        Panel.fit(
            "[bold cyan]LangGraph 고급 챗봇[/bold cyan]\n"
            "[dim]도구: 계산기 · 날짜/시간 · 날씨[/dim]\n"
            "[dim]기능: 스트리밍 · 대화 요약 · 세션 유지[/dim]\n"
            "[yellow]종료: '종료' / 'exit' / 'quit'  |  초기화: 'reset'[/yellow]",
            border_style="cyan",
        )
    )


def stream_turn(user_input: str, config: dict) -> None:
    """한 턴을 스트리밍으로 처리하고 출력합니다."""
    console.print("\n[bold blue]챗봇:[/bold blue] ", end="")

    tool_announced = False
    in_text = False

    for chunk, metadata in graph.stream(
        {"messages": [HumanMessage(content=user_input)]},
        config,
        stream_mode="messages",
    ):
        node = metadata.get("langgraph_node", "")

        # 도구 실행 알림
        if node == "tools" and not tool_announced:
            console.print("\n[dim yellow]⚙ 도구 실행 중...[/dim yellow]")
            tool_announced = True
            in_text = False
            continue

        # AI 텍스트 스트리밍 (tools 노드 이후 재진입 포함)
        if isinstance(chunk, AIMessage) and isinstance(chunk.content, str) and chunk.content:
            if tool_announced and not in_text:
                console.print("\n[bold blue]챗봇:[/bold blue] ", end="")
            print(chunk.content, end="", flush=True)
            in_text = True

    print()  # 줄바꿈


def run_chatbot():
    print_header()

    thread_id = "main"
    config = {"configurable": {"thread_id": thread_id}}
    msg_count = 0

    while True:
        try:
            user_input = console.input("\n[bold green]사용자:[/bold green] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[yellow]안녕히 가세요! 👋[/yellow]")
            break

        if not user_input:
            continue

        if user_input.lower() in ("종료", "exit", "quit", "bye", "끝"):
            console.print("\n[yellow]챗봇: 안녕히 가세요! 좋은 하루 되세요. 👋[/yellow]")
            break

        if user_input.lower() == "reset":
            thread_id = f"session-{datetime.datetime.now().strftime('%H%M%S')}"
            config = {"configurable": {"thread_id": thread_id}}
            msg_count = 0
            console.print("[dim]대화가 초기화되었습니다.[/dim]")
            continue

        msg_count += 1
        stream_turn(user_input, config)

        # 요약 발생 시 알림
        state = graph.get_state(config)
        if state.values.get("summary"):
            summary_len = len(state.values["summary"])
            msg_len = len(state.values["messages"])
            if msg_len <= 4 and msg_count > 4:
                console.print(
                    f"[dim]📝 대화가 요약되었습니다. (현재 {msg_len}개 메시지 유지)[/dim]"
                )


if __name__ == "__main__":
    run_chatbot()
