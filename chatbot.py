"""
LangGraph 기반 대화형 챗봇
Claude API를 사용하는 상태 기반 대화 그래프
"""

from typing import Annotated
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

load_dotenv()


class State(TypedDict):
    messages: Annotated[list, add_messages]


SYSTEM_PROMPT = """당신은 친절하고 유능한 AI 어시스턴트입니다.
사용자의 질문에 명확하고 도움이 되는 답변을 제공하세요.
한국어로 대화하는 것을 선호하지만, 사용자가 다른 언어를 사용하면 그 언어로 응답하세요."""

llm = ChatAnthropic(model="claude-haiku-4-5-20251001", temperature=0.7)


def chatbot_node(state: State) -> State:
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


def should_continue(state: State) -> str:
    last_message = state["messages"][-1]
    if isinstance(last_message, AIMessage):
        content = last_message.content
        if isinstance(content, str) and content.strip().lower() in ("bye", "goodbye", "종료", "끝", "exit", "quit"):
            return "end"
    return "continue"


graph_builder = StateGraph(State)
graph_builder.add_node("chatbot", chatbot_node)
graph_builder.add_edge(START, "chatbot")
graph_builder.add_conditional_edges(
    "chatbot",
    should_continue,
    {"continue": END, "end": END},
)
graph = graph_builder.compile()


def run_chatbot():
    print("=" * 50)
    print("  LangGraph 챗봇에 오신 것을 환영합니다!")
    print("  종료하려면 '종료', 'exit', 또는 'quit'을 입력하세요.")
    print("=" * 50)

    conversation_history = []

    while True:
        user_input = input("\n사용자: ").strip()

        if not user_input:
            continue

        if user_input.lower() in ("종료", "exit", "quit", "bye", "goodbye", "끝"):
            print("\n챗봇: 안녕히 가세요! 좋은 하루 되세요. 👋")
            break

        conversation_history.append(HumanMessage(content=user_input))

        result = graph.invoke({"messages": conversation_history})

        ai_message = result["messages"][-1]
        print(f"\n챗봇: {ai_message.content}")

        conversation_history = result["messages"]


if __name__ == "__main__":
    run_chatbot()
