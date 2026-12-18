"""
협업형 목차 작성 LangGraph 멀티 에이전트 (outline_agent.py)
==================================================================
- State: OutlineState (messages, tasks, topic, outline, is_approved, revision_count, current_path)
- Nodes: supervisor, web_search_agent, vector_search_agent, content_strategist, communicator
- Human-in-the-Loop: MemorySaver + interrupt() / Command(resume=...)
"""

import os
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

from models import Task
from tools import add_web_pages_json_to_chroma, retrieve, web_search
from utils import get_outline, get_references, save_book_proposal, save_outline, save_state

load_dotenv()

MAX_REVISIONS = 5


class OutlineState(TypedDict):
    """LangGraph 목차 작성 멀티 에이전트 공유 상태"""
    messages: Annotated[List[AnyMessage], add_messages]
    tasks: List[Task]
    topic: str
    outline: str
    book_proposal: str
    is_approved: bool
    revision_count: int
    current_path: str
    next_agent: str


def _get_llm() -> Optional[ChatGoogleGenerativeAI]:
    """Google Gemini 채팅 모델 반환 (API 키 누락 시 None)"""
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("[outline_agent] 경고: GOOGLE_API_KEY(또는 GEMINI_API_KEY)가 설정되지 않았습니다.")
        return None
    return ChatGoogleGenerativeAI(
        model="gemini-3.8-flash",
        google_api_key=api_key,
        temperature=0.3,
    )


def _extract_text(content: Any) -> str:
    """LangChain 응답 content(문자열 또는 블록 리스트)를 순수 텍스트로 변환"""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(p for p in parts if p).strip()
    return str(content or "").strip()


def _latest_user_text(messages: List[AnyMessage]) -> str:
    """메시지 이력에서 가장 최근 사용자 입력 텍스트 추출"""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage) or getattr(msg, "type", "") == "human":
            return str(msg.content)
    return ""


def supervisor_node(state: OutlineState) -> Dict[str, Any]:
    """총괄 오케스트레이터 노드: 대화 맥락과 작업 이력을 분석해 다음 에이전트를 결정"""
    messages = state.get("messages", [])
    tasks = list(state.get("tasks", []))
    outline = state.get("outline", "")
    revision_count = state.get("revision_count", 0)
    user_text = _latest_user_text(messages)
    topic = state.get("topic") or user_text

    if revision_count >= MAX_REVISIONS:
        return {
            "topic": topic,
            "next_agent": "communicator",
            "messages": [AIMessage(content=f"[Supervisor] 최대 수정 횟수({MAX_REVISIONS}회)에 도달하여 최종 확인 단계로 이동합니다.")],
        }

    has_web_done = any(t.agent == "web_search_agent" and t.done for t in tasks)
    has_vec_done = any(t.agent == "vector_search_agent" and t.done for t in tasks)

    # 규칙 + 맥락 기반 라우팅
    lower_q = user_text.lower()
    if any(k in lower_q for k in ["최신", "검색", "트렌드", "웹", "조사"]) and not has_web_done:
        next_agent = "web_search_agent"
    elif any(k in lower_q for k in ["기존", "내부", "문서", "벡터", "chroma"]) and not has_vec_done:
        next_agent = "vector_search_agent"
    elif not has_web_done and os.getenv("TAVILY_API_KEY"):
        next_agent = "web_search_agent"
    elif outline and any(k in lower_q for k in ["승인", "확정", "완료", "좋아", "ok"]):
        next_agent = "communicator"
    else:
        next_agent = "content_strategist"

    return {
        "topic": topic,
        "next_agent": next_agent,
    }


def route_supervisor(
    state: OutlineState,
) -> Literal["content_strategist", "web_search_agent", "vector_search_agent", "communicator"]:
    """Supervisor의 결정에 따른 조건부 분기"""
    target = state.get("next_agent", "content_strategist")
    if target in ("content_strategist", "web_search_agent", "vector_search_agent", "communicator"):
        return target
    return "content_strategist"


def web_search_agent_node(state: OutlineState) -> Dict[str, Any]:
    """Tavily 웹 검색 및 Chroma DB 적재 노드"""
    topic = state.get("topic") or _latest_user_text(state.get("messages", []))
    current_path = state.get("current_path", "./outputs")
    json_path = str(Path(current_path) / "web_results.json")

    task = Task(agent="web_search_agent", description=f"웹 검색 수행: {topic}")
    results = web_search(query=topic, output_json_path=json_path)

    if results and (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
        try:
            add_web_pages_json_to_chroma(json_path=json_path, persist_dir="./chroma_db")
        except Exception as e:
            print(f"[web_search_agent] Chroma DB 적재 생략: {e}")

    task.mark_done()
    tasks = list(state.get("tasks", [])) + [task]
    summary_lines = [f"- {r['title']} ({r['url']})" for r in results[:3]]
    msg_text = (
        f"[Web Search Agent] '{topic}' 웹 검색 완료 ({len(results)}건):\n" + "\n".join(summary_lines)
        if results
        else f"[Web Search Agent] '{topic}' 웹 검색 결과 0건 (TAVILY_API_KEY 미설정 또는 결과 없음)."
    )
    return {"tasks": tasks, "messages": [AIMessage(content=msg_text)]}


def vector_search_agent_node(state: OutlineState) -> Dict[str, Any]:
    """Chroma DB 벡터 검색 노드"""
    topic = state.get("topic") or _latest_user_text(state.get("messages", []))
    task = Task(agent="vector_search_agent", description=f"Chroma DB 검색: {topic}")
    docs = retrieve(query=topic, persist_dir="./chroma_db", k=5)
    task.mark_done()
    tasks = list(state.get("tasks", [])) + [task]

    if docs:
        snippets = [f"- [{d.metadata.get('title', '문서')}] {d.page_content[:180]}..." for d in docs]
        msg_text = f"[Vector Search Agent] Chroma DB에서 관련 문서 {len(docs)}건 조회:\n" + "\n".join(snippets)
    else:
        msg_text = "[Vector Search Agent] Chroma DB에 저장된 관련 문서가 없어 기본 지식으로 진행합니다."

    return {"tasks": tasks, "messages": [AIMessage(content=msg_text)]}


def content_strategist_node(state: OutlineState) -> Dict[str, Any]:
    """목차 기획 및 수정 전략가 노드"""
    topic = state.get("topic") or _latest_user_text(state.get("messages", []))
    current_path = state.get("current_path", "./outputs")
    existing_outline = state.get("outline") or get_outline(current_path)
    user_feedback = _latest_user_text(state.get("messages", []))
    tasks = list(state.get("tasks", []))

    task = Task(agent="content_strategist", description=f"목차 생성/수정: {topic}")
    llm = _get_llm()

    context_msgs = "\n".join(
        str(m.content) for m in state.get("messages", [])[-6:] if getattr(m, "content", "")
    )

    if llm:
        prompt = (
            f"당신은 전문 콘텐츠 목차 기획자입니다.\n"
            f"주제: {topic}\n"
            f"기존 목차:\n{existing_outline or '(없음)'}\n\n"
            f"최근 대화 및 검색 컨텍스트:\n{context_msgs}\n\n"
            f"사용자 요청/피드백: {user_feedback}\n\n"
            "위 내용을 반영하여 체계적인 마크다운 목차(Chapter - Section - 핵심 요약)를 작성하세요."
        )
        try:
            resp = llm.invoke([SystemMessage(content="마크다운 형식의 명확한 목차만 작성하세요."), HumanMessage(content=prompt)])
            new_outline = _extract_text(resp.content)
        except Exception as e:
            new_outline = f"# {topic} 목차 (Fallback)\n\n> LLM 호출 오류로 기본 목차를 생성했습니다: {e}\n\n## Chapter 1. 개요 및 배경\n- 핵심 개념과 필요성\n## Chapter 2. 핵심 아키텍처\n- 주요 구성 요소 및 동작 원리\n## Chapter 3. 실전 구현 및 검증\n- 단계별 구현 및 테스트"
    else:
        new_outline = (
            f"# {topic} 기획 목차\n\n"
            f"## Chapter 1. 주제 개요 및 문제 정의\n"
            f"- 1.1 {topic}의 배경과 목적\n"
            f"- 1.2 핵심 타깃 및 해결 과제\n\n"
            f"## Chapter 2. 핵심 아키텍처 및 기술 설계\n"
            f"- 2.1 시스템 구성 요소\n"
            f"- 2.2 데이터 흐름 및 API 연동\n\n"
            f"## Chapter 3. 구현, 배포 및 검증\n"
            f"- 3.1 단계별 구현 가이드\n"
            f"- 3.2 테스트 및 운영 최적화\n"
            f"\n*(참고: GOOGLE_API_KEY 설정 시 Gemini 2.5 Flash 기반 맞춤 목차가 생성됩니다.)*"
        )

    save_outline(current_path, new_outline)
    task.mark_done()
    tasks.append(task)

    return {
        "outline": new_outline,
        "tasks": tasks,
        "messages": [AIMessage(content=f"[Content Strategist] 목차 초안/수정본을 작성했습니다:\n\n{new_outline}")],
    }


def communicator_node(state: OutlineState) -> Any:
    """사용자 소통 및 Human-in-the-Loop 피드백/승인 대기 노드"""
    current_path = state.get("current_path", "./outputs")
    outline = state.get("outline") or get_outline(current_path)
    tasks = list(state.get("tasks", []))

    task = Task(agent="communicator", description="사용자 피드백 및 최종 승인 대기")

    # Human-in-the-Loop 인터럽트: FastAPI /resume 또는 CLI Command(resume=...)로 재개됨
    user_reply = interrupt({
        "message": "생성된 목차를 확인해 주세요. 수정 사항을 입력하시거나 '승인'을 입력하면 최종 저장됩니다.",
        "outline": outline,
    })

    reply_text = str(user_reply or "").strip()
    is_approved = any(k in reply_text.lower() for k in ["승인", "확정", "완료", "ok", "yes", "approve"])

    task.mark_done()
    tasks.append(task)

    if is_approved or state.get("revision_count", 0) >= MAX_REVISIONS:
        Path(current_path).mkdir(parents=True, exist_ok=True)
        outline_path = save_outline(current_path, outline)
        save_state(
            {
                "topic": state.get("topic", ""),
                "outline": outline,
                "is_approved": True,
                "revision_count": state.get("revision_count", 0),
                "tasks": [t.to_dict() for t in tasks],
            },
            file_path=str(Path(current_path) / "state.json"),
        )
        final_msg = f"최종 목차가 승인되어 저장되었습니다.\n- 목차 파일: {outline_path}"
        return {
            "is_approved": True,
            "tasks": tasks,
            "messages": [HumanMessage(content=reply_text), AIMessage(content=final_msg)],
        }

    # 수정 피드백이 들어온 경우 supervisor로 루프
    return Command(
        goto="supervisor",
        update={
            "is_approved": False,
            "revision_count": state.get("revision_count", 0) + 1,
            "tasks": tasks,
            "messages": [HumanMessage(content=reply_text)],
        },
    )


def route_communicator(
    state: OutlineState,
) -> Literal["book_proposal_generator", "__end__"]:
    """communicator 이후 조건부 분기: 승인(True) 시 출간 기획서 생성, 미승인(False) 시 대기 종료"""
    if state.get("is_approved", False):
        return "book_proposal_generator"
    return "__end__"


def book_proposal_generator_node(state: OutlineState) -> Dict[str, Any]:
    """출판사 투고용 출간 기획서 및 저자용 장별 집필 명세서 생성 노드"""
    current_path = state.get("current_path", "./outputs")
    outline = get_outline(current_path) or state.get("outline", "")
    user_request = state.get("topic") or _latest_user_text(state.get("messages", []))
    references = get_references(current_path)
    tasks = list(state.get("tasks", []))

    task = Task(agent="book_proposal_generator", description="출간 기획서 및 장별 집필 명세서 생성")
    llm = _get_llm()

    if llm:
        prompt = (
            f"당신은 베스트셀러 IT 기술서 전문 편집자이자 출간 기획자입니다.\n"
            f"아래 최종 승인된 목차와 사용자 요청, 참고 자료를 바탕으로 출판사 투고용 '출간 기획서'와 저자용 '장별 집필 명세서'를 마크다운으로 작성하세요.\n\n"
            f"[사용자 요청 주제]\n{user_request}\n\n"
            f"[최종 확정 목차 (outline.md)]\n{outline}\n\n"
            f"[참고 자료 (references)]\n{references or '(웹/벡터 검색 참고 자료 없음)'}\n\n"
            f"[필수 포함 항목]\n"
            f"1. 출간 기획서\n"
            f"   - 가제 및 부제 제안 (2~3개 후보 포함)\n"
            f"   - 기획 의도 및 시장성\n"
            f"   - 타깃 독자 분석 (수준, 니즈, 기대 효과)\n"
            f"   - 경쟁 도서 비교표 (반드시 마크다운 표 형식: 도서명 | 대상 독자 | 강점 | 본 도서의 차별점)\n"
            f"2. 장별 집필 명세서\n"
            f"   - 최종 목차의 각 Chapter별로: 예상 페이지 수, 핵심 메시지, 필요한 도표/코드 예제, 집필 시 주의사항\n"
        )
        try:
            resp = llm.invoke([
                SystemMessage(content="출판사 투고 수준에 맞는 구체적이고 체계적인 마크다운 출간 기획서와 장별 집필 명세서를 작성하세요."),
                HumanMessage(content=prompt),
            ])
            proposal = _extract_text(resp.content)
        except Exception as e:
            proposal = f"# 출간 기획서 (Fallback)\n\n> LLM 호출 오류: {e}\n\n## 1. 출간 기획서\n- 가제: {user_request}\n\n## 2. 장별 집필 명세서\n{outline}"
    else:
        proposal = (
            f"# 출간 기획서 및 집필 명세서: {user_request}\n\n"
            f"## 1. 출간 기획서\n"
            f"- **가제 / 부제:** {user_request} — 실전 입문 가이드\n"
            f"- **기획 의도:** 입문자가 핵심 개념과 실습을 단계별로 익히도록 구성\n"
            f"- **타깃 독자:** 파이썬 기초 문법을 아는 입문자 및 실무 전환 개발자\n\n"
            f"| 도서명 | 대상 독자 | 강점 | 본 도서의 차별점 |\n"
            f"| :--- | :--- | :--- | :--- |\n"
            f"| 기존 AI 이론서 | 전공자 | 수식 중심 | 실습 코드 중심 구성 |\n\n"
            f"## 2. 장별 집필 명세서\n{outline}\n"
        )

    proposal_path = save_book_proposal(current_path, proposal)
    task.mark_done()
    tasks.append(task)

    save_state(
        {
            "topic": state.get("topic", ""),
            "outline": outline,
            "book_proposal": proposal,
            "is_approved": True,
            "revision_count": state.get("revision_count", 0),
            "tasks": [t.to_dict() for t in tasks],
        },
        file_path=str(Path(current_path) / "state.json"),
    )

    msg = f"[Book Proposal Generator] 출간 기획서 및 장별 집필 명세서를 생성해 저장했습니다 ({proposal_path}).\n\n{proposal}"
    return {
        "book_proposal": proposal,
        "tasks": tasks,
        "messages": [AIMessage(content=msg)],
    }


def build_outline_graph(checkpointer: Optional[MemorySaver] = None):
    """5개 노드와 조건부 분기를 연결한 LangGraph StateGraph 컴파일"""
    builder = StateGraph(OutlineState)

    builder.add_node("supervisor", supervisor_node)
    builder.add_node("web_search_agent", web_search_agent_node)
    builder.add_node("vector_search_agent", vector_search_agent_node)
    builder.add_node("content_strategist", content_strategist_node)
    builder.add_node("communicator", communicator_node)
    builder.add_node("book_proposal_generator", book_proposal_generator_node)

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        route_supervisor,
        {
            "content_strategist": "content_strategist",
            "web_search_agent": "web_search_agent",
            "vector_search_agent": "vector_search_agent",
            "communicator": "communicator",
        },
    )
    builder.add_edge("web_search_agent", "vector_search_agent")
    builder.add_edge("vector_search_agent", "content_strategist")
    builder.add_edge("content_strategist", "communicator")
    builder.add_conditional_edges(
        "communicator",
        route_communicator,
        {
            "book_proposal_generator": "book_proposal_generator",
            "__end__": END,
        },
    )
    builder.add_edge("book_proposal_generator", END)

    memory = checkpointer or MemorySaver()
    return builder.compile(checkpointer=memory)


def run_cli():
    """터미널(CLI)에서 Human-in-the-Loop 목차 작성 에이전트 대화 테스트"""
    graph = build_outline_graph()
    config = {"configurable": {"thread_id": "cli-session-1"}}

    topic = input("작성할 목차 주제를 입력하세요: ").strip() or "AI Agent 실전 가이드"
    result = graph.invoke(
        {
            "messages": [HumanMessage(content=topic)],
            "tasks": [],
            "topic": topic,
            "outline": "",
            "book_proposal": "",
            "is_approved": False,
            "revision_count": 0,
            "current_path": "./outputs",
            "next_agent": "",
        },
        config=config,
    )

    while "__interrupt__" in result:
        print("\n=== 현재 목차 초안 ===")
        print(result.get("outline", ""))
        feedback = input("\n수정 요청을 입력하거나 '승인'을 입력하세요: ").strip() or "승인"
        result = graph.invoke(Command(resume=feedback), config=config)

    print("\n=== 최종 완료 ===")
    print(result["messages"][-1].content)


if __name__ == "__main__":
    run_cli()
