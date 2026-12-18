"""
FastAPI 백엔드 서버 (main.py)
- LangGraph 협업형 목차 작성 멀티 에이전트 실행
- 세션(thread_id)별 상태 관리 (/start, /resume, /chat, /outline, /health)
- Google Apps Script (GAS) 출처 CORS 허용
"""

import os
import uuid
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from pydantic import BaseModel

from outline_agent import build_outline_graph
from utils import get_outline

load_dotenv()

app = FastAPI(
    title="Collaborative Outline Multi-Agent API",
    description="LangGraph Human-in-the-Loop 목차 작성 멀티 에이전트 서버",
    version="1.0.0",
)

# GAS 출처 CORS 허용
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://script.google.com",
        "https://script.googleusercontent.com",
        "*",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 단일 공유 그래프 인스턴스 (MemorySaver 체크포인터 포함)
outline_graph = build_outline_graph()


class StartRequest(BaseModel):
    topic: str
    thread_id: Optional[str] = None


class ResumeRequest(BaseModel):
    thread_id: str
    feedback: str


class ChatRequest(BaseModel):
    thread_id: Optional[str] = None
    topic: Optional[str] = None
    message: Optional[str] = None
    query: Optional[str] = None
    feedback: Optional[str] = None


def _format_graph_response(thread_id: str, result: Dict[str, Any]) -> Dict[str, Any]:
    """LangGraph 실행 결과를 표준 JSON 응답으로 포맷"""
    tasks_out = [
        t.to_dict() if hasattr(t, "to_dict") else t
        for t in result.get("tasks", [])
    ]
    messages_out = [
        {
            "role": getattr(m, "type", "ai"),
            "content": str(getattr(m, "content", "")),
        }
        for m in result.get("messages", [])
    ]
    interrupted = "__interrupt__" in result
    return {
        "success": True,
        "thread_id": thread_id,
        "topic": result.get("topic", ""),
        "outline": result.get("outline", ""),
        "book_proposal": result.get("book_proposal", ""),
        "is_approved": bool(result.get("is_approved", False)),
        "waiting_for_feedback": interrupted,
        "revision_count": result.get("revision_count", 0),
        "tasks": tasks_out,
        "messages": messages_out[-6:],
    }


@app.get("/health")
def health_check():
    """GAS 시작 연결 확인 및 Cloud Run 헬스체크"""
    return {
        "status": "healthy",
        "service": "outline-multi-agent",
        "google_api_key_configured": bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")),
        "tavily_api_key_configured": bool(os.getenv("TAVILY_API_KEY")),
        "port": os.getenv("PORT", "8080"),
    }


@app.post("/start")
def start_session(req: StartRequest):
    """새 목차 작성 멀티 에이전트 세션 시작"""
    if not req.topic.strip():
        raise HTTPException(status_code=400, detail="주제(topic)를 입력해 주세요.")

    thread_id = req.thread_id or f"thread-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}

    try:
        result = outline_graph.invoke(
            {
                "messages": [HumanMessage(content=req.topic.strip())],
                "tasks": [],
                "topic": req.topic.strip(),
                "outline": "",
                "book_proposal": "",
                "is_approved": False,
                "revision_count": 0,
                "current_path": "./outputs",
                "next_agent": "",
            },
            config=config,
        )
        return _format_graph_response(thread_id, result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"세션 시작 실패: {str(e)}")


@app.post("/resume")
def resume_session(req: ResumeRequest):
    """중단된(interrupt) 세션에 사용자 피드백 또는 승인을 전달해 재개"""
    if not req.thread_id.strip():
        raise HTTPException(status_code=400, detail="thread_id가 필요합니다.")

    config = {"configurable": {"thread_id": req.thread_id.strip()}}
    try:
        result = outline_graph.invoke(Command(resume=req.feedback.strip()), config=config)
        return _format_graph_response(req.thread_id, result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"세션 재개 실패: {str(e)}")


@app.post("/chat")
def chat_endpoint(req: ChatRequest):
    """통합 채팅 엔드포인트: 새 세션이면 /start처럼 시작, 기존 중단 세션이면 /resume처럼 재개"""
    text = (req.topic or req.message or req.query or req.feedback or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="질의 또는 피드백 내용을 입력해 주세요.")

    tid = (req.thread_id or "").strip()
    if tid:
        config = {"configurable": {"thread_id": tid}}
        snap = outline_graph.get_state(config)
        if snap and snap.next:
            try:
                result = outline_graph.invoke(Command(resume=text), config=config)
                return _format_graph_response(tid, result)
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"세션 재개 실패: {str(e)}")

    return start_session(StartRequest(topic=text, thread_id=tid or None))


@app.get("/outline")
def read_saved_outline():
    """저장된 ./outputs/outline.md 내용 조회"""
    content = get_outline("./outputs")
    return {"success": True, "outline": content}


@app.get("/state/{thread_id}")
def get_thread_state(thread_id: str):
    """세션(thread_id)별 현재 그래프 상태(목차 및 출간 기획서 포함) 조회"""
    config = {"configurable": {"thread_id": thread_id.strip()}}
    snap = outline_graph.get_state(config)
    if not snap or not snap.values:
        raise HTTPException(status_code=404, detail="해당 thread_id의 상태를 찾을 수 없습니다.")
    vals = dict(snap.values)
    tasks_out = [
        t.to_dict() if hasattr(t, "to_dict") else t
        for t in vals.get("tasks", [])
    ]
    return {
        "success": True,
        "thread_id": thread_id,
        "topic": vals.get("topic", ""),
        "outline": vals.get("outline", ""),
        "book_proposal": vals.get("book_proposal", ""),
        "is_approved": bool(vals.get("is_approved", False)),
        "waiting_for_feedback": bool(snap.next),
        "revision_count": vals.get("revision_count", 0),
        "tasks": tasks_out,
    }


@app.get("/graph")
def get_graph_structure():
    """컴파일된 LangGraph의 노드 및 간선 목록을 JSON으로 반환"""
    graph_repr = outline_graph.get_graph()
    nodes = list(graph_repr.nodes.keys())
    edges = [
        {
            "source": edge.source,
            "target": edge.target,
            "conditional": bool(getattr(edge, "conditional", False)),
        }
        for edge in graph_repr.edges
    ]
    return {
        "success": True,
        "nodes": nodes,
        "edges": edges,
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8080))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
