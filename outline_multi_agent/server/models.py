"""
데이터 모델 정의 (models.py)
- 멀티 에이전트 작업 이력 추적을 위한 Task Pydantic 모델
"""

from datetime import datetime, timezone
from typing import Any, Dict, Literal, Optional
from pydantic import BaseModel, Field


class Task(BaseModel):
    """각 에이전트 노드가 수행하는 단위 작업 모델"""
    agent: Literal[
        "content_strategist",
        "communicator",
        "vector_search_agent",
        "web_search_agent",
        "book_proposal_generator",
    ]
    done: bool = False
    description: str
    done_at: Optional[str] = None

    def mark_done(self) -> None:
        """작업을 완료 상태로 표시하고 ISO 8601 타임스탬프를 기록"""
        self.done = True
        self.done_at = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> Dict[str, Any]:
        """Task 인스턴스를 JSON 직렬화 가능한 딕셔너리로 변환"""
        return {
            "agent": self.agent,
            "done": self.done,
            "description": self.description,
            "done_at": self.done_at,
        }


if __name__ == "__main__":
    sample = Task(agent="content_strategist", description="초안 목차 작성")
    sample.mark_done()
    print(sample.to_dict())
