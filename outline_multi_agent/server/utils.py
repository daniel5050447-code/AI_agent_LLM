"""
유틸리티 모듈 (utils.py)
- 그래프 상태 저장(save_state)
- 마크다운 목차 읽기/저장(get_outline, save_outline)
"""

import json
from pathlib import Path
from typing import Any, Dict


def _serialize_value(val: Any) -> Any:
    """LangChain 메시지, Pydantic 모델 등 비표준 객체를 JSON 직렬화 형태로 변환"""
    if hasattr(val, "to_dict") and callable(val.to_dict):
        return val.to_dict()
    if hasattr(val, "model_dump") and callable(val.model_dump):
        return val.model_dump()
    if hasattr(val, "content") and hasattr(val, "type"):
        return {
            "type": getattr(val, "type", "message"),
            "content": getattr(val, "content", ""),
        }
    if isinstance(val, list):
        return [_serialize_value(item) for item in val]
    if isinstance(val, dict):
        return {str(k): _serialize_value(v) for k, v in val.items()}
    return val


def save_state(state: Dict[str, Any], file_path: str = "./outputs/state.json") -> str:
    """현재 그래프 state(메시지·Task 포함)를 JSON 파일로 저장"""
    target = Path(file_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    serializable = _serialize_value(state)
    with target.open("w", encoding="utf-8") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)
    return str(target)


def get_outline(current_path: str = "./outputs") -> str:
    """current_path 경로의 outline.md 파일 내용을 읽어 반환 (없으면 빈 문자열)"""
    outline_file = Path(current_path) / "outline.md"
    if not outline_file.exists():
        return ""
    return outline_file.read_text(encoding="utf-8")


def save_outline(current_path: str, outline: str) -> str:
    """current_path 디렉토리에 outline.md 파일로 저장하고 경로를 반환"""
    target_dir = Path(current_path)
    target_dir.mkdir(parents=True, exist_ok=True)
    outline_file = target_dir / "outline.md"
    outline_file.write_text(outline or "", encoding="utf-8")
    return str(outline_file)


def save_book_proposal(current_path: str, proposal: str) -> str:
    """current_path 디렉토리에 book_proposal.md 파일로 저장하고 경로를 반환"""
    target_dir = Path(current_path)
    target_dir.mkdir(parents=True, exist_ok=True)
    proposal_file = target_dir / "book_proposal.md"
    proposal_file.write_text(proposal or "", encoding="utf-8")
    return str(proposal_file)


def get_references(current_path: str = "./outputs") -> str:
    """web_results.json 등 참고 자료 요약 문자열 반환"""
    ref_file = Path(current_path) / "web_results.json"
    if not ref_file.exists():
        return ""
    try:
        data = json.loads(ref_file.read_text(encoding="utf-8"))
        lines = []
        for item in data[:5]:
            title = item.get("title", "Untitled")
            url = item.get("url", "")
            content = str(item.get("content", ""))[:200]
            lines.append(f"- {title} ({url}): {content}")
        return "\n".join(lines)
    except Exception:
        return ""


if __name__ == "__main__":
    p = save_outline("./outputs", "# Test Outline\n- Chapter 1")
    print("Saved:", p)
    print("Loaded:", get_outline("./outputs"))
