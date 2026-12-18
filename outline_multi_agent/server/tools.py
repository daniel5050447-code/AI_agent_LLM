"""
검색 및 Chroma DB 도구 모듈 (tools.py)
- Tavily 웹 검색 및 WebBaseLoader 본문 보완 수집
- RecursiveCharacterTextSplitter 청킹 및 Chroma DB 영구 저장/조회
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

try:
    from tavily import TavilyClient
    TAVILY_AVAILABLE = True
except ImportError:
    TAVILY_AVAILABLE = False

try:
    from langchain_community.document_loaders import WebBaseLoader
    WEBBASE_AVAILABLE = True
except ImportError:
    WEBBASE_AVAILABLE = False

try:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    from langchain_chroma import Chroma
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False


def _get_embeddings():
    """Google AI 임베딩 모델 인스턴스 반환 (GOOGLE_API_KEY / GEMINI_API_KEY 지원)"""
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GOOGLE_API_KEY (또는 GEMINI_API_KEY)가 설정되지 않았습니다. .env 파일을 확인하세요."
        )
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key,
    )


def load_web_page(url: str) -> str:
    """WebBaseLoader를 활용해 웹 페이지 전문을 읽어 반환"""
    if not url or not WEBBASE_AVAILABLE:
        return ""
    try:
        loader = WebBaseLoader(url)
        docs = loader.load()
        return "\n".join(d.page_content.strip() for d in docs if d.page_content)
    except Exception as e:
        print(f"[tools.load_web_page] 페이지 로드 실패 ({url}): {e}")
        return ""


def web_search(query: str, output_json_path: str = "./outputs/web_results.json") -> List[Dict[str, Any]]:
    """
    Tavily 검색을 수행하고, 본문이 누락된 페이지는 load_web_page로 보완 수집한 뒤
    결과를 JSON 파일로 저장
    """
    tavily_key = os.getenv("TAVILY_API_KEY")
    results: List[Dict[str, Any]] = []

    if tavily_key and TAVILY_AVAILABLE:
        try:
            client = TavilyClient(api_key=tavily_key)
            resp = client.search(query=query, max_results=5, include_raw_content=True)
            for item in resp.get("results", []):
                content = item.get("raw_content") or item.get("content") or ""
                url = item.get("url", "")
                if len(content.strip()) < 150 and url:
                    extra = load_web_page(url)
                    if extra:
                        content = extra
                results.append({
                    "title": item.get("title", "Untitled"),
                    "url": url,
                    "content": content.strip(),
                    "score": item.get("score", 0.0),
                })
        except Exception as e:
            print(f"[tools.web_search] Tavily 검색 오류: {e}")
    else:
        print("[tools.web_search] TAVILY_API_KEY가 누락되었거나 tavily 패키지가 없어 빈 검색 결과를 반환합니다.")

    target = Path(output_json_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    return results


def web_page_to_document(page_data: Dict[str, Any]) -> Document:
    """단일 웹 검색 결과 딕셔너리를 LangChain Document 객체로 변환"""
    return Document(
        page_content=page_data.get("content", ""),
        metadata={
            "source": page_data.get("url", "unknown"),
            "title": page_data.get("title", "Untitled"),
        },
    )


def web_page_json_to_documents(json_path: str) -> List[Document]:
    """JSON 파일에 저장된 웹 검색 결과 목록을 읽어 Document 리스트로 변환"""
    p = Path(json_path)
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return [web_page_to_document(item) for item in data if item.get("content")]


def split_documents(
    documents: List[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> List[Document]:
    """RecursiveCharacterTextSplitter를 사용해 Document 리스트를 청크 단위로 분할"""
    if not documents:
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(documents)


def documents_to_chroma(documents: List[Document], persist_dir: str = "./chroma_db") -> Any:
    """분할된 Document 리스트를 GoogleGenerativeAIEmbeddings로 임베딩하여 Chroma DB에 저장"""
    if not CHROMA_AVAILABLE:
        raise ImportError("langchain-chroma 및 langchain-google-genai 패키지가 필요합니다.")
    Path(persist_dir).mkdir(parents=True, exist_ok=True)
    embeddings = _get_embeddings()
    if not documents:
        return Chroma(persist_directory=persist_dir, embedding_function=embeddings)
    return Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_dir,
    )


def add_web_pages_json_to_chroma(json_path: str, persist_dir: str = "./chroma_db") -> Any:
    """JSON 파일 → Document 변환 → 청킹 → Chroma DB 적재 파이프라인"""
    docs = web_page_json_to_documents(json_path)
    chunks = split_documents(docs)
    return documents_to_chroma(chunks, persist_dir=persist_dir)


def retrieve(query: str, persist_dir: str = "./chroma_db", k: int = 5) -> List[Document]:
    """저장된 Chroma DB를 로드해 vectorstore.as_retriever(search_kwargs={'k': 5})로 검색"""
    if not CHROMA_AVAILABLE or not Path(persist_dir).exists():
        return []
    try:
        embeddings = _get_embeddings()
        vectorstore = Chroma(
            persist_directory=persist_dir,
            embedding_function=embeddings,
        )
        retriever = vectorstore.as_retriever(search_kwargs={"k": k})
        return retriever.invoke(query)
    except Exception as e:
        print(f"[tools.retrieve] Chroma 검색 중 오류: {e}")
        return []


if __name__ == "__main__":
    print("tools.py loaded. TAVILY_AVAILABLE=", TAVILY_AVAILABLE, "CHROMA_AVAILABLE=", CHROMA_AVAILABLE)
