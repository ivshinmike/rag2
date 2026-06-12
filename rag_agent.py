"""RAG-агент: Pinecone, OpenAI (кастомный base_url), инструменты @tool, загрузка URL."""

from __future__ import annotations

import json
import logging
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from urllib.parse import quote

import httpx
from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig
from pydantic import SecretStr
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.memory import InMemorySaver
from pinecone import Pinecone

load_dotenv(Path(__file__).resolve().parent / ".env")

logger = logging.getLogger(__name__)

os.environ.setdefault(
    "USER_AGENT",
    "Mozilla/5.0 (compatible; RAGAgent/1.0)",
)


def configure_logging() -> None:
    """Настройка корневого логгера (формат, уровень из LOG_LEVEL или INFO)."""
    level_name = os.environ.get("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    if not logging.root.handlers:
        logging.basicConfig(level=level, format=fmt, datefmt="%Y-%m-%d %H:%M:%S")
    else:
        logging.getLogger().setLevel(level)


def _log_query_fragment(q: str, max_len: int = 200) -> str:
    if len(q) <= max_len:
        return q
    return f"{q[:max_len]}…"


# --- Внешний HTTP API (открытые эндпоинты) ---

WIKIMEDIA_USER_AGENT = (
    "RAGAgent/1.0 (Python httpx; educational RAG demo; https://wikimediafoundation.org/)"
)
HTTP_TIMEOUT = 30.0
_HORSE_BREEDS_MAX_CHARS = 12_000


def _wikipedia_summary_extract(page_title: str) -> str:
    """GET Wikipedia REST API v1: краткое описание страницы (открытый эндпоинт)."""
    slug = page_title.strip().replace(" ", "_")
    path_seg = quote(slug, safe="_:()%'!~*+")
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{path_seg}"
    headers = {
        "User-Agent": WIKIMEDIA_USER_AGENT,
        "Accept": "application/json",
    }
    with httpx.Client(timeout=HTTP_TIMEOUT, headers=headers, follow_redirects=True) as client:
        resp = client.get(url)
        resp.raise_for_status()
        try:
            data = resp.json()
        except json.JSONDecodeError as e:
            raise ValueError(f"Некорректный JSON: {e}") from e

    if data.get("type") == "disambiguation":
        return (
            f"Страница-неоднозначность «{data.get('title', page_title)}». "
            f"Откройте полную статью по ссылке: {data.get('content_urls', {}).get('desktop', {}).get('page', '')}"
        )

    title_out = data.get("title", page_title)
    extract_html = data.get("extract_html")
    extract = (data.get("extract") or "").strip()
    if extract_html and not extract:
        extract = re.sub(r"<[^>]+>", "", extract_html)
        extract = re.sub(r"\s+", " ", extract).strip()

    if not extract:
        desc = data.get("description", "")
        return (
            f"[{title_out}] нет вводного текста. Описание: {desc}"
            if desc
            else f"[{title_out}] пустой extract."
        )

    text = f"{title_out}:\n{extract}"
    if len(text) > _HORSE_BREEDS_MAX_CHARS:
        text = text[:_HORSE_BREEDS_MAX_CHARS] + "\n… (обрезано)"
    return text


@tool
def external_api_request(
    service: str,
    path: str,
    payload_json: str = "{}",
) -> str:
    """Выполняет GET к открытому API (без тела; payload_json для GET не используется).

    Пример: service=\"horses\", path=\"breeds\" — краткая сводка со страницы
    Wikipedia «List of horse breeds» (REST API v1 /page/summary).

    Другие комбинации пока не поддерживаются: вернётся подсказка.
    """
    logger.info(
        "external_api_request: service=%r path=%r",
        service,
        path,
    )
    if payload_json and payload_json.strip() not in ("", "{}"):
        logger.debug("external_api_request: payload_json игнорируется для GET: %s", payload_json)

    svc = service.strip().lower()
    pth = path.strip().strip("/").lower()

    if svc in ("horses", "horse") and pth in ("breeds", "breed", ""):
        try:
            body = _wikipedia_summary_extract("List_of_horse_breeds")
        except httpx.HTTPError as e:
            logger.exception("external_api_request: HTTP error")
            return f"Ошибка HTTP при запросе к Wikipedia: {e}"
        except (KeyError, TypeError, ValueError) as e:
            logger.exception("external_api_request: parse error")
            return f"Ошибка разбора ответа API: {e}"
        return (
            "Источник: en.wikipedia.org (REST v1 /page/summary), List of horse breeds.\n\n"
            + body
        )

    if svc in ("wikipedia", "wiki") and pth:
        title = path.strip().replace(" ", "_")
        try:
            body = _wikipedia_summary_extract(title)
        except httpx.HTTPError as e:
            return f"Ошибка HTTP: {e}"
        except (KeyError, TypeError, ValueError) as e:
            return f"Ошибка разбора ответа: {e}"
        return f"Источник: Wikipedia. Заголовок: {title!r}.\n\n{body}"

    return (
        "Неизвестный запрос. Примеры:\n"
        '- service=\"horses\", path=\"breeds\" — породы лошадей (Wikipedia);\n'
        '- service=\"wikipedia\", path=\"Title_Of_Page\" — вводный текст статьи по точному заголовку en.wikipedia.'
    )


URL_RE = re.compile(r"https?://[^\s\]\)\"'<>]+", re.IGNORECASE)
READ_INTENT_RE = re.compile(
    r"(прочитай|прочитать|страниц|ссылк|ссылка|открой|открыть|ознакомься"
    r"|посмотри|резюмируй|кратко\s+о|статья|пост|блог|"
    r"read(\s+this)?|summarize|fetch\s+url|parse\s+(the\s+)?page"
    r"|what'?s?\s+on\s+this\s+(page|site)|по\s+ссылке|открыть\s+страниц)",
    re.IGNORECASE,
)

SYSTEM_PROMPT = """You are a helpful assistant.

Tools:
- retrieve_knowledge: search the user's vector knowledge base (Pinecone). Use for factual questions about stored content.
- external_api_request: GET to open HTTP APIs. For horse breeds use service=horses, path=breeds (Wikipedia). For arbitrary en.wikipedia articles use service=wikipedia, path=Article_Title.

When you used retrieved context, ground your answer in it and mention the source URL/file when present in metadata."""


def extract_urls(text: str) -> list[str]:
    raw = URL_RE.findall(text)
    urls: list[str] = []
    for u in raw:
        u = u.rstrip(").,;\"'")
        if u not in urls:
            urls.append(u)
    return urls


def should_ingest_urls(message: str) -> tuple[bool, list[str]]:
    """Эвристика: явное намерение прочитать страницу, только URL(ы) или очень короткий контекст вокруг ссылки."""
    urls = extract_urls(message)
    if not urls:
        return False, []
    remainder = URL_RE.sub("", message).strip()
    only_links = len(remainder) == 0
    intent = READ_INTENT_RE.search(message) is not None
    brief_surrounding = (
        len(remainder) < 40
        and len(remainder.split()) <= 2
        and "?" not in remainder
    )
    return (intent or only_links or brief_surrounding), urls


@dataclass(frozen=True)
class UrlIngestResult:
    """Итог индексации одной веб-страницы."""

    url: str
    source_documents: int
    chunks_indexed: int


def ingest_url_into_vector_store(
    url: str,
    *,
    vector_store: PineconeVectorStore,
    text_splitter: RecursiveCharacterTextSplitter,
) -> UrlIngestResult:
    """Парсинг страницы (WebBaseLoader), разбиение на чанки, эмбеддинги и upsert в Pinecone.

    Эмбеддинги считаются внутри vector_store.add_documents через модель эмбеддингов
    векторного хранилища.
    """
    logger.info("ingest_url_into_vector_store: шаг 1/3 — загрузка и парсинг %s", url)
    loader = WebBaseLoader(web_paths=[url])
    documents = loader.load()
    if not documents:
        logger.warning("ingest_url_into_vector_store: пустой ответ загрузчика для %s", url)
        return UrlIngestResult(url=url, source_documents=0, chunks_indexed=0)

    for doc in documents:
        doc.metadata.setdefault("source", url)

    logger.info(
        "ingest_url_into_vector_store: шаг 2/3 — разбиение на чанки, исходных документов=%s",
        len(documents),
    )
    chunks = text_splitter.split_documents(documents)
    if not chunks:
        logger.warning("ingest_url_into_vector_store: после сплита нет чанков для %s", url)
        return UrlIngestResult(url=url, source_documents=len(documents), chunks_indexed=0)

    for i, ch in enumerate(chunks):
        ch.metadata.setdefault("source", url)
        ch.metadata["chunk_index"] = i

    logger.info(
        "ingest_url_into_vector_store: шаг 3/3 — эмбеддинг и запись в Pinecone, чанков=%s",
        len(chunks),
    )
    ids = [str(uuid.uuid4()) for _ in chunks]
    vector_store.add_documents(chunks, ids=ids)
    logger.info(
        "ingest_url_into_vector_store: готово url=%s chunks=%s",
        url,
        len(chunks),
    )
    return UrlIngestResult(
        url=url,
        source_documents=len(documents),
        chunks_indexed=len(chunks),
    )


@dataclass
class RAGAgentConfig:
    openai_api_key: str
    openai_base_url: str | None
    chat_model: str
    embedding_model: str
    pinecone_api_key: str
    pinecone_index_name: str
    chunk_size: int = 1000
    chunk_overlap: int = 200

    @classmethod
    def from_env(cls) -> RAGAgentConfig:
        key = os.environ.get("OPENAI_API_KEY", "")
        if not key:
            msg = "Задайте OPENAI_API_KEY"
            raise ValueError(msg)
        base = os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_API_BASE")
        pc_key = os.environ.get("PINECONE_API_KEY", "")
        if not pc_key:
            msg = "Задайте PINECONE_API_KEY"
            raise ValueError(msg)
        index = os.environ.get("PINECONE_INDEX", "")
        if not index:
            msg = "Задайте PINECONE_INDEX (имя индекса)"
            raise ValueError(msg)
        return cls(
            openai_api_key=key,
            openai_base_url=base,
            chat_model=os.environ.get("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
            embedding_model=os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            pinecone_api_key=pc_key,
            pinecone_index_name=index,
        )


def make_vector_store(config: RAGAgentConfig) -> PineconeVectorStore:
    """Pinecone + эмбеддинги без загрузки LLM (для проверки связи и чистого поиска)."""
    embeddings = OpenAIEmbeddings(
        model=config.embedding_model,
        api_key=SecretStr(config.openai_api_key),
        base_url=config.openai_base_url,
    )
    pc = Pinecone(api_key=config.pinecone_api_key)
    index = pc.Index(config.pinecone_index_name)
    return PineconeVectorStore(index=index, embedding=embeddings)


class RAGAgent:
    """Оркестрация RAG: Pinecone, агент с tools, загрузка веб-страниц по эвристике."""

    def __init__(self, config: RAGAgentConfig) -> None:
        self.config = config
        self.vector_store = make_vector_store(config)
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
        llm_kwargs: dict[str, Any] = {
            "model_provider": "openai",
            "api_key": config.openai_api_key,
            "temperature": 0,
        }
        if config.openai_base_url:
            llm_kwargs["base_url"] = config.openai_base_url
        self._model = init_chat_model(config.chat_model, **llm_kwargs)
        self._checkpointer = InMemorySaver()
        self._agent = create_agent(
            self._model,
            system_prompt=SYSTEM_PROMPT,
            tools=self._build_tools(),
            checkpointer=self._checkpointer,
        )
        logger.info(
            "RAGAgent готов: chat_model=%s embedding_model=%s pinecone_index=%s custom_base_url=%s",
            config.chat_model,
            config.embedding_model,
            config.pinecone_index_name,
            bool(config.openai_base_url),
        )

    def _build_tools(self) -> list:
        store = self.vector_store

        @tool
        def retrieve_knowledge(query: str) -> str:
            """Поиск по векторной базе (Pinecone) по смыслу запроса."""
            logger.info("tool retrieve_knowledge: %s", _log_query_fragment(query))
            docs = store.similarity_search(query, k=4)
            logger.info("retrieve_knowledge: получено фрагментов=%s", len(docs))
            if not docs:
                return "No matching documents in the knowledge base."
            parts = []
            for d in docs:
                src = d.metadata.get("source", "unknown")
                parts.append(f"Source: {src}\n{d.page_content}")
            return "\n\n---\n\n".join(parts)

        return [retrieve_knowledge, external_api_request]

    def similarity_search(self, query: str, k: int = 4) -> list[Document]:
        logger.debug(
            "similarity_search: k=%s query=%s",
            k,
            _log_query_fragment(query, max_len=500),
        )
        docs = self.vector_store.similarity_search(query, k=k)
        logger.debug("similarity_search: hits=%s", len(docs))
        return docs

    def ingest_url(self, url: str) -> int:
        """См. `ingest_url_into_vector_store`: парсинг → чанки → эмбеддинги → Pinecone."""
        result = ingest_url_into_vector_store(
            url,
            vector_store=self.vector_store,
            text_splitter=self._splitter,
        )
        return result.chunks_indexed

    def ingest_urls(self, urls: list[str]) -> int:
        logger.info("ingest_urls: всего URL=%s", len(urls))
        total = 0
        for u in urls:
            total += self.ingest_url(u)
        logger.info("ingest_urls: всего добавлено чанков=%s", total)
        return total

    def verify_vector_store_connection(self, test_query: str = "проверка подключения RAG") -> list[Document]:
        """Один запрос к Pinecone, чтобы убедиться, что индекс доступен."""
        logger.info(
            "verify_vector_store_connection: запрос=%s",
            _log_query_fragment(test_query),
        )
        hits = self.similarity_search(test_query, k=1)
        logger.info("verify_vector_store_connection: получено документов=%s", len(hits))
        return hits

    def chat(self, message: str, thread_id: str = "default") -> str:
        """Сообщение пользователя: при необходимости индексация URL, затем ответ агента."""
        ingest, urls = should_ingest_urls(message)
        logger.info(
            "chat: thread_id=%s индексация_url=%s urls=%s len_message=%s",
            thread_id,
            bool(ingest and urls),
            len(urls),
            len(message),
        )
        logger.debug("chat: превью сообщения=%s", _log_query_fragment(message, max_len=400))
        if ingest and urls:
            self.ingest_urls(urls)
            note = (
                "\n\n[Системное примечание: в векторную базу добавлены фрагменты со страниц: "
                + ", ".join(urls)
                + ". Используй retrieve_knowledge при ответе на вопрос пользователя.]"
            )
            augmented = message + note
        else:
            augmented = message

        invoke_config = cast(
            RunnableConfig,
            {"configurable": {"thread_id": thread_id}},
        )
        logger.debug("chat: вызов агента (invoke)")
        result = self._agent.invoke(
            {"messages": [{"role": "user", "content": augmented}]},
            config=invoke_config,
        )
        messages = result.get("messages", [])
        for m in reversed(messages):
            if isinstance(m, AIMessage):
                content = m.content
                if isinstance(content, str):
                    logger.debug("chat: ответ длиной %s символов", len(content))
                    return content
                if isinstance(content, list):
                    texts = []
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "text":
                            texts.append(block.get("text", ""))
                    out = "".join(texts) if texts else str(content)
                    logger.debug("chat: ответ (многоблочный) длиной %s символов", len(out))
                    return out
                out = str(content)
                logger.debug("chat: ответ длиной %s символов", len(out))
                return out
        logger.warning("chat: не найден AIMessage в результате, keys=%s", list(result.keys()))
        return str(result)


def run_connectivity_check() -> None:
    """Точка входа для быстрой проверки Pinecone (без обязательного вызова LLM)."""
    configure_logging()
    logger.info("Старт проверки подключения к векторному хранилищу")
    cfg = RAGAgentConfig.from_env()
    agent = RAGAgent(cfg)
    q = os.environ.get("RAG_TEST_QUERY", "Что такое retrieval augmented generation?")
    print(f"Тестовый запрос к векторному хранилищу: {q!r}")
    _hits = agent.verify_vector_store_connection(q)
    print("Подключение к Pinecone: OK (запрос выполнен, ответ может быть пустым).")
    logger.info("Проверка подключения завершена успешно")


if __name__ == "__main__":
    run_connectivity_check()
