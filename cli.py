"""CLI RAG-агента: Pinecone, поиск, индексация URL, чат."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, cast

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_agent import (
    RAGAgent,
    RAGAgentConfig,
    configure_logging,
    external_api_request,
    ingest_url_into_vector_store,
    logger,
    make_vector_store,
)


def _default_test_query() -> str:
    return os.environ.get(
        "RAG_TEST_QUERY",
        "Что такое retrieval augmented generation?",
    )


def _build_chat_model(cfg: RAGAgentConfig):
    llm_kwargs: dict[str, Any] = {
        "model_provider": "openai",
        "api_key": cfg.openai_api_key,
        "temperature": 0,
    }
    if cfg.openai_base_url:
        llm_kwargs["base_url"] = cfg.openai_base_url
    return init_chat_model(cfg.chat_model, **llm_kwargs)


def _translate_to_russian(text: str, cfg: RAGAgentConfig) -> str:
    """Перевод через настроенный в .env чат-модель (OpenAI-совместимый API)."""
    max_chars = int(os.environ.get("CLI_TRANSLATE_MAX_CHARS", "12000"))
    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n[... текст обрезан для перевода ...]"

    model = _build_chat_model(cfg)
    resp = model.invoke(
        [
            SystemMessage(
                content=(
                    "Ты переводчик. Переведи весь следующий текст на русский язык. "
                    "Сохраняй абзацы и списки. Не комментируй задачу и не пиши вводных "
                    "фраз вроде «Вот перевод» — только переведённый текст."
                ),
            ),
            HumanMessage(content=text),
        ],
    )
    if isinstance(resp, AIMessage):
        c = resp.content
        if isinstance(c, str):
            return c
        if isinstance(c, list):
            texts: list[str] = []
            for block in c:
                if isinstance(block, dict) and block.get("type") == "text":
                    texts.append(str(block.get("text", "")))
            return "".join(texts) if texts else str(c)
    content = getattr(resp, "content", resp)
    return content if isinstance(content, str) else str(content)


def _add_api_translate_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--no-translate",
        action="store_true",
        help="Показать только ответ API без перевода",
    )
    p.add_argument(
        "--original",
        action="store_true",
        help="Вместе с переводом вывести и исходный текст",
    )


def cmd_api_horses(args: argparse.Namespace) -> int:
    raw = cast(str, external_api_request.invoke({"service": "horses", "path": "breeds"}))
    if args.no_translate:
        print(raw)
        return 0
    cfg = RAGAgentConfig.from_env()
    if args.original:
        print("--- Ответ API (оригинал) ---")
        print(raw)
        print()
    print("--- Перевод (RU) ---")
    print(_translate_to_russian(raw, cfg))
    return 0


def cmd_api_wikipedia(args: argparse.Namespace) -> int:
    title = args.title.strip()
    raw = cast(
        str,
        external_api_request.invoke({"service": "wikipedia", "path": title}),
    )
    if args.no_translate:
        print(raw)
        return 0
    cfg = RAGAgentConfig.from_env()
    if args.original:
        print("--- Ответ API (оригинал) ---")
        print(raw)
        print()
    print("--- Перевод (RU) ---")
    print(_translate_to_russian(raw, cfg))
    return 0


def cmd_ping(args: argparse.Namespace) -> int:
    cfg = RAGAgentConfig.from_env()
    store = make_vector_store(cfg)
    q = args.query
    hits = store.similarity_search(q, k=1)
    print(f"Индекс Pinecone: {cfg.pinecone_index_name!r}")
    print(f"Запрос: {q!r}")
    print(f"Связь с хранилищем: OK (документов в ответе: {len(hits)}).")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    cfg = RAGAgentConfig.from_env()
    store = make_vector_store(cfg)
    docs = store.similarity_search(args.query, k=args.k)
    if not docs:
        print("Ничего не найдено.")
        return 0
    for i, d in enumerate(docs, 1):
        src = d.metadata.get("source", "?")
        print(f"--- [{i}] source={src!r}")
        print(d.page_content)
        print()
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    cfg = RAGAgentConfig.from_env()
    store = make_vector_store(cfg)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )
    total_chunks = 0
    for url in args.urls:
        result = ingest_url_into_vector_store(
            url,
            vector_store=store,
            text_splitter=splitter,
        )
        print(
            f"{result.url}: docs={result.source_documents}, "
            f"chunks={result.chunks_indexed}",
        )
        total_chunks += result.chunks_indexed
    print(f"Всего чанков добавлено: {total_chunks}")
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    agent = RAGAgent(RAGAgentConfig.from_env())
    text = agent.chat(args.message, thread_id=args.thread)
    print(text)
    return 0


def cmd_repl(args: argparse.Namespace) -> int:
    agent = RAGAgent(RAGAgentConfig.from_env())
    print("RAG CLI. Выход: /exit или Ctrl+D (Ctrl+Z Enter в Windows).")
    tid = args.thread
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            print()
            break
        if not line:
            continue
        if line in ("/exit", "/quit"):
            break
        try:
            print(agent.chat(line, thread_id=tid))
        except Exception as e:
            logger.exception("Ошибка в chat")
            print(f"Ошибка: {e}", file=sys.stderr)
        print()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rag-agent",
        description="Доступ к векторному хранилищу Pinecone и агенту RAG.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    ping = sub.add_parser(
        "ping",
        help="Проверить подключение к Pinecone (эмбеддинг + similarity_search, k=1)",
    )
    ping.add_argument(
        "--query",
        "-q",
        default=_default_test_query(),
        help="Тестовая строка поиска",
    )
    ping.set_defaults(_run=cmd_ping)

    search = sub.add_parser("search", help="Семантический поиск по индексу без LLM")
    search.add_argument("query", help="Текст запроса")
    search.add_argument("-k", type=int, default=4, help="Число результатов (по умолчанию 4)")
    search.set_defaults(_run=cmd_search)

    ingest_ps = sub.add_parser(
        "ingest",
        help="Загрузить URL: парсинг, чанки, эмбеддинги, запись в Pinecone",
    )
    ingest_ps.add_argument("urls", nargs="+", help="Один или несколько URL")
    ingest_ps.set_defaults(_run=cmd_ingest)

    chat_ps = sub.add_parser("chat", help="Один вопрос агенту (LLM + tools + Pinecone)")
    chat_ps.add_argument(
        "-m",
        "--message",
        required=True,
        help="Сообщение пользователя",
    )
    chat_ps.add_argument(
        "--thread",
        default="cli",
        help="Идентификатор потока диалога для памяти агента",
    )
    chat_ps.set_defaults(_run=cmd_chat)

    repl_ps = sub.add_parser(
        "repl",
        help="Интерактивный режим: много сообщений с тем же thread_id",
    )
    repl_ps.add_argument("--thread", default="cli", help="Идентификатор потока")
    repl_ps.set_defaults(_run=cmd_repl)

    api_ps = sub.add_parser(
        "api",
        help="Запрос к открытому HTTP API (Wikipedia) и перевод ответа на русский",
    )
    api_sub = api_ps.add_subparsers(dest="api_target", required=True)

    api_horses = api_sub.add_parser(
        "horses",
        help="Сводка по списку пород лошадей (en.wikipedia, REST)",
    )
    _add_api_translate_flags(api_horses)
    api_horses.set_defaults(_run=cmd_api_horses)

    api_wiki = api_sub.add_parser(
        "wikipedia",
        aliases=["wiki"],
        help="Сводка статьи по заголовку en.wikipedia",
    )
    api_wiki.add_argument("title", help="Заголовок страницы (например Thoroughbred)")
    _add_api_translate_flags(api_wiki)
    api_wiki.set_defaults(_run=cmd_api_wikipedia)

    return p


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args._run(args)
    except ValueError as e:
        print(f"Ошибка конфигурации: {e}", file=sys.stderr)
        return 2
    except Exception as e:
        logger.exception("CLI")
        print(f"Ошибка: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
