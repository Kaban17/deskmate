import json
import math

import httpx
import pytest

from deskmate.rag.chunker import chunk_markdown
from deskmate.rag.embedder import EmbeddingError, FakeEmbedder, HTTPEmbedder
from deskmate.rag.sparse import SparseEncoder


def test_chunk_markdown_splits_by_headings_and_preserves_metadata():
    doc = (
        "# Отпуска\n\n"
        "## Ежегодный отпуск\n\n"
        "28 календарных дней в год.\n\n"
        "## Больничный\n\n"
        "3 оплачиваемых sick days.\n"
    )
    chunks = chunk_markdown("vacation.md", doc, max_chars=800, overlap=100)
    assert len(chunks) == 2
    assert chunks[0].title == "Отпуска"
    assert chunks[0].section == "Ежегодный отпуск"
    assert chunks[0].source == "vacation.md"
    assert "28 календарных дней" in chunks[0].content
    assert chunks[1].section == "Больничный"
    assert chunks[0].id != chunks[1].id
    # Deterministic across runs
    assert [c.id for c in chunks] == [
        c.id for c in chunk_markdown("vacation.md", doc, max_chars=800, overlap=100)
    ]


def test_chunk_markdown_splits_oversized_section_with_overlap():
    p1 = "Абзац первый " + ("текст " * 30)
    p2 = "Абзац второй " + ("слова " * 30)
    p3 = "Абзац третий " + ("данные " * 30)
    doc = f"# Документ\n\n## Длинный раздел\n\n{p1}\n\n{p2}\n\n{p3}\n"
    chunks = chunk_markdown("long.md", doc, max_chars=260, overlap=40)
    assert len(chunks) >= 3
    assert all(c.section == "Длинный раздел" for c in chunks)
    assert all(c.title == "Документ" for c in chunks)


async def test_http_embedder_prefixes_and_orders_by_index():
    seen_payloads = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_payloads.append(body)
        data = [
            {"index": i, "embedding": [float(i + 1), 0.5]}
            for i in reversed(range(len(body["input"])))
        ]
        return httpx.Response(200, json={"data": data})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport, base_url="http://embedder") as client:
        emb = HTTPEmbedder(
            "http://embedder", model="intfloat/multilingual-e5-small", dimension=2, client=client
        )
        docs = await emb.embed_documents(["первый", "второй"])
        q = await emb.embed_query("вопрос")

    assert seen_payloads[0]["input"] == ["passage: первый", "passage: второй"]
    assert seen_payloads[1]["input"] == ["query: вопрос"]
    assert docs == [[1.0, 0.5], [2.0, 0.5]]
    assert q == [1.0, 0.5]


async def test_http_embedder_wraps_errors():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="overloaded")

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport, base_url="http://embedder") as client:
        emb = HTTPEmbedder("http://embedder", model="m", dimension=2, client=client)
        with pytest.raises(EmbeddingError):
            await emb.embed_query("hi")


async def test_fake_embedder_is_deterministic_and_unit_length():
    emb = FakeEmbedder(dimension=32)
    v1 = await emb.embed_query("отпуск 28 дней")
    v2 = await emb.embed_query("отпуск 28 дней")
    v3 = await emb.embed_query("vpn wireguard пароль")
    assert v1 == v2
    assert len(v1) == 32
    assert math.isclose(math.sqrt(sum(x * x for x in v1)), 1.0, rel_tol=1e-5)
    assert v1 != v3


def test_sparse_encoder_handles_cyrillic_stopwords_and_empty_input():
    enc = SparseEncoder()
    v1 = enc.encode("Как подключить VPN WireGuard и VPN в офисе?")
    v2 = enc.encode("vpn wireguard")
    assert v1.indices and all(0 <= idx < 2**31 for idx in v1.indices)
    assert len(v1.indices) == len(v1.values)
    # Overlapping terms share indices
    assert set(v2.indices).issubset(set(v1.indices))
    # Stopwords / punctuation only -> empty sparse vector
    empty = enc.encode("... и в на !")
    assert empty.indices == [] and empty.values == []


def test_chunk_markdown_ignores_headings_inside_fenced_code_blocks_and_avoids_duplicate_tail():
    doc = (
        "# Инструкция\n\n## Настройка\n\n```bash\n# Это комментарий, а не заголовок\necho ok\n```\n"
    )
    chunks = chunk_markdown("guide.md", doc, max_chars=800, overlap=100)
    assert len(chunks) == 1
    assert chunks[0].section == "Настройка"
    assert "# Это комментарий" in chunks[0].content

    # Long single paragraph: len=140, max_chars=80, overlap=12 -> step=68
    # Slices should be [0:80] and [68:140] (no redundant [136:140] micro-chunk).
    long_doc = "# Док\n\n## Раздел\n\n" + ("a" * 140)
    long_chunks = chunk_markdown("long.md", long_doc, max_chars=80, overlap=12)
    assert len(long_chunks) == 2


async def test_http_embedder_rejects_wrong_dimension_and_checks_health():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}]})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport, base_url="http://embedder") as client:
        emb = HTTPEmbedder("http://embedder", model="m", dimension=2, client=client)
        assert await emb.health_check() is True
        with pytest.raises(EmbeddingError, match="dimension"):
            await emb.embed_query("hi")
