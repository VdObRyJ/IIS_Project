"""
ingest.py — сбор исходных данных и наполнение векторного индекса.

ПРАКТИКА 2. Что делает студент:
  1. clean_text()  — предварительная очистка: переносы, колонтитулы, мусорные пробелы
  2. chunk_text()  — нарезка на чанки фиксированного размера с перекрытием
  3. detect_category() — рубрикация чанка; словарь рубрик задаёте вы под свой домен

  4. черновик gold_dataset.json — 5 вопросов с указанием файлов-источников

Готово и трогать не нужно: обход data/raw/, чтение PDF и TXT, запись в ChromaDB,
замер hit-rate в evaluate_retrieval().

Каждый запуск пересобирает индекс с нуля — коллекция очищается перед наполнением.
Поэтому при подборе параметров достаточно поправить CHUNK_SIZE или CHUNK_OVERLAP
в config.py и запустить ingest.py снова: удалять data/chroma/ руками не нужно.

Критерии приёмки:
  - python ingest.py отрабатывает без ошибок, коллекция непуста
  - у каждого чанка заполнены source, page и category; пустых category нет
  - поиск с фильтром по category возвращает чанки только этой категории
  - в gold_dataset.json не меньше 5 вопросов; expected_sources заполнено у всех,
    кроме вопроса типа out_of_scope, у которого оно пусто по определению
  - показаны не менее двух замеров с разными CHUNK_SIZE / CHUNK_OVERLAP,
    в каждом сняты hit-rate@k и hit-rate@1, и выбор итоговых значений объяснён
    числом из таблицы, а не вкусом
  - провизорное число метрики из П1 отработано в README: изменено с объяснением
    либо оставлено как цель с названной причиной промаха
  - корпус закоммичен в data/raw/, имена файлов совпадают со списком источников
    в README.md
  - CHUNK_SIZE и CHUNK_OVERLAP берутся из config.py, а не зашиты в код

Про метрику. hit-rate@k отвечает на один вопрос: попал ли фрагмент с ответом
в первые k результатов. Считается механически, сверкой поля source с ожидаемым —
ни модели, ни судьи для этого не нужно, поэтому мерить можно уже здесь, на П2.
Не путайте её с Context Precision из триады RAG: та оценивает, насколько найденное
относится к делу, её считает LLM-судья, и появляется она только на П6. В плане
дисциплины обе назывались «точностью извлечения контекста», хотя это разные вещи.

Запуск:
    python ingest.py          # проиндексировать и сразу замерить
    python ingest.py --eval   # только замер, без переиндексации
"""

import hashlib
import html
import re
from pathlib import Path

import config


# --- Читатели форматов: готовы ---

def read_txt(path: Path) -> list[tuple[int, str]]:
    """Возвращает [(номер страницы, текст)]. У TXT страниц нет, поэтому страница 0."""
    return [(0, path.read_text(encoding="utf-8", errors="ignore"))]


def read_pdf(path: Path) -> list[tuple[int, str]]:
    """Возвращает [(номер страницы, текст)] — постранично, чтобы метаданное page было честным."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]


READERS = {".txt": read_txt, ".md": read_txt, ".pdf": read_pdf}


# --- Ваша часть (П2) ---

def clean_text(text: str) -> str:
    """Убрать артефакты извлечения, сохранив нумерацию пунктов и полей."""
    text = html.unescape(text).replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\xa0", " ").replace("\u200b", "")
    text = re.sub(r"\xad[ \t]*\n[ \t]*", "", text).replace("\xad", "")
    # В правилах номер страницы напечатан первой строкой, включая пустые поля.
    text = re.sub(r"\A\s*\d{1,3}[ \t]*\n", "", text, count=1)
    # Из оглавления удаляем строки с лидерами и номерами страниц.
    text = re.sub(r"(?m)^.*\.{4,}[ \t]*\d+[ \t]*$", "", text)
    text = re.sub(r"(?im)^[ \t]*оглавление[ \t]*$", "", text)
    # В этих составных словах дефис является частью написания.
    text = re.sub(r"(?i)\b(дорожно|транспортно|гражданско|купли|приема|приёма)"
                  r"-[ \t]*\n[ \t]*(?=[а-яё])", r"\1-", text)
    text = re.sub(r"(?<=[а-яёА-ЯЁ])-[ \t]*\n[ \t]*(?=[а-яё])", "", text)
    text = re.sub(r"[ \t]+([,;:])", r"\1", text)
    return " ".join(text.split())


def chunk_text(text: str, size: int = config.CHUNK_SIZE,
               overlap: int = config.CHUNK_OVERLAP) -> list[str]:
    """Окна в символах. Последнее окно заканчивается вместе с текстом."""
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Требуется size > 0 и 0 <= overlap < size")
    if not text.strip():
        return []
    chunks = []
    for start in range(0, len(text), size - overlap):
        chunks.append(text[start:start + size])
        if start + size >= len(text):
            break
    return chunks


_CATEGORY_PATTERNS = {
    "deadlines": re.compile(
        r"\b(?:в течение|не позднее|по истечении|со дня|с момента|"
        r"в срок|срок рассмотрения|срок выплаты|рабочих дн|календарных дн)"),
    "refusal": re.compile(
        r"\b(?:вправе отказать в выплате|отказ\w* в (?:выплате|возмещении)|"
        r"не признаются страховыми|не является страховым случаем|"
        r"не включены в застрахованные риски|не подлеж\w* возмещению|"
        r"освобождается от выплаты|исключени\w* из (?:покрытия|страхов))"),
    "documents": re.compile(
        r"\b(?:документ\w*|бланк\w*|удостоверени\w*|справк\w*|"
        r"доверенност\w*|извещени\w*|протокол\w*|свидетельств\w*)"),
}


def detect_category(text: str, source: str) -> str:
    """Назначить одну основную рубрику для фильтра поиска."""
    if Path(source).name.casefold() == "reso-kasko-claim-form.pdf":
        return "documents"
    text = text.casefold()
    # Срок подачи документов и исключение из покрытия важнее упоминания бланка.
    if source == "reso-kasko-rules-2025-02-03.pdf" and re.match(r"^4\.2\.", text):
        return "refusal"
    for category, pattern in _CATEGORY_PATTERNS.items():
        if pattern.search(text):
            return category
    return "steps"


def rule_chunks(pages: list[tuple[int, str]]):
    """Собрать пункты через разрыв страницы, затем нарезать длинные пункты."""
    from bisect import bisect_right

    parts = []
    offsets = []
    numbers = []
    boundaries = [0]
    cursor = 0
    # Пункт начинается с новой строки. Ссылка на пункт внутри строки его не открывает.
    clause_start = re.compile(r"^\s*\d{1,2}(?:\.\d+){0,3}\.\s+\S")
    for page, raw in pages:
        # Удаляем номер до деления на блоки, сохраняя реальные номера страниц.
        raw = re.sub(r"\A\s*\d{1,3}[ \t]*\n", "", raw, count=1)
        lines = raw.splitlines()
        starts = [i for i, line in enumerate(lines)
                  if clause_start.match(line) and not re.search(r"\.{4,}", line)]
        for first, last in zip([0, *starts], [*starts, len(lines)]):
            part = clean_text("\n".join(lines[first:last]))
            if not part:
                continue
            if first in starts and cursor:
                boundaries.append(cursor)
            offsets.append(cursor)
            numbers.append(page)
            parts.append(part)
            cursor += len(part) + 1

    document = " ".join(parts)
    for begin, end in zip(boundaries, [*boundaries[1:], len(document)]):
        clause = document[begin:end].rstrip()
        # У подпунктов 4.2 основание исключения задано родительским заголовком.
        exclusion = re.match(r"^4\.2(?:\.|\s)", clause)
        for i, chunk in enumerate(chunk_text(clause)):
            start = begin + i * (config.CHUNK_SIZE - config.CHUNK_OVERLAP)
            first_page = numbers[bisect_right(offsets, start) - 1]
            last_page = numbers[bisect_right(offsets, start + len(chunk) - 1) - 1]
            category = "refusal" if exclusion else detect_category(chunk, "")
            yield first_page, last_page, chunk, category


def document_chunks(path: Path):
    pages = READERS[path.suffix.lower()](path)
    if path.name == "reso-kasko-rules-2025-02-03.pdf":
        yield from rule_chunks(pages)
    else:
        for page, raw in pages:
            for chunk in chunk_text(clean_text(raw)):
                yield page, page, chunk, detect_category(chunk, path.name)


# --- Сборка индекса: готова ---

BATCH_SIZE = 256


def _flush(collection, batch: dict) -> None:
    """Записать накопленные чанки одной операцией и очистить пачку."""
    if batch:
        ids = list(batch)
        collection.upsert(
            ids=ids,
            documents=[batch[i][0] for i in ids],
            metadatas=[batch[i][1] for i in ids],
        )
        batch.clear()


def ingest() -> int:
    """Обходит исходные данные, нарезает и складывает в ChromaDB. Возвращает число чанков.

    Индекс собирается заново с нуля: коллекция очищается перед наполнением.
    Иначе после смены CHUNK_SIZE в коллекции остались бы чанки предыдущей
    нарезки, и hit-rate замерялся бы по смеси двух — молча, без ошибки.
    """
    collection = config.reset_collection()
    total = 0

    # README.md отсеивается намеренно: это шаблонная заглушка каталога,
    # а не документ предметной области. Без отсева она попадает в индекс
    # и выдаётся поиском как знание.
    files = [p for p in config.RAW_DIR.rglob("*")
             if p.suffix.lower() in READERS and p.name != "README.md"]
    if not files:
        raise SystemExit(f"В {config.RAW_DIR} нет файлов .txt/.md/.pdf — положите исходные данные (П2).")

    # Чанки копятся и пишутся в коллекцию пачками: модель эмбеддингов на CPU
    # обрабатывает пачку в разы быстрее, чем те же чанки по одному. Словарь
    # по id сохраняет прежнее поведение: одинаковый текст даёт один чанк.
    batch: dict[str, tuple[str, dict]] = {}

    for path in files:
        for page, page_end, chunk, category in document_chunks(path):
            # id детерминированный: одинаковый текст даёт один и тот же чанк,
            # поэтому дубли не возникают даже внутри одного прогона
            chunk_id = hashlib.sha1(
                f"{path.name}:{page}:{chunk}".encode("utf-8")
            ).hexdigest()
            batch[chunk_id] = (chunk, {
                "source": path.name,
                "page": page,
                "page_end": page_end,
                "category": category,
            })
            total += 1

            if len(batch) >= BATCH_SIZE:
                _flush(collection, batch)

    _flush(collection, batch)
    return total


# --- Замер качества поиска: готов ---

def evaluate_retrieval(k: int = config.TOP_K) -> float:
    """hit-rate@k по черновику Gold Dataset. Готово, менять не нужно.

    Для каждого вопроса выполняется поиск и проверяется, попал ли в первые k
    результатов хотя бы один чанк из ожидаемых источников.

    Вопросы с пустым expected_sources пропускаются: это проверка отказа отвечать,
    а она требует LLM и меряется на П6, а не здесь.

    Обращается к коллекции напрямую, а не через MCP: на П2 оркестратора ещё нет.
    """
    import json

    dataset_path = Path(__file__).parent / "gold_dataset.json"
    cases = [c for c in json.loads(dataset_path.read_text(encoding="utf-8"))
             if c.get("expected_sources")]

    if not cases:
        print("В gold_dataset.json нет вопросов с expected_sources — замерять нечего (П2).")
        return 0.0

    collection = config.get_collection()
    hits = 0

    print(f"\nhit-rate@{k}  |  чанк {config.CHUNK_SIZE}, overlap {config.CHUNK_OVERLAP}")
    for case in cases:
        result = collection.query(query_texts=[case["question"]], n_results=k)
        found = {(m or {}).get("source", "") for m in (result.get("metadatas") or [[]])[0]}
        hit = bool(found & set(case["expected_sources"]))
        hits += hit
        print(f"  [{'+' if hit else '-'}] {case['question'][:70]}")
        if not hit:
            print(f"      ожидалось: {case['expected_sources']}, найдено: {sorted(found)}")

    rate = hits / len(cases)
    print(f"\nhit-rate@{k} = {rate:.0%}  ({hits} из {len(cases)})")
    skipped = len(json.loads(dataset_path.read_text(encoding="utf-8"))) - len(cases)
    if skipped:
        print(f"Пропущено вопросов без expected_sources: {skipped} — они меряются на П6.")
    return rate


if __name__ == "__main__":
    import sys

    if "--eval" not in sys.argv:
        count = ingest()
        print(f"Индекс пересобран заново. Проиндексировано чанков: {count}")
        print(f"Всего в коллекции: {config.get_collection().count()}")

    evaluate_retrieval()
