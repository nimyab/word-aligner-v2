# Word Alignment API

HTTP-сервис выравнивания слов исходного текста и перевода. Модель SimAlign
работает через CPU-сборку PyTorch, а API реализован на FastAPI.

## Локальный запуск

Нужен только установленный [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run uvicorn main:app --host 0.0.0.0 --port 8000
```

При первом запросе SimAlign скачает модель из Hugging Face. OpenAPI доступен по
адресу `http://localhost:8000/docs`, health check — `/health`.

## API

```bash
curl -X POST http://localhost:8000/v1/align \
  -H "Content-Type: application/json" \
  -d '{"source_text":"Hello, world!","target_text":"Привет, мир!"}'
```

Ответ:

```json
{
  "alignments": [
    {
      "src_word": "Hello",
      "target_word": "Привет",
      "src_start": 0,
      "src_end": 5,
      "target_start": 0,
      "target_end": 6
    }
  ]
}
```

`*_start` включается в диапазон, `*_end` не включается. Поэтому исходное слово
всегда можно получить как `text[start:end]`. Пунктуация не входит в токены;
апострофы и дефисы внутри слова сохраняются.

Длинные параллельные тексты автоматически делятся на пропорциональные блоки,
чтобы BERT не обрезал конец после своего лимита контекста. Для максимального
качества всё же лучше отправлять одну пару соответствующих предложений за
запрос: границы предложений надёжнее пропорционального деления абзацев.

## Проверки и Docker

```bash
uv run pytest
uv run ruff check .
docker build -t word-aligner .
docker run --rm -p 8000:8000 word-aligner
```

Полная проверка с загрузкой настоящей модели (обычные unit-тесты её не
скачивают):

```bash
RUN_MODEL_TESTS=1 uv run pytest tests/test_integration_simalign.py
```

Образ намеренно запускает один worker: каждый worker хранит отдельную копию
трансформера в памяти. Для нескольких реплик лучше масштабировать контейнеры
горизонтально. Кэш Hugging Face можно подключить как volume к
`/app/.cache/huggingface`.
