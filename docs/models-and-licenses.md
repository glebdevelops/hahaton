# Используемые модели и лицензии

## Генеративная модель Qwen3-4B

- Идентификатор Ollama — `qwen3:4b`.
- Полный идентификатор Hugging Face — `Qwen/Qwen3-4B`.
- Заявленная лицензия — **Apache-2.0**. [Карточка Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B)
- Локальный запуск — Ollama. Команда загрузки — `ollama pull qwen3:4b`.
- Назначение — генерация ответов на естественном языке в диалоге с уточнениями. `OllamaChatProvider` передаёт вопрос и найденные фрагменты в локальный `POST /api/chat` сервера Ollama. Модель формирует черновик ответа с цитатами, а приложение проверяет их перед выдачей. Варианты уточнения подбирает планировщик диалога по результатам поиска.

## Embedding-модель Qwen3-Embedding-0.6B

- Идентификатор Ollama — `qwen3-embedding:0.6b`.
- Полный идентификатор Hugging Face — `Qwen/Qwen3-Embedding-0.6B`.
- Заявленная лицензия — **Apache-2.0**. [Карточка Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
- Локальный запуск — Ollama. Команда загрузки — `ollama pull qwen3-embedding:0.6b`.
- Назначение — построение векторов для фрагментов документов и поисковых запросов. `OllamaEmbeddingProvider` обращается к локальному `POST /api/embed`. Векторы фрагментов хранятся в SQLite и используются для семантического и гибридного поиска.

## Локальная эксплуатация и настройки

После загрузки моделей приложение может выполнять генерацию и строить embeddings через локальный сервис Ollama без платных внешних API. Фактический локальный запуск этих сборок в рамках обновления документации не выполнялся.

Настройки по умолчанию соответствуют `.env.example` и `app/core/config.py`.

| Переменная | Значение по умолчанию |
| --- | --- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` |
| `OLLAMA_CHAT_MODEL` | `qwen3:4b` |
| `OLLAMA_CHAT_TIMEOUT` | `60` секунд |
| `OLLAMA_CHAT_TEMPERATURE` | `0` |
| `OLLAMA_CHAT_NUM_CTX` | `8192` |
| `OLLAMA_CHAT_NUM_PREDICT` | `1200` |
| `AGENT_OLLAMA_URL` | `http://localhost:11434` |
| `AGENT_EMBEDDING_MODEL` | `qwen3-embedding:0.6b` |
| `AGENT_EMBEDDING_DIMENSION` | `1024` |
| `AGENT_EMBEDDING_TIMEOUT` | `10` секунд |
| `AGENT_EMBEDDING_BATCH_SIZE` | `16` |

## Фиксация загруженной сборки

После фактической загрузки и запуска Ollama запросите список локально установленных моделей. Для каждого точного тега перенесите в таблицу `digest` и `details.quantization_level` из соответствующей записи. [Документация Ollama по списку моделей](https://docs.ollama.com/api/tags)

```bash
curl -fsS http://localhost:11434/api/tags
```

| Тег Ollama | Digest | Квантование |
| --- | --- | --- |
| `qwen3:4b` | Заполнить после загрузки | Заполнить по данным Ollama |
| `qwen3-embedding:0.6b` | Заполнить после загрузки | Заполнить по данным Ollama |
