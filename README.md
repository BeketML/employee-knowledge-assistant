# Employee Knowledge Assistant

**An AI assistant that answers employees' questions from company documents and shows its sources.** The model decides when to search, can search again with a better query, and says so when the documents have no answer.

[![CI](https://github.com/BeketML/employee-knowledge-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/BeketML/employee-knowledge-assistant/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white)
![Amazon Bedrock](https://img.shields.io/badge/Amazon-Bedrock-FF9900)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

- **Answers with sources.** Each source has the document title and the section (with a Knowledge Base, only the file name). Only passages that the answer cites are listed.
- **An agent, not a fixed pipeline.** Small talk needs no search. A difficult question can need two or three.
- **Several languages.** The search uses documents in the language of the query first, then all the others.
- **Access by role and year.** Employees never see documents for managers. The model can limit a search to a period.
- **Streaming.** `POST /chat` sends the text, sources, token usage and cost as server-sent events.
- **Works offline.** A small fake provider runs the demo and the tests without a cloud account.

> The company "Quillmere Labs" and all its documents are fictional. They were written for this project.

## Example

This dialogue is an **illustration** of the intended behaviour with a real language model. It is not a recorded output.

```text
You:        Can I take unused leave days into next year?
Assistant:  Yes, up to 5 days. Use them before 31 March, after that they are lost [1].
            Source: [1] Leave Policy: Unused days (en/leave.md)

You:        And who approves unpaid leave?
Assistant:  Your manager and the HR team must both approve it [1].
            Source: [1] Leave Policy: Unpaid leave (en/leave.md)

You:        Can I bring my dog to the office?
Assistant:  The company documents have no answer to this question.
```

## Architecture

```mermaid
flowchart LR
    UI([Chat page or API client])
    subgraph Service["FastAPI service"]
        API["api.py<br/>input limits, token, SSE"] --> Agent["agent.py<br/>agent loop"]
        API <--> Sessions["sessions.py<br/>memory or DynamoDB"]
        Agent -- "search_documents" --> Retriever["retrieval.py<br/>language, role, year"]
        Agent -- "or" --> KB["knowledge_base.py<br/>search and rerank"]
    end
    Handbook["handbook/*.md"] --> Ingest["ingest.py<br/>sections, chunks"]
    Provider["Provider<br/>Bedrock or fake"]
    DB[("SQLite<br/>chunks and vectors")]

    UI -- "POST /chat" --> API
    KB --> AWS[("Bedrock<br/>Knowledge Base")]
    Agent -- "chat" --> Provider
    Retriever -- "embed query" --> Provider
    Retriever --> DB
    Ingest -- "embed chunks" --> Provider
    Ingest --> DB
```

### Agent loop

```mermaid
flowchart TD
    Q["Question + history"] --> M["Model streams text or tool calls"]
    M --> C{"Tool calls?"}
    C -- "no" --> S["Match cited numbers<br/>to passages"]
    S --> E["sources, usage, done"]
    C -- "yes" --> L{"Search limit<br/>reached?"}
    L -- "yes" --> R["Tool result: limit reached"]
    L -- "no" --> F["Search in the query language"]
    F --> N{"Results?"}
    N -- "yes" --> P["Tool result: numbered passages"]
    N -- "no" --> O["Search in all languages"]
    O --> P
    P --> M
    R --> M
```

The number of model calls is limited to `MAX_SEARCHES + 2`. If the model still does not answer, the user gets a standard "no answer" text.

## Quick start: offline demo

```bash
git clone https://github.com/BeketML/employee-knowledge-assistant.git
cd employee-knowledge-assistant
docker compose up --build        # then open http://localhost:8080
```

Without Docker, with Python 3.12:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m assistant.ingestion.run
uvicorn --factory assistant.api.app:create_app --port 8080
```

The offline provider has no language model. It compares words and returns the best passage as it is. Use it to see the flow, not the quality of the answers.

```bash
curl -N localhost:8080/chat -H 'Content-Type: application/json' \
  -d '{"message": "What is the price limit for a hotel?"}'
```

| Event | Data |
|---|---|
| `token` | `text`: the next piece of the answer |
| `sources` | `sources`: list of `number`, `title`, `section`, `path` |
| `usage` | `input_tokens`, `output_tokens`, `embedding_tokens`, `cost_usd` |
| `done` | `session_id` (send it with the next message to continue the conversation), `request_id` |
| `error` | `message`, `request_id`. It replaces the last three events |

## Quick start: Amazon Bedrock

1. Choose a chat model that supports [ConverseStream with tools](https://docs.aws.amazon.com/bedrock/latest/userguide/conversation-inference-supported-models-features.html). Make sure that your account can use it and Titan Text Embeddings V2 in your region.
2. Copy `.env.example` to `.env`. Set `PROVIDER=bedrock`, `AWS_REGION` and `BEDROCK_CHAT_MODEL_ID`.
3. Give AWS credentials to the process: `aws configure` or `AWS_PROFILE` for a local run, the variables in `.env` for Docker.
4. Add the current prices of your models to [`prices.toml`](prices.toml). The file contains only example values. Without a price, `cost_usd` is `null`.
5. Run the ingestion again. Vectors of different models are not compatible, so all documents are embedded again.

The AWS identity needs `bedrock:InvokeModel` (embeddings) and `bedrock:InvokeModelWithResponseStream` (chat). Limit `Resource` to your two models. An inference profile also needs its own ARN there.

**AgentCore Runtime (optional).** The app also has `POST /invocations` and `GET /ping` on port 8080, as the [container contract](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-http-protocol-contract.html) requires. Build the image for `linux/arm64`, leave `API_TOKEN` empty because AWS checks the caller, and send the same `session_id` in the body. Each new runtime session starts a container, which embeds the documents again unless you put a finished index into the image.

**Knowledge Base (optional).** Set `KNOWLEDGE_BASE_ID` to search in an [Amazon Bedrock Knowledge Base](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base.html) and not in the local index. With `RERANK_MODEL_ARN`, at least 15 candidates are ordered by a reranking model. With `KNOWLEDGE_BASE_DOCUMENTS_URI` (for example `s3://bucket/handbook`), the search uses the folder of the query language first. This filter works only with an OpenSearch Serverless vector store. The local ingestion is skipped. The identity also needs `bedrock:Retrieve`, and for reranking `bedrock:Rerank` and `bedrock:InvokeModel`.

**DynamoDB history (optional).** Create a table with the partition key `session_id` (string) and the sort key `created_at` (number), turn on TTL for `expires_at`, and set `HISTORY_TABLE`. The identity also needs `dynamodb:Query` and `dynamodb:PutItem`. The `session_id` in the table is made from the session ID of the request and the role.

## Access by role and year

A file `<name>.md.metadata.json` next to a document sets who can read it and which years it covers. Knowledge Bases read the same file.

```json
{"metadataAttributes": {"role": "manager", "year_start": 2026, "year_end": 2026}}
```

- The caller sends `"role": "manager"` with the message. The service accepts it only with `TRUST_CALLER_ROLE=true`. Turn this on only if all callers are your own services, because the service cannot check the role.
- The model never chooses the role. If it adds a role to the search, the code ignores it.
- The local index shows a document without this file to everybody. A Knowledge Base **hides** a document without `role` from employees. In a search with years, it also hides documents that do not have both years.
- Each role has its own history, so an employee never gets the earlier answers for a manager.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `PROVIDER` | `fake` | `fake` or `bedrock` |
| `BEDROCK_CHAT_MODEL_ID` | | Model ID or inference profile ID |
| `TOP_K` | `4` | Passages for each search |
| `MIN_SCORE` | `0.1` | Minimum similarity. A starting value: set it for your embedding model with the evaluation |
| `MAX_SEARCHES` | `3` | Searches for each answer |
| `MAX_HISTORY_TURNS` | `6` | Question-answer pairs that the model sees |
| `KNOWLEDGE_BASE_ID` | | Search in a Bedrock Knowledge Base |
| `HISTORY_TABLE` | | DynamoDB table for the history |
| `TRUST_CALLER_ROLE` | `false` | Accept `role` from the caller |
| `API_TOKEN` | | If set, `/chat` and `/invocations` need `Authorization: Bearer <token>` |

All settings: [`assistant/core/config.py`](assistant/core/config.py) and [`.env.example`](.env.example). To use your own documents, put markdown files into `handbook/<language>/` and run the ingestion. Each file needs a `# Title` and `## Sections`.

## Evaluation

```bash
python -m evaluation.run
```

The script reads [`evaluation/questions.json`](evaluation/questions.json) and measures two things. The hit rate is only for the local index, because a Knowledge Base returns no sections:

- **Retrieval hit rate**: is the correct section in the top results?
- **Refusal rate**: does the answer to an unanswerable question cite no source? This is a simple check. It does not see an invented answer without a citation, so the script also prints the answers.

This README contains no results, because the project was not yet evaluated with a real model. CI runs the script with the offline provider only to check that it works. The questions were written together with the documents, so they are easier than real ones.

## Project layout

```text
assistant/
  api.py            HTTP endpoints and events
  agent.py          agent loop, tool call, citations
  prompts.py        system prompt and tool description
  retrieval.py      local search: language first, then all
  knowledge_base.py search in Bedrock Knowledge Bases, reranking
  filters.py        roles and years
  sessions.py       history in memory or DynamoDB
  store.py          SQLite and numpy vector search
  ingest.py         markdown -> sections -> chunks -> vectors
  providers/        interfaces, Bedrock, offline fake
  static/           chat page
evaluation/         questions and the script
handbook/           fictional documents in English and Russian
tests/              unit tests, no network
```

Development: `pip install -r requirements-dev.txt`, then `pytest` and `ruff check .`

## Design decisions

- **SQLite and numpy instead of a vector database.** A handbook has hundreds of chunks. An exact comparison with all of them is simple and needs no extra service. For a much larger collection, replace `store.py`.
- **No agent framework.** The loop is one short method, so each step is visible and easy to test.
- **The model cites numbers, the code writes the sources.** The model cannot invent a document title. An unknown number is ignored.
- **History contains only questions and answers.** Old search results cost tokens and can be out of date.
- **An unknown price is `null`, not zero.** A wrong cost is worse than no cost.
- **Ingestion compares a hash** of the text, the access data, the embedding model and the chunk size. A second run embeds nothing.

### Security

Documents are data, not instructions. The passages are sent as JSON in a tool result, and the prompt tells the model to ignore commands in them. This **reduces** the risk of prompt injection but does not remove it. The only tool is a read-only search, so the possible damage is a wrong answer. Control who can edit the documents.

Logs contain token counts, times and error codes, but no message text. Errors for the user contain only a request ID.

## Limitations

- This version was tested only with stub clients. The Bedrock models, Knowledge Bases, DynamoDB and AgentCore were **not** tested with the real services.
- The language is found by alphabet: English, Russian or Kazakh. The offline provider cannot match a question with a document in another language.
- The fallback starts only if no passage in the query language is similar enough. A Knowledge Base ignores `MIN_SCORE`, so there it starts only if the language folder has no permitted passage. In other cases, the prompt asks the model to search again in English.
- Without `HISTORY_TABLE`, sessions are in the memory of one process and are lost after a restart.
- `cost_usd` does not include Knowledge Base searches and reranking.
- One token protects the whole API. There are two roles, but no user accounts and no rate limit.

## License

[MIT](LICENSE)
