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
        API["api/<br/>input limits, token, SSE"] --> Agent["agent/<br/>agent loop, citations"]
        API <--> Sessions["history/<br/>memory or DynamoDB"]
        Agent -- "search_documents" --> Retriever["search/local.py<br/>language, role, year"]
        Agent -- "or" --> KB["search/knowledge_base.py<br/>search and rerank"]
    end
    Handbook["handbook/*.md"] --> Ingest["ingestion/<br/>sections, chunks"]
    Provider["providers/<br/>Bedrock or fake"]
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

The number of model calls is limited to `MAX_SEARCHES + 2`. If the model still does not answer, the user gets a standard "no answer" text. If the answer reaches `MAX_OUTPUT_TOKENS`, a note at its end says that it is not complete.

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
| `sources` | `sources`: list of `number`, `title`, `section`, `path`, and `url` if [source links](#quick-start-amazon-bedrock) are on |
| `usage` | `input_tokens`, `output_tokens`, `embedding_tokens`, `cost_usd` |
| `done` | `session_id` (send it with the next message to continue the conversation), `request_id` |
| `error` | `message`, `request_id`. It replaces the last three events |

## Quick start: Amazon Bedrock

1. Choose a chat model that supports [ConverseStream with tools](https://docs.aws.amazon.com/bedrock/latest/userguide/conversation-inference-supported-models-features.html). Make sure that your account can use it and Titan Text Embeddings V2 in your region.
2. Copy `.env.example` to `.env`. Set `PROVIDER=bedrock`, `AWS_REGION` and `BEDROCK_CHAT_MODEL_ID`.
3. Give AWS credentials to the process: `aws configure` or `AWS_PROFILE` for a local run, the variables in `.env` for Docker.
4. Add the current prices of your models to [`prices.toml`](prices.toml). The file contains only example values. Without a price, `cost_usd` is `null`.
5. **Check the access before the first start.** The command makes a few small paid calls and prints one line for each service that your settings use, with a hint for each failure. It prints no credentials.

   ```bash
   python -m scripts.check_bedrock                                       # local
   docker compose run --build --rm app python -m scripts.check_bedrock   # Docker
   ```

6. Run the ingestion again (Docker does it at each start). Vectors of different models are not compatible, so all documents are embedded again.
7. Run the [evaluation](#evaluation) and read the answers before you give the service to other people.

<details>
<summary>IAM policy example</summary>

Replace `REGION`, `ACCOUNT_ID` and the other names in capital letters, and delete the statements that you do not use. The wildcard region is there because an inference profile can send a request to another region. If you use no inference profile, delete its line.

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "Chat",
      "Effect": "Allow",
      "Action": "bedrock:InvokeModelWithResponseStream",
      "Resource": [
        "arn:aws:bedrock:*::foundation-model/CHAT_MODEL_ID",
        "arn:aws:bedrock:REGION:ACCOUNT_ID:inference-profile/INFERENCE_PROFILE_ID"
      ]
    },
    {
      "Sid": "EmbeddingsForTheLocalIndex",
      "Effect": "Allow",
      "Action": "bedrock:InvokeModel",
      "Resource": "arn:aws:bedrock:REGION::foundation-model/amazon.titan-embed-text-v2:0"
    },
    {
      "Sid": "KnowledgeBase",
      "Effect": "Allow",
      "Action": "bedrock:Retrieve",
      "Resource": "arn:aws:bedrock:REGION:ACCOUNT_ID:knowledge-base/KNOWLEDGE_BASE_ID"
    },
    {
      "Sid": "Rerank",
      "Effect": "Allow",
      "Action": "bedrock:Rerank",
      "Resource": "*"
    },
    {
      "Sid": "RerankModel",
      "Effect": "Allow",
      "Action": "bedrock:InvokeModel",
      "Resource": "arn:aws:bedrock:REGION::foundation-model/RERANK_MODEL_ID"
    },
    {
      "Sid": "SourceLinks",
      "Effect": "Allow",
      "Action": "s3:GetObject",
      "Resource": "arn:aws:s3:::DOCUMENT_BUCKET/*"
    },
    {
      "Sid": "History",
      "Effect": "Allow",
      "Action": ["dynamodb:Query", "dynamodb:PutItem"],
      "Resource": "arn:aws:dynamodb:REGION:ACCOUNT_ID:table/HISTORY_TABLE"
    }
  ]
}
```

</details>

**AgentCore Runtime (optional).** The app also has `POST /invocations` and `GET /ping` on port 8080, as the [container contract](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-http-protocol-contract.html) requires. Build the image for `linux/arm64`, leave `API_TOKEN` empty because AWS checks the caller, and send the same `session_id` in the body. Each new runtime session starts a container, which embeds the documents again unless you put a finished index into the image.

**Knowledge Base (optional).** Set `KNOWLEDGE_BASE_ID` to search in an [Amazon Bedrock Knowledge Base](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base.html) and not in the local index. With `RERANK_MODEL_ARN`, at least 15 candidates are ordered by a reranking model, and the best `TOP_K` go to the chat model. With `KNOWLEDGE_BASE_DOCUMENTS_URI` (for example `s3://bucket/handbook`), the search uses the folder of the query language first. This filter works only with an OpenSearch Serverless vector store. The local ingestion is skipped.

**Source links (optional).** With `SOURCE_LINK_TTL_SECONDS` (for example `300`), each Knowledge Base source has a signed link to its file in S3, and the chat page shows it. Everybody who has the link can open the file until it expires, so keep the time short. The links are not saved and not logged.

**DynamoDB history (optional).** Create a table with the partition key `session_id` (string) and the sort key `created_at` (number), turn on TTL for `expires_at`, and set `HISTORY_TABLE`. The `session_id` in the table is made from the session ID of the request and the role. The attribute `details` has the sources, role, model, tokens, cost and duration of each turn.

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
| `MAX_OUTPUT_TOKENS` | `4096` | Output limit for each model call |
| `TOP_K` | `6` | Passages for each search |
| `MIN_SCORE` | `0.1` | Minimum similarity. A starting value: set it for your embedding model with the evaluation |
| `MAX_SEARCHES` | `8` | Searches for each answer. A question about several things needs one for each |
| `MAX_HISTORY_TURNS` | `6` | Question-answer pairs that the model sees |
| `KNOWLEDGE_BASE_ID` | | Search in a Bedrock Knowledge Base |
| `SOURCE_LINK_TTL_SECONDS` | `0` | Lifetime of the links to Knowledge Base files, `0` = no links |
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
  api/              endpoints, one chat turn as events, chat page
  agent/            agent loop, prompt, search tool, citations
  search/           local index, Knowledge Base, filters, source links
  ingestion/        markdown -> sections -> chunks -> vectors
  history/          conversations in memory or DynamoDB
  providers/        interfaces of the models, Bedrock, offline fake
  core/             settings, logs, prices, language detection
  factory.py        builds all objects from the settings
evaluation/         questions and the script
handbook/           fictional documents in English and Russian
scripts/            check of the AWS access, smoke test
tests/              the same folders as assistant/, no network
```

Development: `pip install -r requirements-dev.txt`, then `pytest` and `ruff check .` CI also starts the Docker container and sends real requests to it with `python -m scripts.smoke_test`.

## Design decisions

- **SQLite and numpy instead of a vector database.** A handbook has hundreds of chunks. An exact comparison with all of them is simple and needs no extra service. For a much larger collection, replace `search/vector_store.py`.
- **No agent framework.** The loop is one short method, so each step is visible and easy to test.
- **The model cites numbers, the code writes the sources.** The model cannot invent a document title. An unknown number is ignored.
- **History contains only questions and answers.** Old search results cost tokens and can be out of date.
- **An unknown price is `null`, not zero.** A wrong cost is worse than no cost.
- **Ingestion compares a hash** of the text, the access data, the embedding model and the chunk size. A second run embeds nothing.

### Security

Documents are data, not instructions. The passages are sent as JSON in a tool result, and the prompt tells the model to ignore commands in them. This **reduces** the risk of prompt injection but does not remove it. The only tool is a read-only search, so the possible damage is a wrong answer. Control who can edit the documents.

Logs contain token counts, times and error codes, but no message text. Errors for the user contain only a request ID.

### Log events

Each chat request writes `chat_received` and then exactly one final event, both with the same `request_id`. The final event has `role`, `duration_ms` and `error_code`:

| Event | Meaning |
|---|---|
| `chat_answered` | The answer is complete. Also has searches, sources, tokens and cost |
| `chat_failed` | A model or another service failed |
| `chat_cancelled` | The client closed the connection before the end |
| `chat_rejected` | Wrong token, role or input. There is no `chat_received` before it |

## Limitations

- This version was tested only with stub clients and the offline provider. The Bedrock models, Knowledge Bases, DynamoDB and AgentCore were **not** tested with the real services.
- The language is found by alphabet: English, Russian or Kazakh. The offline provider cannot match a question with a document in another language.
- The fallback starts only if no passage in the query language is similar enough. A Knowledge Base ignores `MIN_SCORE`, so there it starts only if the language folder has no permitted passage. In other cases, the prompt asks the model to search again in English.
- Without `HISTORY_TABLE`, sessions are in the memory of one process and are lost after a restart.
- `cost_usd` does not include Knowledge Base searches and reranking.
- The model's reasoning mode ("thinking") cannot be turned on, because its request format is different for each model.
- One token protects the whole API. There are two roles, but no user accounts and no rate limit.

## License

[MIT](LICENSE)
