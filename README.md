# Article Assistant

Technical newsletters are easy to subscribe to and hard to keep up with. Article Assistant turns saved publication feeds into a searchable reading library. You can ask what your sources say about a topic, follow up on the details, and open the articles behind an answer.

![Article Assistant system architecture showing the React client, FastAPI agent, Inngest ingestion, PostgreSQL with pgvector, Ollama, and Langfuse](architecture.png)

The diagram shows the Ollama setup. Chat and embedding providers are configurable, and retrieval fuses two ranked lists from keyword and vector search.

## From a feed to a searchable passage

Adding an RSS or Atom feed starts an Inngest workflow. It discovers entries and emits an event for each article. The article workflow fetches the page, extracts its content, checks for changes, chunks and embeds the text, and persists the result. Named workflow steps give Inngest checkpoints so a retry can reuse completed work.

### Structured recursive chunking

Trafilatura extracts article content as Markdown. The chunker groups the text by heading and prefixes each passage with the article title and section heading. When a section exceeds its character budget, it tries paragraph breaks first, then line breaks, sentence boundaries, and spaces. A character split is the fallback for text with no usable delimiter. Consecutive passages within a section share a short overlap when there is room. The default limits are 2,400 characters per chunk and up to 300 characters of overlap.

### PostgreSQL and pgvector

The embedding client turns each passage into a vector using BGE-M3 by default. PostgreSQL keeps the vector on the passage alongside its text and article relationship. That lets retrieval return the excerpt, title, and source URL in the same query. The schema includes an HNSW index with pgvector's cosine-distance operator class. When an article changes, ingestion can expire the previous passages so normal searches return only active content. Both search paths apply the account filter.

## From a question to an answer

Ask **“Which articles in my library discuss harness engineering?”** and the FastAPI agent can call `search_knowledge` through MCP. That tool runs two retrieval paths.

1. **Sparse search** matches the query against the article title and passage text using PostgreSQL full-text search and ranks the matches with `ts_rank`. It helps when the user remembers a term, name, or acronym.
2. **Dense search** embeds the question with the same embedding client used during ingestion and ranks passages by pgvector cosine distance. It helps when the user asks about an idea using different words.

**Reciprocal Rank Fusion** gives a passage `1 / (k + rank)` for each ranked list it appears in. Passages that rank well in both lists get credit from both without mixing raw text and vector scores. If query embedding or dense search fails, the retriever can return sparse results. The selected passages supply evidence to the model and source links to the UI.

The model can refine its search based on the results. The same MCP interface exposes tools for listing publications, browsing articles, and queuing a new feed. The agent bounds tool rounds and the amount of tool output it passes back to the model. The API streams tool activity, answer text, and source updates to React over server-sent events.

Follow-ups use recent turns and a rolling summary of older conversation history. The summary carries the topic, preferences, open questions, and source references forward while leaving room for retrieved passages and the answer. Article claims still need current evidence.

### Dependency injection for model clients

The agent consumes a `ChatClient` protocol and the embedding service consumes an `EmbeddingClient` protocol. Callers can pass clients explicitly. Otherwise, the factories in [clients](agent_api/src/clients/__init__.py) resolve them from application settings. The chat factory supports Ollama and hosted providers, so changing the chat model does not require rewriting the MCP loop. The same interface lets tests supply a scripted client. Changing the embedding model is a separate decision because stored passages and new queries must use compatible vectors.

## Inspecting and evaluating answers

Langfuse connects the chat turn to its model calls, MCP activity, and retrieval spans. Start with the user question and follow the trace to see which search ran, what it returned, and how the turn ended.

The [research dataset](agent_api/tests/research_eval_cases.json) pairs multi-part questions with fixed article excerpts and expected points. The [pytest runner](agent_api/tests/test_model_evals.py) gives each candidate identical evidence, then asks a separate model to score **groundedness**, **completeness**, **citation support**, and **handling of uncertainty** on a 0–2 scale. Langfuse stores each answer, the judge's rationale, and a summary of each criterion across cases.

The [benchmark report](agent_api/tests/BENCHMARK_RESULTS.md) compares Qwen 3.8 27B and GPT-OSS 120B using GPT-OSS 20B as judge. Holding the excerpts constant makes this a comparison of answer quality. The live application trace is where you inspect tool choice and whether retrieval supplied the right passages.

## Technical tools

| Layer | Tools | Role |
| --- | --- | --- |
| Client | React, Vite | Publication management, chat history, streamed responses, and source links |
| API | Python, FastAPI, Pydantic | Request validation, authentication, chat endpoints, and server-sent events |
| Ingestion | Inngest, Trafilatura | Event-driven article processing and Markdown extraction |
| Data | PostgreSQL, pgvector, SQLAlchemy, Alembic | Application storage, vector search, database access, and schema migrations |
| Retrieval | PostgreSQL full-text search, pgvector cosine search, Reciprocal Rank Fusion | Match exact terms and paraphrases, then combine the passage rankings |
| Agent and models | MCP, Ollama, BGE-M3, configurable hosted clients | Library tools, local inference and embeddings, and swappable providers |
| Evaluation and tracing | pytest, Langfuse | Run fixed-evidence model evaluations and inspect request, tool, and retrieval traces |
| Local development | uv, npm, Docker Compose | Manage dependencies and run the local Langfuse services |



### References:
- [Substack Brian - Neural Maze](https://github.com/neural-maze/substack-brain-course)
- [Pepper & Carrot AI Powered FlipBook - Han](https://bearbearyu1223.github.io/categories/rag/)
- [Arxiv Assistant - Jam with AI](https://github.com/jamwithai/production-agentic-rag-course)
- [Philoagents - Neural Maze & Decoding AI](https://github.com/neural-maze/philoagents-course)
- [AI Agents Foundation - Decoding AI](https://www.decodingai.com/p/ai-agents-foundations-course)