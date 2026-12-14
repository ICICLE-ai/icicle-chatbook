# ICICLE AI Chatbook

An interactive [marimo](https://marimo.io/) app with two modes, switched by tabs at the top of the page:

- **💬 Chat with ICICLE AI**: pick an AI model and ask about what ICICLE is building, its components and services, and how to use them. Answers come from a shared ICICLE knowledge base, a shared collection on the vector service, and each answer shows the passages it used.
- **🧪 RAG Lab**: a hands-on RAG (retrieval-augmented generation) playground. Paste or upload a document (**PDF**, **DOCX**, **TXT**, **MD**, up to 2 MB), or reuse a collection you saved before. Then experiment with how passages are cut and picked, compare models, see an LLM-as-a-judge (G-Eval) score for every answer, and download your session. Every step is visible, from embeddings and chunking to retrieval, reranking, grounded prompting and evaluation.

Chat history is not saved by the app (download it to keep it), and documents added in the RAG Lab are stored unencrypted.

**Tags:** AI4CI, Software

### License

[![License](https://img.shields.io/badge/License-GPL%203.0-yellow.svg)](https://www.gnu.org/licenses/gpl-3.0)

## References

- ICICLE AI Tapis portal — where you log in and grab an access token. Its address is set in `PORTAL_URL` (see [Configure the app](#configure-the-app-environment-variables)).
- [Embedding service (`icicleaiembedserver`)](https://github.com/ICICLE-ai/icicle-ai-embed-service) — text embeddings (EmbeddingGemma 2 by default) behind a JWT-gated FastAPI.
- [Vector service (`icicleaivecserver`) API docs](https://github.com/ICICLE-ai/icicle-ai-vector-service) — Qdrant-backed store with private per-user collections, shared collections (v2), hybrid search, and reranking (MMR, cosine rescore, cross-encoder).
- [marimo documentation](https://docs.marimo.io/) — the reactive Python notebook used to host this playground.
- [uv documentation](https://docs.astral.sh/uv/) — the package/env manager used to bootstrap the project.

## Acknowledgements

<!-- Please include other funding sources above this line. -->

*National Science Foundation (NSF) funded AI institute for Intelligent Cyberinfrastructure with Computational Learning in the Environment (ICICLE) (OAC 2112606)*

## Issue reporting

File bugs, ideas, or questions on the [GitHub issues page](https://github.com/thevyasamit/icicle-chatbook/issues).

---

# Tutorials

## Run the RAG playground end-to-end

This tutorial walks a first-time user from a clean checkout to chatting with their own document.

### Prerequisites

- macOS or Linux shell (the commands below are zsh/bash).
- [`uv`](https://docs.astral.sh/uv/) installed (`brew install uv` on macOS).
- A free account on the ICICLE AI Tapis portal (the address in `PORTAL_URL`) — TACC login, CILogon (university SSO), or self-signup all work.
- The service addresses for your deployment, for the `.env` file (ask the maintainer).

### Steps

1. **Clone and enter the repo.**
   ```bash
   git clone https://github.com/thevyasamit/icicle-chatbook.git
   cd icicle-chatbook
   ```
2. **Sync the environment.** `uv` reads `pyproject.toml` + `uv.lock` and creates `.venv/` with `marimo` and `requests` pinned.
   ```bash
   uv sync
   ```
3. **Configure the app.** Copy the template and fill in every required key (see [Configure the app](#configure-the-app-environment-variables)). marimo loads `.env` automatically; it is ignored by git and the Docker build.
   ```bash
   cp .env.example .env
   ```
   If a required key is missing, the app says which one at the top of the page and waits.
4. **Launch the notebook in app mode** (code hidden, chat-style UI):
   ```bash
   uv run marimo run notebooks/rag_chat_marimo.py
   ```
   Or in editor mode (code visible, hot-reload) while developing:
   ```bash
   uv run marimo edit notebooks/rag_chat_marimo.py
   ```
5. **Grab a Tapis access token** from the Tapis portal (`PORTAL_URL`) (click your username in the bottom-left → *Copy Access Token*; screenshot in [Get a Tapis access token](#get-a-tapis-access-token)), paste it into the token box, and click **🔐 Sign in**. Deployed as a Tapis pod, this step disappears — see [Sign-in: pasted token or Tapis session](#sign-in-pasted-token-or-tapis-session).
6. **Chat with ICICLE AI (default tab).** Pick an AI model, then ask a question or click an example. Answers come from the shared ICICLE collection; open **📎 Sources** under an answer to see the passages. It searches the shared collection named in `KB_COLLECTION` (see [Set up the shared collection for ICICLE Chat](#set-up-the-shared-collection-for-icicle-chat)); if that collection can't be used, the tab says why and points you to the RAG Lab.

   To experiment with your own document instead, switch to the **🧪 RAG Lab** tab and carry on with the steps below. Each tab keeps its own conversation, so switching doesn't mix them.
7. **Give the chat something to search** (RAG Lab) — either:
   - **Add a document (Step 2):** paste text, upload a file, or both (each becomes its own document), check the collection name next to the button, and click **🚀 Add document**. The chat switches to that collection automatically; or
   - **Reuse a saved one:** in **🗂️ Your saved collections**, select a row and click **💬 Use in chat**. No need to add it again.
8. **Ask questions** in **Step 3**: pick an AI model and answer length, type into the question box and click **Ask ➤**. The newest answer appears right under the box, and earlier ones are listed below it. Each message embeds the question, retrieves and reranks the nearest chunks, stitches them into a grounded prompt, and sends it to the chat model. Ask directly for back-and-forth, or turn on the **📚 Study mode** switch to keep notes beside the conversation while you read.

### End result

A working in-browser RAG demo backed by your own document. The notebook surfaces the retrieved chunks (with their scores) under each answer so you can see exactly what the model was given.

> 🧪 **This is an experimental setup, and the page says so at the top.** Chats aren't saved: closing the tab or letting the session expire loses the conversation, so use **⬇️ Download** under the chat to keep a copy (each tab downloads its own conversation). Documents you add *are* kept on the vector service. They are private to your account but **not encrypted**, so don't add sensitive material. When the host turns on MLflow content logging, the page also says that questions, answers, passages and scores are recorded there.

---

# How-To Guides

## Configure the app (environment variables)

No service address or collection name is built into the app — all of them come from the environment.

- **Locally:** `cp .env.example .env` and fill it in. marimo loads `.env` from the project root on start.
- **On a Tapis pod:** set the same keys in the pod's environment and restart the pod. `.env` is never copied into the image.

If a required key is missing, the top of the page lists it and nothing else runs until it is set.

**Required**

| Key | What to put there |
| --- | --- |
| `LITELLM_BASE_URL` | Base address of the OpenAI-compatible model proxy (LiteLLM). The app calls `/v1/models`, `/model/info` and `/v1/chat/completions` under it |
| `EMBED_BASE_URL` | Base address of the ICICLE AI embed service (`/v1/embed`, `/v1/model`) |
| `VECTOR_BASE_URL` | Base address of the ICICLE AI vector service (v1 for the RAG Lab, v2 for ICICLE Chat) |
| `PORTAL_URL` | The Tapis portal users sign in to and copy their token from |
| `KB_COLLECTION` | Shared collection ICICLE Chat searches |
| `KB_TOPIC` | Topic inside that collection to search |

Give addresses without a trailing slash.

**Optional**

| Key | Default | Purpose |
| --- | --- | --- |
| `KB_SEARCH_MODE` | `hybrid` | ICICLE Chat search: `hybrid`, `similarity`, `mmr` or `keyword` |
| `KB_TOP_K` | `5` | Passages ICICLE Chat reads per question |
| `ICICLE_EVAL_ENABLED` | `1` | Answer checking (G-Eval) on by default in the RAG Lab |
| `ICICLE_JUDGE_MODEL` | `gpt-oss-120b` | Preferred checker model |
| `ICICLE_TOKEN_SOURCE` | `auto` | Where the Tapis token comes from: `auto`, `cookie`, `manual` |
| `TAPIS_TOKEN` | *(empty)* | Prefills the token box for local runs. Never set it on a shared pod |
| `MLFLOW_*` | off | Run and trace logging; see [Score answers with an LLM judge (G-Eval) and log to MLflow](#score-answers-with-an-llm-judge-g-eval-and-log-to-mlflow) |

## Set up the shared collection for ICICLE Chat

The **💬 Chat with ICICLE AI** tab searches one shared collection through the vector service's v2 API (`GET /v2/collections?scope=shared`, then `POST /v2/search`). Every signed-in user of the tenant can search a shared collection; only its editors can add to it.

**1. On the vector service** (v2), declare the collection in `SHARED_COLLECTIONS` and restart the pod. Its `dimension` and `embedding_model` must match what the embed service returns from `GET /v1/model` (`dim` and `model`):

```bash
SHARED_COLLECTIONS={"shared_docs":{"dimension":768,"embedding_model":"onnx-community/embeddinggemma-2-ONNX","editors":["<your-tapis-username>"],"admins":["<your-tapis-username>"]}}
```

**2. Fill it** as an editor: embed each passage with the embed service (`input_type: "document"`) and `POST /v2/collections/shared_docs/embeddings` (with `topic: "icicle-kb"`) with the same `embedding_model`. See the vector service's `docs/shared-collections.md`.

**3. On this app**, set these keys (see [Configure the app](#configure-the-app-environment-variables)):

| Variable | Default | Meaning |
| --- | --- | --- |
| `KB_COLLECTION` | *(required)* | Name of the shared collection, e.g. `shared_docs` |
| `KB_TOPIC` | *(required)* | Only search passages filed under this topic, e.g. `icicle-kb` |
| `KB_SEARCH_MODE` | `hybrid` | `hybrid` (meaning + keywords), `similarity`, `mmr` or `keyword`. Hybrid falls back to similarity on collections without a keyword index |
| `KB_TOP_K` | `5` | Passages read per question |

Before searching, the app checks that the collection exists, isn't empty, and was built with the same embedding model and vector size the embed service uses now. If any check fails, the tab explains why instead of returning unrelated passages. Each query also sends `embedding_model`, so the service rejects a mismatch too.

In ICICLE Chat the RAG Lab's experiment settings don't apply: retrieval uses the values above, the conversation is always remembered, and answers aren't judged.

## Get a Tapis access token

1. Open the Tapis portal (the address in `PORTAL_URL`) and sign in (TACC account, fresh signup, or CILogon).
2. Click your **username** in the bottom-left corner.
3. Choose **Copy Access Token** and paste the JWT into the notebook.

![Where to copy your Tapis access token in the ICICLE AI portal](assets/access_token_ss.png)

> ⏰ Tokens expire after ~4 hours. If you start seeing `401 Token expired`, refresh the token from the Tapis UI and paste it again.

## Tune how documents are added and answered

**🔧 Advanced options for adding documents** (under the Step 2 box):

- **Label** — a topic label stored with every passage you add (e.g. `paper-2024`). One collection can hold several labels; the chat can later search one of them or all. The collection itself is named next to the **🚀 Add document** button.
- **Passage size / Overlap between passages** — the chunking budget in tokens. Larger passages keep more context per vector; overlap reduces "split at a bad spot" misses.

**⚙️ Answer settings** (in Step 3, above the question box):

- **AI model** — the list is fetched live from LiteLLM's `/v1/models` when you sign in, so it always matches what TACC actually hosts (audio models like `whisper-large-v3` are filtered out). The line under it shows the model's limits, read from LiteLLM's `/model/info`; models that don't publish limits use safe defaults.
- **Answer length** — *Short* (~400 tokens), *Medium* (~1,200) or *Detailed* (~3,000, the default). The cap never exceeds the model's own maximum output, or half its context window, and shrinks further so the prompt and reply always fit. Each length also changes how the model is asked to write. If a reply still hits the cap, the answer is marked as cut off.
- **🧠 Remember the conversation** — see [Take notes while you read](#take-notes-while-you-read-study-mode).
- **🔬 Experiment settings → Passages to read per question** (top-K) — how many passages to pull back per question. Raise it for broader context; lower it to keep prompts tight.
- **🔬 Experiment settings → How to pick passages** — the rerank method; see [Choose a rerank method](#choose-a-rerank-method).
- **🔬 Experiment settings → Checking answers** — turn the second-AI answer check on or off and choose the **checker model**. The model answering your questions is never offered as the checker; see [Score answers with an LLM judge](#score-answers-with-an-llm-judge-g-eval-and-log-to-mlflow).

## Manage collections and choose what to chat with

**🗂️ Your saved collections** (below the Step 2 box) lists every collection you own — three per page, with
page numbers to click — showing its passage count, labels and vector dimension. The table's own
toolbar lets you search and filter it.

- **💬 Use in chat** — select **one** row to point the chat at it. That row is highlighted and marked
  **💬 Selected** in the table, and a green *Now asking about …* banner appears
  above the chat with an **Only documents labelled** picker: **All labels**, or one label to narrow
  retrieval to a single document.
- **Adding a document** also points the chat at the collection you just filled, filtered to the label you
  added it under.
- **🗑️ Delete selected…** — select **one or more** rows. A red confirmation lists them first, and only
  **Yes, delete permanently** removes them. **Cancel** leaves everything as it was.
- Until a collection is picked or ingested, the chat asks you to do one or the other.

Collections are **private to your token**: the vector service keeps each user's collections
separately, so two people can both have `icicle-demo-collection` without seeing each other's data.
Names are normalised by the service — `icicle-demo-collection` is listed as `icicle_demo_collection`
and both refer to the same collection.

## Choose a rerank method

Plain vector search returns the top-K chunks by cosine similarity. Reranking asks the vector service
for a wider shortlist (`max(20, 5 × top-K)` candidates) and reorders it before the top K reach the
model. Pick one in *🔬 Experiment settings → How to pick passages*:

| Method (label in the app) | What it does | Pick it when | Cost |
| --- | --- | --- | --- |
| **MMR** — *Relevant and varied* *(default)* | Balances relevance against diversity, so near-duplicate chunks don't crowd the context | General use; documents that repeat themselves or overlapping chunks | Fast |
| **Cross-encoder** — *Most accurate, slowest* | A model reads the question and each chunk *together* and scores true relevance | Precise questions where the best chunk must win; the most accurate option | Slowest; the first call loads the model |
| **Cosine rescore** — *Exact re-sort* | Recomputes exact cosine over the shortlist and re-sorts | You want plain similarity ranking, minus the small errors of approximate search | Fast |
| **Off** — *Closest matches only* | Top-K straight from vector search | Baseline comparisons, or the fastest answers | Fastest |

With reranking on, each chunk under an answer shows both its **rerank score** (what the order is based
on) and its original cosine **score**, and the footer names the method used. The method is also logged
to MLflow, so you can compare methods on the **Found the right passages** score. If the cross-encoder
isn't installed on the service, the answer says so — pick another method.

## Take notes while you read (Study mode)

A question occurs to you halfway through a long answer, and asking it scrolls away what you were
reading. **📚 Study mode** (the switch beside **💬 Chat**) puts a notes panel next to the conversation.

1. Type a thought, click **➕ Add**, and tag it **❓ Ask later** or **📝 Just a note**. Notes are never
   sent anywhere; **✖** drops an item.
2. Click **📤 Ask N questions**. With two or more queued you can tick **Answer them together in one
   reply** — one prompt, one retrieval, faster but less precise.
3. A confirmation panel lists what will go out before anything is sent.
4. **⬇️ Download this run (.md)** downloads every question and answer, the setup each was answered
   with (collection, model, answer length, passages, rerank method), any answer-check scores, and your
   notes. Chats aren't saved in this release, so download anything you want to keep.
   **🧹 Start a new conversation** clears the screen and the remembered turns.

Both ways of asking feed one conversation. The question box stays at the top; the newest answer sits
right under it and earlier questions are listed below that, newest first. While an answer is being
written, its question and a progress note take the newest-answer slot, so nothing above the chat moves.
The switch only shows
or hides the panel, so nothing is lost.

By default the conversation **remembers itself**: the last three turns are folded into the prompt, so
a follow-up like *"explain the second one"* resolves against what was just said. Retrieval still
embeds your question on its own, so chunk selection stays predictable. Turn the behaviour off with
the **🧠 Remember the conversation** switch in **⚙️ Answer settings**.

## Score answers with an LLM judge (G-Eval) and log to MLflow

Every answer can be graded in the background by a second model, with the scores logged to MLflow so
you can see whether a settings change actually helped.

### What gets scored

Four dimensions, each 1–5, each judged by its own prompt:

| Dimension | Question it answers |
| --- | --- |
| **Faithfulness** | Is every claim in the answer supported by the retrieved chunks? (the hallucination check) |
| **Answer relevance** | Does the answer address what was actually asked? |
| **Context relevance** | Were the retrieved chunks any good? — this scores the **retriever**, so it's the number to watch when tuning Top-K and chunk size |
| **Coherence** | Is the answer well organised and readable? |

Alongside those, each turn logs metrics that cost nothing extra: mean/max/min retrieval score,
per-stage latency (embed, retrieve, chat, judge), chunk count, answer length, token usage
(`prompt_tokens`, `completion_tokens`, `total_tokens`) and whether the answer was cut off
(`answer_truncated`).

The checker is **never the model that answered**, because a model asked to grade its own output
scores it generously. The answering model is left out of the checker list, and the default is
`ICICLE_JUDGE_MODEL` (or the first other working model). With only one model available, answer
checking is unavailable.

### Turning it on

Evaluation runs by default and shows scores inline. MLflow logging is separate: the **hosted
chatbook already logs to the ICICLE MLflow pod**, so there's nothing to set up. Running locally, it
stays off until you point it at an MLflow of your own:

```bash
export MLFLOW_ENABLED=true
export MLFLOW_TRACKING_URI="https://<your-mlflow>"
uv run marimo run notebooks/rag_chat_marimo.py
```

| Variable | Default | Purpose |
| --- | --- | --- |
| `MLFLOW_ENABLED` | `false` | Master switch for metric logging |
| `MLFLOW_TRACKING_URI` | *(empty)* | MLflow server. Empty → logging disabled |
| `MLFLOW_EXPERIMENT` | `icicle-chatbook` | Experiment to log into |
| `MLFLOW_TIMEOUT_SECONDS` | `2.0` | Per-call timeout |
| `MLFLOW_LOG_CONTENT` | `1` | Log questions/answers/rationales; `0` = metrics only |
| `MLFLOW_TRACING_ENABLED` | follows `MLFLOW_ENABLED` | GenAI trace emission (the Traces tab) |
| `ICICLE_JUDGE_MODEL` | `gpt-oss-120b` | Default judge model |
| `ICICLE_EVAL_ENABLED` | `1` | Judge kill switch |
| `ICICLE_TOKEN_SOURCE` | `auto` | Where the Tapis token comes from — `auto`, `cookie`, `manual` |

These are read at startup, so set them before launching. On a pod they go in the pod's environment
config; nothing MLflow-related is baked into the image. In the app you can still switch judge model
or turn judging off for the session.

One MLflow run per session, one step per turn, so each dimension plots as a curve. Give it its own
experiment name — `icicle-ai-embed-service` logs one run per *request*, and mixing both shapes in one
experiment makes the run table unreadable.

> ⚠️ **Cost:** 4 extra model calls per answer. **Privacy:** questions, answers, chunks and judge
> reasoning are logged; `MLFLOW_LOG_CONTENT=0` keeps metrics only.

### Trace each turn into MLflow's GenAI tab

Metrics fill MLflow's *experiment* table; the **Traces** tab shows one RAG turn as a tree. Set
`MLFLOW_TRACING_ENABLED=true` (it follows `MLFLOW_ENABLED`). Needs MLflow 3.x with a SQL-backed
store — a file store can't ingest traces.

| Span | Type | Carries |
| --- | --- | --- |
| `rag_turn` | `CHAIN` | question, answer, topic/top-K/rerank method, per-stage latency |
| `embed_query` | `EMBEDDING` | vector dimension |
| `retrieve` | `RETRIEVER` | retrieved (and reranked) chunks as `Document`s, with scores and provenance |
| `generate` | `LLM` | model id, chunk count, answer |

The `RETRIEVER` type matters: MLflow's built-in RAG judges only see retrieval when a span is typed
that way with `Document` outputs. `MLFLOW_LOG_CONTENT=0` applies here too — spans keep their shape
and drop the text.

### Which models are actually up

`GET /v1/models` lists what the proxy is configured with, not what answers. So once your token
validates, the notebook pings every model in the background and marks both dropdowns: **✅** answered,
**❌** didn't (sorted last). One line underneath gives the tally and a **🔄 Re-check** button. A model
that fails its ping is never left selected.

### Reading the results

Scores appear under each answer as a plain-language **🧪 Answer check**, out of 5 and colour-coded
(🟢 4–5 · 🟡 3–3.9 · 🔴 below 3). They land a few seconds after the answer — the judge runs in a
background thread.

| Shown as | G-Eval dimension | What it checks |
|---|---|---|
| Sticks to the document | Faithfulness | Every claim is backed by the retrieved passages |
| Answers the question | Answer relevance | It addresses what was asked |
| Found the right passages | Context relevance | Retrieval quality, judged without seeing the answer |
| Clearly written | Coherence | Structure and readability |

**What do these scores mean?** expands each check with the judge's own reasoning.

## Sign-in: pasted token or Tapis session

On a Tapis pod the browser already holds an `X-Tapis-Token` cookie, and marimo passes the request to
the kernel — so the notebook reads the token from there, validates on load, and tucks the paste box
and the token walkthrough into a collapsed *Session expired? Paste a token instead* fallback. Locally
there's no cookie, so you paste one as usual.

| `ICICLE_TOKEN_SOURCE` | Behaviour |
| --- | --- |
| `auto` *(default)* | Cookie if there is one, otherwise paste — right in both places |
| `cookie` | Same, but says so when the cookie is missing |
| `manual` | Ignore the cookie; test the paste flow on a pod |

Tokens expire after ~4 hours, and the pod's cookie is **not** refreshed by being signed in at the Tapis
portal — that's a separate login. When the cookie's token has expired, the notebook shows the paste box
up front; paste a fresh token (or clear the site's cookies and reload to sign in again). **🔄 Re-check
Tapis session** re-reads the cookie the browser holds at click time.

### Preload a token via environment variable

Locally, skip the paste step by exporting `TAPIS_TOKEN` before launching marimo — the token input
prefills from `os.environ["TAPIS_TOKEN"]`.

```bash
export TAPIS_TOKEN="eyJ..."
uv run marimo run notebooks/rag_chat_marimo.py
```

## Reset the local environment

If dependencies get out of sync or you want a clean rebuild:

```bash
rm -rf .venv uv.lock
uv sync
```

---

# Explanation

## What the playground does

The notebook is a thin client over three ICICLE Tapis services, glued together behind one access token. Each chat turn runs the full RAG loop:

| Step | Service | Endpoint | What happens |
| --- | --- | --- | --- |
| **1. Embed** | `icicleaiembedserver` | `POST /v1/embed` | Text → normalized vector (EmbeddingGemma 2, 768-dim, on onnxruntime; `GET /v1/model` reports the live model). |
| **2. Store / retrieve** | `icicleaivecserver` | RAG Lab: `POST /v1/embeddings`, `POST /v1/retrieve`, `POST /v1/rerank`, `GET`/`DELETE /v1/collections`. ICICLE Chat: `GET /v2/collections?scope=shared`, `POST /v2/search` | FastAPI + Qdrant; private per-user collections, shared collections, cosine/hybrid search, and MMR / cosine-rescore / cross-encoder reranking. |
| **3. Chat** | `litellm` | `POST /v1/chat/completions` | OpenAI-compatible proxy on the `tacc` tenant. Generates the answer, and runs the G-Eval judge. |

Every request carries the same `X-Tapis-Token` (sent as both header and cookie), so authenticating once unlocks the whole pipeline — **including MLflow**, which is a Tapis-gated pod rather than a separate credential.

Note the two tenants: embed and vector are on `icicleai`, LiteLLM is on `tacc`. The notebook checks both when you validate and reports them separately, because a token can be good for one and not the other. A token that works for embed but not LiteLLM can still ingest.

## Why marimo?

marimo gives a reactive, code-first notebook with first-class UI widgets (`mo.ui.text`, `mo.ui.chat`, `mo.ui.run_button`) and an "app mode" that hides cells — useful for handing the notebook to non-developers without exposing the implementation. Reactivity also means the validation, ingestion, and chat cells re-evaluate cleanly whenever the token or ingest state changes.

## Design choices worth knowing

- **Validate before ingest.** The token cell hits `/v1/model` once and only unlocks downstream cells on a 200. This catches expired or wrong-tenant tokens before any embedding API spend.
- **Token-budget chunking.** A naive word-split with configurable max/overlap. Good enough for demo content; swap in `tiktoken` or a recursive splitter for production-grade ingestion.
- **Source metadata is stored alongside vectors.** `doc_id`, `chunk_index`, `chunk_count`, and a free-form `source` label travel with each vector so retrieval results stay traceable.
- **Reranking is a shortlist, not a second search.** The service retrieves `max(20, 5 × top-K)` candidates once and reorders them. That is enough headroom for reranking to change the answer, and small enough that the cross-encoder — one model pass per candidate — stays quick on CPU.
- **The chat is scoped to a collection you pick, not to this session's ingest.** Collections persist on the vector service, so a returning user picks one and starts asking. Each answer records the collection and topic it actually searched.
- **Chats live only in the browser session.** Nothing server-side stores the conversation in this release, which is why the export button sits right under the chat.
- **Retrieved chunks are echoed under every answer** in a collapsible **📎 Sources** panel, built from marimo components rather than raw HTML `<details>`, so the markdown inside renders. The demo prioritizes legibility and auditability over a polished chat surface.
- **Answering runs in a background thread.** A spinner in the cell output would sit above the chat and push the question box down. Instead, progress shows in the answer slot and problems appear as toasts.
- **The pad batches questions behind a confirmation gate.** It is deliberately not a chat box: questions accumulate while you read, and the send is a two-step action so a stray click can't spend API calls.
- **The chat surface is hand-rolled rather than `mo.ui.chat`.** That widget owns its history on the frontend with no Python-side injection, so batched questions could never join its conversation. Keeping history in `mo.state` gives one shared conversation, makes the Study mode switch a free re-render, and allows multi-turn memory.
- **Answer evaluation is experimental and follows the G-Eval baseline.** The judge uses the structure from the G-Eval paper: a task introduction, the scoring criteria, evaluation steps the judge writes itself, then a score. The evaluation steps depend only on the criteria, so they are generated once per session and reused, as in the paper. G-Eval also weights each score by the probability of the score token. The notebook does this when the model returns token probabilities (`logprobs`), giving scores such as `4.28`, and otherwise uses the whole-number score the judge wrote. The `geval_mode` tag records which method was used. The evaluation can be customized: the judge model is set with `ICICLE_JUDGE_MODEL` or in the app, and the criteria for each dimension are defined in `GEVAL_DIMENSIONS` in the notebook.
- **Each dimension is judged only on the inputs it needs.** Context relevance is scored without the answer, so it measures retrieval alone and a well-written answer cannot hide poorly retrieved passages.
- **MLflow is used to monitor answer quality and retrieval over time.** Metrics are sent through MLflow's REST API, the same approach as `icicle-ai-embed-service`, so the full `mlflow` package is not needed. Traces use the smaller `mlflow-tracing` package (about 5 MB, compared with about 1 GB for full MLflow). Each request is authenticated with the user's own Tapis token, so no separate service account is required.
- **Evaluation never blocks an answer.** If the judge fails, returns an unreadable score, MLflow is unreachable or the token has expired, the error is recorded with that turn and the answer is still shown. Scoring runs in the background, so it does not slow down answers.
- **Conversation memory is capped and clearly demoted.** Only the last three turns go into the prompt, each answer truncated, and the block is labelled as being for resolving references only — the retrieved chunks stay the sole source of facts.

## Project layout

```
icicle-chatbook/
├── assets/                  # Images referenced by the notebook (logo, screenshot)
├── notebooks/
│   └── rag_chat_marimo.py   # The marimo notebook
├── .env.example             # Every configuration key (copy to .env; .env is git-ignored)
├── pyproject.toml           # uv-managed project metadata + deps
├── uv.lock                  # Pinned dependency lockfile
└── README.md
```
