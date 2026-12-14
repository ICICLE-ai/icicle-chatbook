"""ICICLE RAG playground — interactive marimo notebook.

Run as a chat-style app (no code visible):
    uv run marimo run notebooks/rag_chat_marimo.py

Run in editor mode (code visible, hot-reload):
    uv run marimo edit notebooks/rag_chat_marimo.py
"""

import marimo

__generated_with = "0.23.6"
app = marimo.App(width="medium", app_title="ICICLE AI Chatbook")


@app.cell(hide_code=True)
def _imports():
    import json
    import os
    import re
    import threading
    import time
    import uuid
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    from typing import Any

    import marimo as mo
    import requests

    # Every service address comes from the environment — nothing is built in.
    # Locally marimo loads `.env` from the project root (see `.env.example`); on a
    # pod, set them in the pod's environment. A missing one stops the app with a
    # message naming it (see `_config_check`).
    def _env(name: str) -> str:
        return os.environ.get(name, "").strip().rstrip("/")

    LITELLM_BASE_URL = _env("LITELLM_BASE_URL")  # OpenAI-compatible model proxy
    EMBED_BASE_URL = _env("EMBED_BASE_URL")  # ICICLE AI embed service
    VECTOR_BASE_URL = _env("VECTOR_BASE_URL")  # ICICLE AI vector service
    PORTAL_URL = _env("PORTAL_URL")  # Tapis portal, where users get a token

    # Used only if GET /v1/models can't be reached — the live roster is
    # authoritative, including for which of the duplicate ids are real.
    FALLBACK_MODELS = [
        "llama4-17b",
        "gpt-oss-120b",
        "Qwen3-32B",
        "Meta-Llama-3.3-70B-Instruct",
        "Meta-Llama-3.1-8B-Instruct",
        "Meta-Llama-3.2-1B-Instruct",
        "MiniMax-M2.7",
        "gemma-4-31B-it",
    ]

    # A fixed name is safe for everyone: the vector service maps it to a
    # per-user physical Qdrant collection (derived from the token's identity), so
    # you only ever see your own embeddings. Use `topic` (set in the config
    # panel) to organize different documents within your collection.
    COLLECTION = "icicle-demo-collection"

    # ICICLE Chat answers from one *shared* collection on the vector service (v2),
    # declared there in SHARED_COLLECTIONS. Every signed-in user can search it;
    # only its editors can add to it. KB_TOPIC narrows the search to the passages
    # filed under that topic.
    SHARED_COLLECTION = _env("KB_COLLECTION")
    SHARED_TOPIC = _env("KB_TOPIC").rstrip(",").strip() or None
    # similarity · hybrid · mmr · keyword (v2 /search modes). Hybrid mixes meaning
    # and keyword match, and falls back to similarity on collections without a
    # keyword index.
    SHARED_SEARCH_MODE = (
        os.environ.get("KB_SEARCH_MODE", "hybrid").strip().lower() or "hybrid"
    )
    SHARED_TOP_K = int(os.environ.get("KB_TOP_K", "5") or 5)

    # Keys the app can't run without; checked once, reported by name.
    REQUIRED_ENV = {
        "LITELLM_BASE_URL": LITELLM_BASE_URL,
        "EMBED_BASE_URL": EMBED_BASE_URL,
        "VECTOR_BASE_URL": VECTOR_BASE_URL,
        "PORTAL_URL": PORTAL_URL,
        "KB_COLLECTION": SHARED_COLLECTION,
        "KB_TOPIC": SHARED_TOPIC or "",
    }
    MISSING_ENV = [k for k, v in REQUIRED_ENV.items() if not v]
    return (
        Any,
        COLLECTION,
        EMBED_BASE_URL,
        FALLBACK_MODELS,
        LITELLM_BASE_URL,
        MISSING_ENV,
        PORTAL_URL,
        Path,
        SHARED_COLLECTION,
        SHARED_SEARCH_MODE,
        SHARED_TOPIC,
        SHARED_TOP_K,
        ThreadPoolExecutor,
        VECTOR_BASE_URL,
        json,
        mo,
        os,
        re,
        requests,
        threading,
        time,
        uuid,
    )


@app.cell(hide_code=True)
def _title(
    EMBED_BASE_URL,
    LITELLM_BASE_URL,
    MLFLOW_ENABLED,
    MLFLOW_LOG_CONTENT,
    MLFLOW_TRACING_ENABLED,
    MLFLOW_TRACKING_URI,
    Path,
    VECTOR_BASE_URL,
    mo,
):
    logo_path = Path(__file__).parent.parent / "assets" / "ICICLE_logo.jpg"

    # Header row: logo + page title, side by side. Only these two items go
    # in the hstack so the title doesn't get squashed.
    if logo_path.exists():
        header = mo.hstack(
            [
                mo.image(src=str(logo_path), width=140),
                mo.md("# ICICLE AI Chatbook"),
            ],
            justify="start",
            align="center",
            gap=2,
        )
    else:
        header = mo.md("# ICICLE AI Chatbook")

    intro = mo.md(
        """
        **Chat with ICICLE AI** to learn what the ICICLE AI Institute is building —
        its components, services, and how to use them. Answers are drawn from a
        shared ICICLE knowledge base, and each one shows the passages it used.

        **Or open the RAG Lab** to try out retrieval-augmented generation (RAG) on
        your own document: change how passages are cut and picked, compare AI
        models, see an **LLM-as-a-judge (G-Eval)** score for every answer, and
        **download your session** to keep the results.
        """
    )

    # What is and isn't kept has to be said before anyone pastes anything. The
    # MLflow line is driven by the same flags that turn the logging on, so the
    # notice can't drift from what the app actually does.
    _records_content = bool(
        MLFLOW_LOG_CONTENT
        and MLFLOW_TRACKING_URI
        and (MLFLOW_ENABLED or MLFLOW_TRACING_ENABLED)
    )
    _notice = (
        "🧪 **Experimental research setup.** We don't save your chat history — "
        "use **⬇️ Download** under the chat to keep it. Documents you add in the "
        "RAG Lab are stored as passages that are **not encrypted**, so don't add "
        "anything confidential."
    )
    if _records_content:
        _notice += (
            " For research monitoring, questions, answers, passages and scores are "
            "recorded on the ICICLE MLflow server."
        )
    notice = mo.callout(mo.md(_notice), kind="warn")

    behind_the_scenes = mo.accordion(
        {
            "**🔍 How does it work behind the scenes?**": mo.md(
                f"""
                Documents are split into small passages. Each passage is turned
                into a list of numbers that captures its meaning (an *embedding*)
                and saved. When you ask a question, the question is turned into
                numbers the same way, the closest passages are found, and the AI
                writes an answer using only those passages. This is called
                *retrieval-augmented generation* (RAG). ICICLE Chat searches a
                shared ICICLE collection; the RAG Lab searches your own.

                Three **ICICLE AI Services** do the work — you can build your own
                apps on them too:

                | Step | Service | What it does | Links |
                | --- | --- | --- | --- |
                | **1. Embed** | `icicleaiembedserver` | Text → embedding vectors (EmbeddingGemma 2, 768 numbers) | [OpenAPI docs]({EMBED_BASE_URL}/docs) |
                | **2. Store / retrieve** | `icicleaivecserver` | Qdrant-backed vector store + retrieval | [OpenAPI docs]({VECTOR_BASE_URL}/docs) |
                | **3. Chat** | `litellm` | OpenAI-compatible proxy; generates answers from the passages | [Models]({LITELLM_BASE_URL}/v1/models) |

                All three use the same `X-Tapis-Token`.
                """
            )
        }
    )

    mo.vstack([header, intro, notice, behind_the_scenes], gap=1)
    return


@app.cell(hide_code=True)
def _config_check(MISSING_ENV, mo):
    # Sign-in (and so everything after it) waits on CONFIG_OK, so a missing key
    # shows up here, by name, instead of as a confusing failure further down.
    mo.stop(
        bool(MISSING_ENV),
        mo.callout(
            mo.md(
                "❌ **This app isn't configured yet.** Set these environment "
                "variables (in `.env` locally, or in the pod's environment), then "
                "restart:\n\n" + "\n".join(f"- `{k}`" for k in MISSING_ENV)
            ),
            kind="danger",
        ),
    )
    CONFIG_OK = True
    return (CONFIG_OK,)


@app.cell(hide_code=True)
def _app_mode(mo):
    # Tabs rather than a radio: they read as a two-way switch. Labels are
    # markdown, hence bold. Kept free of other inputs so it is built once and the
    # choice survives every re-run; the page follows `lab_mode` (next cell).
    CHAT_TAB, LAB_TAB = "**💬 Chat with ICICLE AI**", "**🧪 RAG Lab**"
    app_mode = mo.ui.tabs({CHAT_TAB: "", LAB_TAB: ""}, value=CHAT_TAB)
    return LAB_TAB, app_mode


@app.cell(hide_code=True)
def _mode_flag(LAB_TAB, app_mode, mo):
    lab_mode = app_mode.value == LAB_TAB
    mo.vstack(
        [
            mo.md("**Choose how you'd like to use the Chatbook**").center(),
            mo.center(app_mode),
            mo.md(
                "_Bring your own document, tune the RAG pipeline, and see how each "
                "answer scores._"
                if lab_mode
                else "_Ask anything about ICICLE — its components, services and how "
                "to use them._"
            ).center(),
        ],
        gap=0.5,
    )
    return (lab_mode,)


@app.cell(hide_code=True)
def _token_source(json, mo, os, time):
    """Where the Tapis token comes from — the pod already knows who you are.

    Served from an ICICLE AI Tapis pod, the browser holds an `X-Tapis-Token`
    cookie for `*.tapis.io` (that cookie is how you got past the login page at
    all), and marimo hands each HTTP request to the kernel. So on a pod we read
    the token from there and skip the paste box; run locally there is no such
    cookie and no request, so the UI asks for one.

    The cookie is re-read on every run of the status cell rather than cached
    here: a button click carries its own request, so "Re-check" sees whatever
    the browser holds *now*, not what it held at page load.

    The pod cookie is not refreshed by signing in to the Tapis portal — that is
    a separate login — so it can outlive its ~4 h token. When it has, we fall
    back to the paste box instead of leaving the user stuck on a 401.

    `ICICLE_TOKEN_SOURCE`: `auto` (default — cookie if there is one, otherwise
    paste), `cookie` (same, but say so loudly when the cookie is missing), or
    `manual` (never look at the cookie, which is what you want when testing the
    paste flow on a pod).
    """
    TOKEN_SOURCE = os.environ.get("ICICLE_TOKEN_SOURCE", "auto").strip().lower()
    if TOKEN_SOURCE not in ("auto", "cookie", "manual"):
        TOKEN_SOURCE = "auto"

    def token_expiry(tok: str) -> float | None:
        """The JWT's `exp` claim (epoch seconds), or None if it can't be read.

        Unverified on purpose — this only decides what to show; the services
        do the real check.
        """
        import base64

        try:
            payload = tok.split(".")[1]
            payload += "=" * (-len(payload) % 4)
            return float(json.loads(base64.urlsafe_b64decode(payload))["exp"])
        except (IndexError, KeyError, TypeError, ValueError):
            return None

    def read_cookie_token() -> str:
        """The freshest `X-Tapis-Token` on the current request, or ""."""
        if TOKEN_SOURCE == "manual":
            return ""
        # `request` is None in edit mode and in any non-served context.
        request = mo.app_meta().request
        if request is None:
            return ""
        headers = request.headers or {}
        candidates = []
        # A stale cookie scoped to a parent domain can sit next to a fresh one
        # of the same name; the parsed jar keeps only one of them, so read the
        # raw header too and pick by expiry below.
        for key, value in headers.items():
            if key.lower() == "cookie":
                for part in value.split(";"):
                    name, _, val = part.strip().partition("=")
                    if name.lower() == "x-tapis-token":
                        candidates.append(val)
        # Cookie jars are case-sensitive but proxies are not consistent, and the
        # same value may arrive as a header instead — take whichever is present.
        for source in ((request.cookies or {}), headers):
            for key, value in source.items():
                if key.lower() == "x-tapis-token":
                    candidates.append(value)
        candidates = [c.strip().strip('"') for c in candidates if (c or "").strip()]
        if not candidates:
            return ""
        return max(candidates, key=lambda c: token_expiry(c) or 0.0)

    def token_expired(tok: str) -> bool:
        exp = token_expiry(tok)
        return exp is not None and exp <= time.time()

    COOKIE_TOKEN = read_cookie_token()

    # With a live cookie the paste box and the walkthrough are noise — the user
    # is already signed in to Tapis. A dead one gets the paste box up front.
    SHOW_TOKEN_INPUT = not COOKIE_TOKEN or token_expired(COOKIE_TOKEN)
    return (
        SHOW_TOKEN_INPUT,
        TOKEN_SOURCE,
        read_cookie_token,
        token_expired,
        token_expiry,
    )


@app.cell(hide_code=True)
def _token_help(PORTAL_URL, Path, mo):
    image_path = Path(__file__).parent.parent / "assets" / "access_token_ss.png"
    if image_path.exists():
        screenshot = mo.image(src=str(image_path), width=480)
    else:
        screenshot = mo.callout(
            mo.md(
                "_(Screenshot of the bottom-left **Copy Access Token** menu would appear here. "
                "Drop an `access_token_ss.png` into `assets/` to enable it.)_"
            ),
            kind="neutral",
        )

    token_steps = mo.vstack(
        [
            mo.md(
                f"""
                1. Go to the **ICICLE AI Tapis UI** → [{PORTAL_URL}]({PORTAL_URL})
                2. **Log in.** You have three ways to authenticate:
                   - Log in if you already have a TACC account
                   - **Sign up** for a TACC account (free, takes a minute)
                   - Log in with **CILogon** using your university account
                3. Once logged in, click your **username** in the bottom-left corner.
                4. Select **Copy Access Token**.
                5. Paste the JWT into the box below and click the button.

                > ⏰ Tokens expire after ~4 hours. If you start seeing `401 Token expired`,
                > refresh the token from the Tapis UI and paste it again.
                """
            ),
            screenshot,
        ]
    )
    return (token_steps,)


@app.cell(hide_code=True)
def _token_input(SHOW_TOKEN_INPUT, mo, os, token_steps):
    # Both elements are always constructed — `_token_status` reads them either
    # way. On a pod with a live session cookie the paste box and walkthrough are
    # tucked into a collapsed fallback, still one click away if the cookie dies.
    token_input = mo.ui.text(
        value=os.environ.get("TAPIS_TOKEN", ""),
        placeholder="Paste your X-Tapis-Token here (eyJ...)",
        full_width=True,
        kind="password",
        label="**Access token**",
    )
    validate_button = mo.ui.run_button(
        label="🔐 Sign in" if SHOW_TOKEN_INPUT else "🔄 Re-check Tapis session",
        kind="info",
        tooltip="Checks that your token works with the ICICLE AI services.",
    )
    _step = mo.md("## Step 1 · Sign in")
    if SHOW_TOKEN_INPUT:
        _how = mo.accordion(
            {"**🔑 Where do I get my access token?**": token_steps}
        )
        _ui = mo.vstack(
            [
                _step,
                mo.md(
                    "Copy your access token from the ICICLE AI portal, paste it "
                    "below and click **🔐 Sign in**."
                ),
                _how,
                token_input,
                validate_button,
            ]
        )
    else:
        _fallback = mo.accordion(
            {
                "**🔑 Session expired? Paste a token instead**": mo.vstack(
                    [token_steps, token_input]
                )
            }
        )
        _ui = mo.vstack([_step, validate_button, _fallback])
    _ui
    return token_input, validate_button


@app.cell(hide_code=True)
def _token_status(
    CONFIG_OK,
    EMBED_BASE_URL,
    FALLBACK_MODELS,
    LITELLM_BASE_URL,
    TOKEN_SOURCE,
    mo,
    read_cookie_token,
    requests,
    time,
    token_expired,
    token_expiry,
    token_input,
    validate_button,
):
    # A pasted token wins — the user typed it on purpose, usually because the
    # cookie stopped working. Otherwise use the cookie on *this* request, which
    # validates without a click: there is nothing to paste, so waiting for a
    # button press would just be a wall.
    CONFIG_OK  # noqa: B018 — sign-in waits until every service address is set
    pasted = token_input.value.strip()
    cookie_now = "" if pasted else read_cookie_token()
    from_cookie = bool(cookie_now)
    raw = pasted or cookie_now
    token = None  # default — downstream stays locked unless we set this
    chat_models = list(FALLBACK_MODELS)
    # model id -> {"context", "max_output"} in tokens; empty when unpublished.
    model_limits = {}
    # The embed service's own model name and size: ICICLE Chat checks them
    # against the shared collection's declared model before searching it.
    embed_model_info = {}

    def _fetch_models(tok):
        """GET /v1/models → (ids, error). Doubles as a tacc-tenant token check.

        `allow_redirects=False` is load-bearing: unauthenticated, the LiteLLM pod
        302s to the Tapis OAuth page, which then serves a 200 HTML login form. With
        redirects followed, an auth failure would look like a success and only blow
        up later as a JSONDecodeError.
        """
        try:
            resp = requests.get(
                f"{LITELLM_BASE_URL}/v1/models",
                headers={"X-Tapis-Token": tok},
                cookies={"X-Tapis-Token": tok},
                timeout=15,
                allow_redirects=False,
            )
        except requests.RequestException as exc:
            return [], f"network error: {exc}"

        if 300 <= resp.status_code < 400:
            return [], "not authenticated for the `tacc` tenant (redirected to login)"
        if resp.status_code != 200:
            return [], f"HTTP {resp.status_code}: {resp.text[:120]}"

        try:
            data = resp.json().get("data") or []
        except ValueError:
            return [], "unexpected response (not JSON)"

        # whisper/tts/embed/rerank are hosted here too but aren't chat models.
        skip = ("whisper", "tts", "embed", "rerank")
        ids, seen = [], set()
        for entry in data:
            mid = (entry or {}).get("id")
            if not mid or mid in seen or any(k in mid.lower() for k in skip):
                continue
            seen.add(mid)
            ids.append(mid)
        return sorted(ids), None if ids else "no chat-capable models listed"

    def _fetch_model_limits(tok):
        """GET LiteLLM's /model/info → {model_id: {"context", "max_output"}}.

        Best effort: self-hosted models often leave these blank, and an older
        proxy may not serve the route at all. Missing limits fall back to safe
        defaults downstream, so failure here is silent.
        """

        def _positive(v):
            return v if isinstance(v, int) and v > 0 else None

        for _path in ("/model/info", "/v1/model/info"):
            try:
                resp = requests.get(
                    f"{LITELLM_BASE_URL}{_path}",
                    headers={"X-Tapis-Token": tok},
                    cookies={"X-Tapis-Token": tok},
                    timeout=15,
                    allow_redirects=False,
                )
                data = resp.json().get("data") or [] if resp.status_code == 200 else []
            except (requests.RequestException, ValueError, AttributeError):
                continue
            limits = {}
            for entry in data:
                name = (entry or {}).get("model_name")
                info = (entry or {}).get("model_info") or {}
                if not name:
                    continue
                # `max_tokens` is LiteLLM's legacy field — usually the window.
                context = _positive(info.get("max_input_tokens")) or _positive(
                    info.get("max_tokens")
                )
                max_output = _positive(info.get("max_output_tokens"))
                if context or max_output:
                    limits[name] = {"context": context, "max_output": max_output}
            if limits:
                return limits
        return {}

    if not (from_cookie or validate_button.value):
        # User hasn't clicked Validate yet.
        if TOKEN_SOURCE == "cookie":
            _status = mo.callout(
                mo.md(
                    "⚠️ **No `X-Tapis-Token` cookie on this session**, though "
                    "`ICICLE_TOKEN_SOURCE=cookie` expects one. Either this isn't "
                    "running behind the Tapis pod proxy, or your session has "
                    "expired — paste a token below to carry on."
                ),
                kind="warn",
            )
        elif raw:
            _status = mo.callout(
                "👆 Token pasted. Click **🔐 Sign in** above to continue.",
                kind="neutral",
            )
        else:
            _status = mo.callout(
                "⏳ Paste your token above, then click **🔐 Sign in**.",
                kind="warn",
            )
    elif not raw:
        _status = mo.callout("❌ No token to validate.", kind="danger")
    elif not raw.startswith("eyJ") or raw.count(".") != 2:
        _status = mo.callout(
            "❌ That doesn't look like a JWT. A Tapis access token starts with `eyJ` "
            "and has two dots. Get a fresh one from the Tapis UI and click Validate again.",
            kind="danger",
        )
    elif from_cookie and token_expired(raw):
        # No point asking the services — and "reload" won't help either: the pod
        # cookie is its own login, and the portal sign-in doesn't refresh it.
        _ago = max(1, int((time.time() - token_expiry(raw)) // 60))
        _status = mo.callout(
            mo.md(
                f"❌ **This page's Tapis session expired {_ago} min ago.** Being "
                "signed in at the Tapis portal doesn't refresh it — that's a separate "
                "login. Paste a fresh token into the token box above (Tapis UI → your "
                "username → **Copy Access Token**) and click the button, or clear "
                "this site's cookies and reload to sign in again."
            ),
            kind="danger",
        )
    else:
        # Two tenants, two checks: embed/vector live on `icicleai`, LiteLLM on
        # `tacc`. A token can be good for one and not the other, so report them
        # separately — embed alone is still enough to ingest.
        try:
            resp = requests.get(
                f"{EMBED_BASE_URL}/v1/model",
                headers={"X-Tapis-Token": raw},
                cookies={"X-Tapis-Token": raw},
                timeout=10,
            )
            if resp.status_code == 200:
                model_info = resp.json()
                token = raw
                embed_model_info = model_info if isinstance(model_info, dict) else {}
                found, models_error = _fetch_models(raw)
                if found:
                    chat_models = found
                    model_limits = _fetch_model_limits(raw)
                _how = "through your Tapis session" if from_cookie else "with your token"
                if models_error:
                    _headline = (
                        f"⚠️ **Signed in {_how}, but the AI answering service isn't "
                        "reachable right now.** You can still add documents; answers "
                        "may fail until it's back."
                    )
                    _kind = "warn"
                else:
                    _headline = (
                        f"✅ **Signed in {_how}.** {len(chat_models)} AI models are "
                        "available — carry on to Step 2."
                    )
                    _kind = "success"
                # The service-level detail stays available for whoever is debugging.
                _details = (
                    f"Embedding model `{model_info.get('model', '?')}` · "
                    f"dim `{model_info.get('dim', '?')}` · "
                    f"n_ctx `{model_info.get('n_ctx', '?')}` · "
                    f"LiteLLM: {models_error or 'reachable'} · "
                    f"length limits published for {len(model_limits)} model(s)."
                )
                _status = mo.callout(
                    mo.vstack(
                        [
                            mo.md(_headline),
                            mo.accordion({"Technical details": mo.md(_details)}),
                        ]
                    ),
                    kind=_kind,
                )
            elif resp.status_code == 401:
                _status = mo.callout(
                    (
                        "❌ **Tapis session rejected (401).** Paste a fresh token under "
                        "**Session expired? Paste a token instead** above (Tapis UI → "
                        "your username → Copy Access Token), or clear this site's "
                        "cookies and reload to sign in again."
                        if from_cookie
                        else "❌ **Token rejected (401).** Likely expired — Tapis access "
                        "tokens last ~4 hours. Get a fresh one from the Tapis UI and click "
                        "Validate again."
                    ),
                    kind="danger",
                )
            elif resp.status_code == 403:
                _status = mo.callout(
                    "❌ **Wrong tenant (403).** The embed service only accepts tokens from the "
                    "`icicleai` tenant. Make sure you're logged into the right Tapis UI.",
                    kind="danger",
                )
            else:
                _status = mo.callout(
                    f"❌ Validation failed [{resp.status_code}]: {resp.text[:200]}",
                    kind="danger",
                )
        except requests.RequestException as exc:
            _status = mo.callout(
                f"❌ **Network error** while validating: `{exc}`. "
                "Is the embed service reachable from here?",
                kind="danger",
            )

    _status
    return chat_models, embed_model_info, model_limits, token


@app.cell(hide_code=True)
def _eval_config(os):
    """Environment-driven config, named to match `icicle-ai-embed-service`.

    Everything here is Tapis-token driven — the MLflow pod is gated the same way
    the AI services are, so metric logging reuses the token you already pasted
    rather than a service account. There is deliberately no local file-store
    fallback: an empty MLFLOW_TRACKING_URI simply disables metrics.
    """

    def _flag(name: str, default: str) -> bool:
        return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")

    MLFLOW_ENABLED = _flag("MLFLOW_ENABLED", "false")
    MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "").strip().rstrip("/")
    MLFLOW_EXPERIMENT = os.environ.get("MLFLOW_EXPERIMENT", "icicle-chatbook").strip()
    MLFLOW_TIMEOUT_SECONDS = float(os.environ.get("MLFLOW_TIMEOUT_SECONDS", "2.0"))

    # The sibling embed service logs only anonymous request shape. The chatbook
    # deliberately diverges — the questions, answers and judge rationales are the
    # point — but set MLFLOW_LOG_CONTENT=0 to match its posture exactly.
    MLFLOW_LOG_CONTENT = _flag("MLFLOW_LOG_CONTENT", "1")

    EVAL_ENABLED_DEFAULT = _flag("ICICLE_EVAL_ENABLED", "1")
    JUDGE_MODEL_ENV = os.environ.get("ICICLE_JUDGE_MODEL", "gpt-oss-120b").strip()

    # GenAI tracing is a separate surface from the run/metric logging above: it
    # feeds MLflow's Traces tab rather than the experiment table, and needs the
    # `mlflow-tracing` SDK because a span tree is not something worth hand-rolling
    # over REST. Defaults to following MLFLOW_ENABLED so one switch turns on both.
    MLFLOW_TRACING_ENABLED = _flag(
        "MLFLOW_TRACING_ENABLED", "true" if MLFLOW_ENABLED else "false"
    )
    return (
        EVAL_ENABLED_DEFAULT,
        JUDGE_MODEL_ENV,
        MLFLOW_ENABLED,
        MLFLOW_EXPERIMENT,
        MLFLOW_LOG_CONTENT,
        MLFLOW_TIMEOUT_SECONDS,
        MLFLOW_TRACING_ENABLED,
        MLFLOW_TRACKING_URI,
    )


@app.cell(hide_code=True)
def _tracing(
    MLFLOW_EXPERIMENT,
    MLFLOW_LOG_CONTENT,
    MLFLOW_TIMEOUT_SECONDS,
    MLFLOW_TRACING_ENABLED,
    MLFLOW_TRACKING_URI,
    os,
    threading,
):
    """MLflow GenAI tracing — the Traces tab, as opposed to the experiment table.

    Runs and metrics (see `EvalSession`) still go over raw REST. Spans do not:
    a trace is a tree with ids, parentage and timing, and hand-rolling that over
    REST would be a reimplementation of the SDK rather than an avoidance of it.

    Auth is the interesting part. The pod is behind the Tapis proxy, which wants
    `X-Tapis-Token`; the SDK only knows `Authorization: Bearer`. Unauthenticated,
    the proxy 302s to the OAuth page and serves a 200 HTML login form — the same
    trap `_api` and `_fetch_models` guard against with allow_redirects=False,
    except here the SDK owns the request and we cannot pass that flag. So the
    token is injected instead, through the one hook MLflow routes *every*
    outgoing tracking request through (`rest_utils.http_request` →
    `resolve_request_headers`).
    """

    # Read per request, not captured at registration: a user who revalidates with
    # a fresh token mid-session must not keep sending the expired one.
    TAPIS_TOKEN_HOLDER = {"value": None}

    class _NullSpan:
        """Stands in when tracing is off, so callers never branch on it."""

        def set_inputs(self, *_a, **_k) -> None:
            pass

        def set_outputs(self, *_a, **_k) -> None:
            pass

        def set_attributes(self, *_a, **_k) -> None:
            pass

    class _NullCtx:
        def __enter__(self):
            return _NullSpan()

        def __exit__(self, *_exc) -> bool:
            return False

    class _SafeSpan:
        """A live span whose setters can never raise into the RAG loop.

        The call sites sit in the middle of `answer_question` — one of them
        outside any try — so an exception from a setter would surface as a failed
        answer or a traceback in the transcript. Recording a span is never worth
        that, so every setter is swallowed here rather than guarded at each site.
        """

        def __init__(self, span) -> None:
            self._span = span

        def _safe(self, method: str, value) -> None:
            try:
                getattr(self._span, method)(value)
            except Exception:
                pass

        def set_inputs(self, v) -> None:
            self._safe("set_inputs", v)

        def set_outputs(self, v) -> None:
            self._safe("set_outputs", v)

        def set_attributes(self, v) -> None:
            self._safe("set_attributes", v)

    class _SpanCtx:
        """Wraps `mlflow.start_span` so inputs can be attached on entry.

        `start_span` takes `attributes`, not `inputs` — inputs live on the span
        object and are set once it exists. Doing that here keeps every call site
        a plain `with tracer.span(...) as span`.
        """

        def __init__(self, cm, inputs) -> None:
            self._cm = cm
            self._inputs = inputs

        def __enter__(self):
            span = _SafeSpan(self._cm.__enter__())
            if self._inputs is not None:
                span.set_inputs(self._inputs)
            return span

        def __exit__(self, *exc) -> bool:
            try:
                return self._cm.__exit__(*exc)
            except Exception:
                # Never let a failed export mask (or invent) an error in the
                # traced code itself.
                return False

    class Tracer:
        """Fail-open span emitter. Mirrors EvalSession's posture exactly: every
        failure is recorded and swallowed, because an observability feature that
        can break an answer is worse than no observability feature."""

        def __init__(self) -> None:
            self.enabled = bool(MLFLOW_TRACING_ENABLED and MLFLOW_TRACKING_URI)
            self.error: str | None = None
            self.ready = False
            self.lock = threading.Lock()
            self.mlflow = None
            self.Document = None
            # One init attempt per token. `_ensure_ready` runs on the answer path,
            # and MLflow retries failed HTTP with backoff — so a sleeping pod would
            # otherwise stall *every* question, several seconds at a time, which is
            # exactly the delay this whole layer promises never to introduce.
            self.attempted_for: str | None = None
            # MLFLOW_LOG_CONTENT=0 means metrics-only, and a span's inputs and
            # outputs are content — questions, answers, chunk text. Honour the
            # same switch here or the flag would silently stop meaning anything.
            self.redact = not MLFLOW_LOG_CONTENT

        def _ensure_ready(self) -> bool:
            """Import, register and resolve the experiment on first real use.

            Deferred because `set_experiment` is an authenticated call: at import
            time there is no token yet, and eagerly failing would disable tracing
            for the whole session over a race with the login step.
            """
            if self.ready or not self.enabled:
                return self.ready
            with self.lock:
                if self.ready:
                    return True
                tok = TAPIS_TOKEN_HOLDER["value"]
                if not tok or self.attempted_for == tok:
                    return False
                self.attempted_for = tok
                try:
                    # Set before the import: MLflow reads these per request, and
                    # the defaults (5 retries with backoff) are tuned for batch
                    # jobs, not for something sitting in front of a chat turn.
                    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
                    os.environ.setdefault(
                        "MLFLOW_HTTP_REQUEST_TIMEOUT", str(int(MLFLOW_TIMEOUT_SECONDS))
                    )

                    import mlflow
                    from mlflow.entities import Document
                    from mlflow.tracking.request_header.abstract_request_header_provider import (
                        RequestHeaderProvider,
                    )
                    from mlflow.tracking.request_header.registry import (
                        _request_header_provider_registry as _registry,
                    )

                    class TapisRequestHeaderProvider(RequestHeaderProvider):
                        def in_context(self) -> bool:
                            return bool(TAPIS_TOKEN_HOLDER["value"])

                        def request_headers(self) -> dict:
                            tok = TAPIS_TOKEN_HOLDER["value"]
                            # Cookie as well as header: the proxy accepts either,
                            # and every hand-written call in this notebook sends
                            # both. `Cookie` is just a header, so one hook covers it.
                            return {
                                "X-Tapis-Token": tok,
                                "Cookie": f"X-Tapis-Token={tok}",
                            }

                    # Registering twice is not idempotent — `resolve_request_headers`
                    # *concatenates* duplicate keys, so a second registration would
                    # send `X-Tapis-Token: "<tok> <tok>"` and fail auth on every
                    # request. A reactive notebook re-runs cells freely, so guard by
                    # class name rather than trusting this to run once.
                    if not any(
                        type(p).__name__ == "TapisRequestHeaderProvider" for p in _registry
                    ):
                        _registry.register(TapisRequestHeaderProvider)

                    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
                    mlflow.set_experiment(MLFLOW_EXPERIMENT)
                    self.mlflow = mlflow
                    self.Document = Document
                    self.ready = True
                    self.error = None
                except Exception as exc:
                    self.error = f"tracing unavailable — {exc}"
                return self.ready

        def span(self, name: str, span_type: str, inputs: dict | None = None):
            if not self._ensure_ready():
                return _NullCtx()
            try:
                return _SpanCtx(
                    self.mlflow.start_span(name=name, span_type=span_type),
                    None if self.redact else inputs,
                )
            except Exception as exc:
                self.error = f"span failed — {exc}"
                return _NullCtx()

        def documents(self, results: list[dict]) -> list:
            """Vector-service rows → `Document`s, the shape the RETRIEVER span type
            requires. It is what unlocks MLflow's built-in RAG judges
            (RetrievalGroundedness / RetrievalRelevance / RetrievalSufficiency);
            an untyped span is invisible to them.
            """
            if not self.ready:
                return []
            docs = []
            for i, r in enumerate(results):
                meta = r.get("metadata") or {}
                docs.append(
                    self.Document(
                        id=f"{meta.get('doc_id', '?')}#{meta.get('chunk_index', i)}",
                        # Redacted mode keeps the retrieval *shape* — ids, scores,
                        # provenance — and drops only the text.
                        page_content=(
                            "" if self.redact else " ".join(r.get("chunks") or [])
                        ),
                        metadata={
                            "score": r.get("score"),
                            "source": meta.get("source"),
                            "chunk_index": meta.get("chunk_index"),
                        },
                    )
                )
            return docs

        @property
        def status(self) -> str:
            if not self.enabled:
                return "off"
            if self.error:
                return "error"
            return "ok" if self.ready else "pending"

    tracer = Tracer()
    return TAPIS_TOKEN_HOLDER, tracer


@app.cell(hide_code=True)
def _tracing_token(TAPIS_TOKEN_HOLDER, token):
    # Republish the validated token wherever the SDK can reach it. Reactive, so a
    # revalidation propagates to the header provider without re-registering it.
    TAPIS_TOKEN_HOLDER["value"] = token
    return


@app.cell(hide_code=True)
def _probe_state(mo):
    # model id -> True (answered) / False (didn't). Written from the probe thread.
    get_health, set_health = mo.state({})
    get_probing, set_probing = mo.state(False)

    # Remembers the picked models across the re-render new health causes. Set
    # from the dropdowns' own cell, so no self-loop.
    get_picks, set_picks = mo.state({})

    # A counter, not a run_button: the launcher needs to tell a fresh click from
    # a stale True, and `value` here increments once per press.
    recheck_button = mo.ui.button(
        value=0,
        on_click=lambda clicks: clicks + 1,
        label="🔄 Re-check",
        tooltip="Ping every model again.",
    )

    # Plain dict, not state: the launcher must not re-run when this changes, or
    # recording a launch would immediately trigger another one.
    PROBE_GUARD = {"signature": None}
    return (
        PROBE_GUARD,
        get_health,
        get_picks,
        get_probing,
        recheck_button,
        set_health,
        set_picks,
        set_probing,
    )


@app.cell(hide_code=True)
def _model_probe(
    PROBE_GUARD,
    ThreadPoolExecutor,
    chat_models,
    litellm_chat,
    mo,
    recheck_button,
    set_health,
    set_probing,
    token,
):
    """Ping every model once, in the background, as soon as a token validates.

    `/v1/models` lists what the proxy is *configured* with, not what answers — a
    listed model can be undeployed, out of quota, or 500ing. The check runs on its
    own so the dropdowns are already marked by the time anyone opens them, and in
    a thread so a slow model never holds up the rest of the notebook.
    """
    _signature = (token, tuple(chat_models), recheck_button.value)

    def _probe_all(models: list[str], tok: str) -> None:
        def _one(model: str) -> tuple[str, bool]:
            out = litellm_chat(
                tok,
                model,
                [{"role": "user", "content": "ping"}],
                max_tokens=1,
                temperature=0.0,
                timeout=25,
            )
            return model, not out.get("error")

        try:
            with ThreadPoolExecutor(max_workers=8) as pool:
                set_health(dict(pool.map(_one, models)))
        finally:
            set_probing(False)

    if token and chat_models and PROBE_GUARD["signature"] != _signature:
        PROBE_GUARD["signature"] = _signature
        set_probing(True)
        mo.Thread(target=_probe_all, args=(list(chat_models), token), daemon=True).start()
    return


@app.cell(hide_code=True)
def _helpers(
    Any, EMBED_BASE_URL, LITELLM_BASE_URL, VECTOR_BASE_URL, requests, time, tracer
):
    def approx_tokens(text: str) -> int:
        return max(1, int(len(text.split()) * 1.3))

    def chunk_by_token_budget(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
        words = text.split()
        if not words:
            return []
        max_words = max(20, int(max_tokens / 1.3))
        overlap_words = max(0, min(max_words - 1, int(overlap_tokens / 1.3)))

        chunks: list[str] = []
        i = 0
        while i < len(words):
            j = min(len(words), i + max_words)
            chunks.append(" ".join(words[i:j]))
            if j == len(words):
                break
            i = max(0, j - overlap_words)
        return chunks

    def extract_embedding(response_json: dict) -> list[float]:
        if isinstance(response_json.get("embedding"), list):
            return response_json["embedding"]
        data = response_json.get("data")
        if isinstance(data, list) and data and isinstance(data[0], dict):
            emb = data[0].get("embedding")
            if isinstance(emb, list):
                return emb
        embeddings = response_json.get("embeddings")
        if isinstance(embeddings, list) and embeddings and isinstance(embeddings[0], list):
            return embeddings[0]
        raise ValueError(f"Could not parse embedding response: {response_json}")

    def call_embed(
        token: str,
        text: str,
        input_type: str,
        instruction: str | None = None,
    ) -> list[float]:
        headers = {"X-Tapis-Token": token, "Content-Type": "application/json"}
        cookies = {"X-Tapis-Token": token}
        payloads = [
            {
                "input": [text],
                "input_type": input_type,
                "instruction": instruction,
                "normalize": True,
            },
            {
                "input": text,
                "input_type": input_type,
                "instruction": instruction,
                "normalize": True,
            },
        ]
        last_error = None
        for payload in payloads:
            try:
                resp = requests.post(
                    f"{EMBED_BASE_URL}/v1/embed",
                    headers=headers,
                    cookies=cookies,
                    json=payload,
                    timeout=120,
                )
                if resp.status_code == 200:
                    return extract_embedding(resp.json())
                last_error = f"{resp.status_code}: {resp.text[:200]}"
            except requests.RequestException as exc:
                last_error = str(exc)
        raise RuntimeError(f"Embedding call failed. Last error: {last_error}")

    def store_chunk(
        token: str,
        embedding: list[float],
        chunk_text: str,
        collection: str,
        topic: str | None,
        metadata: dict[str, Any],
    ) -> dict:
        headers = {"X-Tapis-Token": token, "Content-Type": "application/json"}
        cookies = {"X-Tapis-Token": token}
        payload = {
            "embedding": embedding,
            "collection": collection,
            "topic": topic or None,
            "chunks": [chunk_text],
            "token_ids": [approx_tokens(chunk_text)],
            "embedding_model": "embed-service-default",
            "metadata": metadata,
        }
        resp = requests.post(
            f"{VECTOR_BASE_URL}/v1/embeddings",
            headers=headers,
            cookies=cookies,
            json=payload,
            timeout=120,
        )
        if resp.status_code != 201:
            raise RuntimeError(f"Store failed [{resp.status_code}]: {resp.text[:300]}")
        return resp.json()

    def retrieve_chunks(
        token: str,
        query_embedding: list[float],
        collection: str,
        topic: str | None,
        top_k: int,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[dict]:
        headers = {"X-Tapis-Token": token, "Content-Type": "application/json"}
        cookies = {"X-Tapis-Token": token}
        payload: dict[str, Any] = {
            "query_embedding": query_embedding,
            "top_k": top_k,
            "collection": collection,
            "topic": topic or None,
        }
        if metadata_filter:
            payload["filter"] = {"conditions": metadata_filter}
        resp = requests.post(
            f"{VECTOR_BASE_URL}/v1/retrieve",
            headers=headers,
            cookies=cookies,
            json=payload,
            timeout=120,
        )
        if resp.status_code == 404:
            # Collections are per user now, and one only exists once you've
            # stored something in it — so this is "nothing ingested yet".
            raise RuntimeError(
                f"You have nothing in collection `{collection}` yet — ingest a document first."
            )
        if resp.status_code != 200:
            raise RuntimeError(f"Retrieve failed [{resp.status_code}]: {resp.text[:300]}")
        return resp.json().get("results", [])

    def rerank_chunks(
        token: str,
        query_embedding: list[float],
        query_text: str,
        collection: str,
        topic: str | None,
        top_k: int,
        method: str,
    ) -> list[dict]:
        """Retrieve a wider shortlist and let the service reorder it.

        Each row keeps `score` (the cosine from the vector search) and gains
        `rerank_score`, which is what the order is based on.
        """
        headers = {"X-Tapis-Token": token, "Content-Type": "application/json"}
        cookies = {"X-Tapis-Token": token}
        payload: dict[str, Any] = {
            "query_embedding": query_embedding,
            "query_text": query_text,
            "collection": collection,
            "topic": topic or None,
            "top_k": top_k,
            # Enough headroom for reranking to matter, small enough that the
            # cross-encoder (one model pass per candidate) stays quick on CPU.
            "fetch_k": max(20, top_k * 5),
            "method": method,
        }
        resp = requests.post(
            f"{VECTOR_BASE_URL}/v1/rerank",
            headers=headers,
            cookies=cookies,
            json=payload,
            timeout=180,
        )
        if resp.status_code == 404:
            raise RuntimeError(
                f"You have nothing in collection `{collection}` yet — ingest a document first."
            )
        if resp.status_code == 503:
            raise RuntimeError(
                f"The `{method}` reranker isn't installed on the vector service. "
                "Pick another rerank method in the settings."
            )
        if resp.status_code != 200:
            raise RuntimeError(f"Rerank failed [{resp.status_code}]: {resp.text[:300]}")
        return resp.json().get("results", [])

    def list_collections(token: str, limit: int, offset: int) -> dict:
        """GET /v1/collections — one page of the caller's own collections.

        Returns the whole body: `collections` for this page and `total` for
        the page count. `detail=full` is needed for `topics`, which the table
        shows; the default `basic` listing returns it as null. Only the page
        on screen is fetched, since `full` costs two Qdrant calls per row.
        """
        resp = requests.get(
            f"{VECTOR_BASE_URL}/v1/collections",
            params={"detail": "full", "limit": limit, "offset": offset},
            headers={"X-Tapis-Token": token},
            cookies={"X-Tapis-Token": token},
            timeout=60,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"[{resp.status_code}] {resp.text[:200]}")
        return resp.json()

    def get_collection(token: str, collection: str) -> dict | None:
        """GET /v1/collections/{name} → full detail, or None if it's gone."""
        from urllib.parse import quote

        resp = requests.get(
            f"{VECTOR_BASE_URL}/v1/collections/{quote(collection, safe='')}",
            headers={"X-Tapis-Token": token},
            cookies={"X-Tapis-Token": token},
            timeout=60,
        )
        if resp.status_code == 404:
            return None
        if resp.status_code != 200:
            raise RuntimeError(f"[{resp.status_code}] {resp.text[:200]}")
        return resp.json()

    def delete_collection(token: str, collection: str) -> int:
        """DELETE /v1/collections/{name} → number of embeddings removed."""
        from urllib.parse import quote

        resp = requests.delete(
            f"{VECTOR_BASE_URL}/v1/collections/{quote(collection, safe='')}",
            headers={"X-Tapis-Token": token},
            cookies={"X-Tapis-Token": token},
            timeout=120,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"[{resp.status_code}] {resp.text[:200]}")
        return resp.json().get("deleted", 0)

    def _problem(resp) -> tuple[str, str]:
        """(code, detail) from a v2 problem document, or ("", text)."""
        try:
            body = resp.json()
            return str(body.get("code") or ""), str(body.get("detail") or body)[:300]
        except ValueError:
            return "", resp.text[:300]

    def get_shared_collection(token: str, name: str) -> dict | None:
        """GET /v2/collections?scope=shared → that collection's summary, or None.

        The summary carries `points`, `vector_dim`, `hybrid_enabled` and the
        declared `embedding_model` — what a client needs to query it correctly.
        Raises when the service has no v2 API or rejects the call.
        """
        offset = 0
        while offset is not None:
            resp = requests.get(
                f"{VECTOR_BASE_URL}/v2/collections",
                params={"scope": "shared", "limit": 100, "offset": offset},
                headers={"X-Tapis-Token": token},
                cookies={"X-Tapis-Token": token},
                timeout=60,
                allow_redirects=False,
            )
            if resp.status_code == 404:
                raise RuntimeError(
                    "the vector service has no v2 API yet (GET /v2/collections → 404)"
                )
            if resp.status_code != 200:
                raise RuntimeError(f"[{resp.status_code}] {_problem(resp)[1]}")
            body = resp.json()
            for c in body.get("collections") or []:
                if c.get("collection") == name:
                    return c
            offset = body.get("next_offset")
        return None

    def search_v2(
        token: str,
        *,
        collection: str,
        query_embedding: list[float],
        query_text: str,
        top_k: int,
        mode: str = "hybrid",
        embedding_model: str | None = None,
        topic: str | None = None,
    ) -> list[dict]:
        """POST /v2/search. `embedding_model` lets the service reject a query
        embedded with a different model than the collection was built with
        (409), instead of returning confident nonsense."""
        payload: dict[str, Any] = {
            "collection": collection,
            "mode": mode,
            "query_embedding": query_embedding,
            "query_text": query_text,
            "top_k": top_k,
        }
        if embedding_model:
            payload["embedding_model"] = embedding_model
        if topic:
            payload["filter"] = {"topic": topic}
        resp = requests.post(
            f"{VECTOR_BASE_URL}/v2/search",
            headers={"X-Tapis-Token": token, "Content-Type": "application/json"},
            cookies={"X-Tapis-Token": token},
            json=payload,
            timeout=120,
            allow_redirects=False,
        )
        code, detail = _problem(resp) if resp.status_code != 200 else ("", "")
        # Collections made before v2 have no keyword index: plain similarity works.
        if code == "sparse_index_missing" and mode in ("hybrid", "keyword"):
            return search_v2(
                token,
                collection=collection,
                query_embedding=query_embedding,
                query_text=query_text,
                top_k=top_k,
                mode="similarity",
                embedding_model=embedding_model,
                topic=topic,
            )
        if code == "embedding_model_mismatch":
            raise RuntimeError(
                "the shared collection was built with a different embedding model "
                f"than the embed service uses now — {detail}"
            )
        if resp.status_code == 404:
            raise RuntimeError(f"shared collection `{collection}` was not found")
        if resp.status_code != 200:
            raise RuntimeError(f"Search failed [{resp.status_code}]: {detail}")
        hits = resp.json().get("results", [])
        # A point may carry its passage in `text` rather than `chunks`; the
        # prompt and the Sources panel both read `chunks`.
        for h in hits:
            if not h.get("chunks") and h.get("text"):
                h["chunks"] = [h["text"]]
        return hits

    def litellm_chat(
        token: str,
        model: str,
        messages: list[dict],
        *,
        temperature: float = 0.5,
        max_tokens: int = 4096,
        logprobs: bool = False,
        top_logprobs: int = 0,
        timeout: int = 120,
    ) -> dict[str, Any]:
        """One OpenAI-compatible call to the LiteLLM proxy.

        Returns ``{"content", "raw", "error"}`` — errors come back as strings so
        every caller (answers *and* the judge) can render them inline.

        `allow_redirects=False` is load-bearing: unauthenticated, the pod 302s to
        the Tapis OAuth page, which then serves a 200 HTML login form. Following
        redirects would make an auth failure look like success and surface much
        later as a confusing JSONDecodeError.
        """
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if logprobs:
            payload["logprobs"] = True
            if top_logprobs:
                payload["top_logprobs"] = top_logprobs

        try:
            resp = requests.post(
                f"{LITELLM_BASE_URL}/v1/chat/completions",
                headers={"X-Tapis-Token": token, "Content-Type": "application/json"},
                cookies={"X-Tapis-Token": token},
                json=payload,
                timeout=timeout,
                allow_redirects=False,
            )
        except requests.RequestException as exc:
            return {"content": "", "raw": None, "error": f"❌ Chat request failed: {exc}"}

        if 300 <= resp.status_code < 400:
            return {
                "content": "",
                "raw": None,
                "error": (
                    "❌ **Not authenticated for LiteLLM.** The request was redirected to "
                    "the Tapis login page — the token is missing, expired, or not valid "
                    "for the `tacc` tenant."
                ),
            }
        if resp.status_code != 200:
            return {
                "content": "",
                "raw": None,
                "error": f"❌ Chat HTTP {resp.status_code}: {resp.text[:300]}",
            }

        try:
            body = resp.json()
            choice = (body.get("choices") or [{}])[0]
            content = (choice.get("message") or {}).get("content")
        except (ValueError, AttributeError, IndexError) as exc:
            return {
                "content": "",
                "raw": None,
                "error": f"❌ Unexpected chat response shape: {exc}",
            }

        if not isinstance(content, str):
            return {
                "content": "",
                "raw": body,
                "error": "❌ Chat response had no message content.",
            }
        return {
            "content": content,
            "raw": body,
            "error": None,
            # "length" means the reply hit max_tokens and was cut off.
            "finish_reason": choice.get("finish_reason"),
            "usage": body.get("usage") or {},
        }

    ANSWER_STYLES = {
        "short": "Answer in two to four sentences.",
        "medium": "Answer in one to three short paragraphs.",
        "long": (
            "Give a thorough, well-organised answer: explain fully, include every "
            "relevant detail from the context, and use short paragraphs or bullet "
            "points where they help."
        ),
    }

    def build_rag_messages(
        question: str,
        context: str,
        history: list[dict] | None = None,
        max_turns: int = 3,
        max_answer_chars: int = 1500,
        answer_style: str = "long",
    ) -> list[dict]:
        """Compose the OpenAI-style message array for one grounded answer.

        Prior turns go in as genuine `user`/`assistant` messages rather than being
        stitched into one string, so each model applies its own chat template.
        Capped at the last `max_turns` with answers truncated — with no
        clear-conversation control, that cap is what bounds the prompt.
        """
        messages: list[dict] = [
            {
                "role": "system",
                "content": (
                    "You are a RAG assistant.\n"
                    "Use only the provided context to answer the user question.\n"
                    "If the answer is not in the context, say: "
                    "'I don't have enough information in the provided context.'\n"
                    "Write in plain language a non-specialist can follow, and stay "
                    "factual. Answer directly — don't open with phrases like "
                    "'Based on the provided context'.\n"
                    + ANSWER_STYLES.get(answer_style, ANSWER_STYLES["long"])
                ),
            }
        ]
        for turn in [t for t in (history or []) if not t.get("error")][-max_turns:]:
            messages.append({"role": "user", "content": turn.get("question", "")})
            messages.append(
                {"role": "assistant", "content": (turn.get("answer") or "")[:max_answer_chars]}
            )
        messages.append(
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion:\n{question}"}
        )
        return messages

    def build_context_block(results: list[dict]) -> str:
        """The retrieved chunks, formatted as the context the model is grounded on."""
        blocks = []
        for i, item in enumerate(results, start=1):
            chunk_text = " ".join(item.get("chunks") or [])
            score = item.get("score")
            score_str = f"{score:.3f}" if isinstance(score, (int, float)) else str(score)
            blocks.append(f"[Chunk {i} | score={score_str}]\n{chunk_text}")
        return "\n\n".join(blocks)

    def answer_question(
        token: str,
        question: str,
        *,
        collection: str,
        topic: str | None,
        top_k: int,
        chat_model: str,
        history: list[dict] | None = None,
        rerank: str | None = None,
        answer_style: str = "long",
        max_tokens: int = 3000,
        context_window: int | None = None,
        search: dict | None = None,
    ) -> dict[str, Any]:
        """One full RAG round-trip: embed the question → retrieve → chat.

        `search`, when given (`{"mode", "embedding_model"}`), queries a shared
        collection through the v2 `/search` endpoint instead of the v1
        retrieve/rerank calls used for personal collections.

        `max_tokens` caps the reply; `context_window`, when the model publishes
        one, shrinks that cap further so prompt + reply always fit.

        `rerank` names a vector-service rerank method ('mmr', 'cosine_rescore',
        'cross_encoder'); None is plain top-k vector search.

        `history`, when given, is folded into the message array only — the query
        that gets embedded is always the bare question, so chunk selection stays
        reproducible and doesn't drift with the conversation.

        Returns ``{"answer", "results", "context", "timings", "error"}``. Failures
        come back as an ``error`` string rather than an exception so callers can
        render them inline without their own try/except.
        """
        timings = {"embed_ms": 0.0, "retrieve_ms": 0.0, "chat_ms": 0.0}
        blank = {
            "answer": "",
            "results": [],
            "context": "",
            "timings": timings,
            "truncated": False,
            "usage": {},
        }

        question = question.strip()
        if not question:
            return {**blank, "error": "Please type a question."}

        with tracer.span("rag_turn", "CHAIN", {"question": question}) as _turn_span:
            out = _answer_question_traced(
                token,
                question,
                collection=collection,
                topic=topic,
                top_k=top_k,
                chat_model=chat_model,
                history=history,
                rerank=rerank,
                answer_style=answer_style,
                max_tokens=max_tokens,
                context_window=context_window,
                search=search,
                timings=timings,
                blank=blank,
            )
            _turn_span.set_outputs(None if tracer.redact else out.get("answer"))
            _turn_span.set_attributes(
                {
                    "topic": topic or "",
                    "top_k": top_k,
                    "rerank": rerank or "none",
                    "chunks_retrieved": len(out.get("results") or []),
                    **{k: round(v, 1) for k, v in out["timings"].items()},
                }
            )
            return out

    def _answer_question_traced(
        token: str,
        question: str,
        *,
        collection: str,
        topic: str | None,
        top_k: int,
        chat_model: str,
        history: list[dict] | None,
        rerank: str | None,
        answer_style: str,
        max_tokens: int,
        context_window: int | None,
        search: dict | None,
        timings: dict,
        blank: dict,
    ) -> dict[str, Any]:
        """The body of `answer_question`, split out so the CHAIN span can wrap it
        as a unit and still see the return value."""

        _t0 = time.perf_counter()
        try:
            with tracer.span("embed_query", "EMBEDDING", {"text": question}) as _sp:
                query_vec = call_embed(
                    token=token,
                    text=question,
                    input_type="query",
                    instruction="Represent this query for retrieving relevant passages.",
                )
                _sp.set_attributes({"dim": len(query_vec)})
        except Exception as exc:
            return {**blank, "error": f"❌ Embed call failed: {exc}"}
        timings["embed_ms"] = (time.perf_counter() - _t0) * 1000

        _t0 = time.perf_counter()
        try:
            # RETRIEVER, specifically: the built-in RAG judges key off the span
            # type, and its outputs must be `Document`s for them to see the chunks.
            with tracer.span(
                "retrieve",
                "RETRIEVER",
                {"query": question, "top_k": top_k, "rerank": rerank or "none"},
            ) as _sp:
                if search:
                    results = search_v2(
                        token,
                        collection=collection,
                        query_embedding=query_vec,
                        query_text=question,
                        top_k=top_k,
                        mode=search.get("mode") or "hybrid",
                        embedding_model=search.get("embedding_model"),
                        topic=topic,
                    )
                elif rerank:
                    results = rerank_chunks(
                        token=token,
                        query_embedding=query_vec,
                        query_text=question,
                        collection=collection,
                        topic=topic,
                        top_k=top_k,
                        method=rerank,
                    )
                else:
                    results = retrieve_chunks(
                        token=token,
                        query_embedding=query_vec,
                        collection=collection,
                        topic=topic,
                        top_k=top_k,
                    )
                _sp.set_outputs(tracer.documents(results))
        except Exception as exc:
            return {**blank, "error": f"❌ Retrieval failed: {exc}"}
        timings["retrieve_ms"] = (time.perf_counter() - _t0) * 1000

        if not results:
            return {**blank, "error": "_No matching chunks found for that question._"}

        rag_context = build_context_block(results)
        messages = build_rag_messages(
            question, rag_context, history, answer_style=answer_style
        )
        # Leave room for the prompt itself when the model's window is known.
        if context_window:
            _prompt_tokens = sum(approx_tokens(m["content"]) for m in messages)
            max_tokens = max(128, min(max_tokens, context_window - _prompt_tokens - 64))

        _t0 = time.perf_counter()
        with tracer.span(
            "generate", "LLM", {"question": question, "context": rag_context}
        ) as _sp:
            chat = litellm_chat(token, chat_model, messages, max_tokens=max_tokens)
            _sp.set_attributes(
                {
                    "model": chat_model,
                    "chunks_in_context": len(results),
                    "max_tokens": max_tokens,
                    "finish_reason": chat.get("finish_reason") or "",
                    **{
                        f"usage_{k}": v
                        for k, v in (chat.get("usage") or {}).items()
                        if isinstance(v, (int, float))
                    },
                }
            )
            _sp.set_outputs(None if tracer.redact else chat.get("content"))
        timings["chat_ms"] = (time.perf_counter() - _t0) * 1000

        if chat["error"]:
            return {
                **blank,
                "results": results,
                "context": rag_context,
                "error": chat["error"],
            }

        return {
            "answer": chat["content"],
            "results": results,
            "context": rag_context,
            "timings": timings,
            "truncated": chat.get("finish_reason") == "length",
            "usage": chat.get("usage") or {},
            "error": None,
        }

    return (
        answer_question,
        build_context_block,
        build_rag_messages,
        call_embed,
        chunk_by_token_budget,
        delete_collection,
        get_collection,
        get_shared_collection,
        list_collections,
        litellm_chat,
        rerank_chunks,
        retrieve_chunks,
        search_v2,
        store_chunk,
    )


@app.cell(hide_code=True)
def _file_helpers():
    import io

    # Keep uploads small — this is a demo, and big PDFs mean many embed calls.
    MAX_UPLOAD_BYTES = 2 * 1024 * 1024  # 2 MB

    def extract_text_from_file(name: str, contents: bytes) -> str:
        """Pull plain text out of an uploaded PDF / DOCX / TXT / MD file."""
        lower = name.lower()
        if lower.endswith(".pdf"):
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(contents))
            pages = [(page.extract_text() or "").strip() for page in reader.pages]
            return "\n\n".join(p for p in pages if p)
        if lower.endswith(".docx"):
            import docx

            document = docx.Document(io.BytesIO(contents))
            return "\n".join(p.text for p in document.paragraphs if p.text.strip())
        # .txt, .md, or anything else — decode as UTF-8 text.
        return contents.decode("utf-8", errors="replace")

    return MAX_UPLOAD_BYTES, extract_text_from_file


@app.cell(hide_code=True)
def _doc_input(COLLECTION, mo):
    # Starts empty on purpose: a pre-filled example got ingested by people who
    # didn't notice it was there.
    document_input = mo.ui.text_area(
        value="",
        placeholder="Paste any text here — an article, a report section, meeting notes…",
        rows=8,
        full_width=True,
        label="**📄 Paste text**",
    )
    file_upload = mo.ui.file(
        filetypes=[".pdf", ".docx", ".txt", ".md"],
        multiple=False,
        kind="area",
        max_size=2 * 1024 * 1024,  # 2 MB cap, enforced client-side
        label="**📎 …and/or upload a file** — PDF, Word, TXT or Markdown, up to 2 MB",
    )
    ingest_button = mo.ui.run_button(label="🚀 Add document", kind="success")
    # A new name creates a new collection; an existing one adds to it.
    ingest_collection = mo.ui.text(value=COLLECTION, label="**Save into collection**")

    doc_input_view = mo.vstack(
        [
            mo.md(
                "## Step 2 · Add a document\n\n"
                "Paste text, upload a file, or both — then click **🚀 Add document**. "
                "Added one before? Skip this and pick it from "
                "**🗂️ Your saved collections** below."
            ),
            document_input,
            file_upload,
            mo.hstack([ingest_button, ingest_collection], justify="start", align="end", gap=1),
        ],
        gap=0.75,
    )
    return doc_input_view, document_input, file_upload, ingest_button, ingest_collection


@app.cell(hide_code=True)
def _doc_input_shown(doc_input_view, lab_mode):
    # Shown only in the RAG Lab. A separate cell so switching modes re-renders
    # this, not the inputs it holds — which would reset them.
    doc_input_view if lab_mode else None
    return


@app.cell(hide_code=True)
def _ingest_options(COLLECTION, mo):
    # Kept out of the model-settings cell on purpose: that cell re-runs when the
    # model health check lands, and these must not reset under the user.
    topic = mo.ui.text(
        value="general",
        label="**Label for this document** (optional — e.g. `paper-2024`, `notes`)",
        full_width=True,
    )
    max_chunk_tokens = mo.ui.slider(
        start=100, stop=600, step=50, value=300, label="**Passage size** (tokens)"
    )
    overlap_tokens = mo.ui.slider(
        start=0, stop=150, step=10, value=50, label="**Overlap between passages** (tokens)"
    )
    ingest_options_view = mo.accordion(
        {
            "**🔧 Advanced options for adding documents**": mo.vstack(
                [
                    mo.md(
                        "The document is split into passages before it is saved. "
                        "Smaller passages give more precise matches; larger ones "
                        "keep more surrounding context. A *token* is roughly ¾ of "
                        "a word. The defaults suit most documents."
                    ),
                    topic,
                    mo.hstack([max_chunk_tokens, overlap_tokens]),
                    mo.callout(
                        mo.md(
                            "A **collection** is a saved set of documents (default "
                            f"**`{COLLECTION}`**). Collections are private — only you "
                            "can see and search yours. Use the **label** to tell "
                            "documents apart inside one collection."
                        ),
                        kind="info",
                    ),
                ]
            )
        }
    )
    return ingest_options_view, max_chunk_tokens, overlap_tokens, topic


@app.cell(hide_code=True)
def _ingest_options_shown(ingest_options_view, lab_mode):
    # Shown only in the RAG Lab. A separate cell so switching modes re-renders
    # this, not the inputs it holds — which would reset them.
    ingest_options_view if lab_mode else None
    return


@app.cell(hide_code=True)
def _ingest(
    MAX_UPLOAD_BYTES,
    call_embed,
    chunk_by_token_budget,
    collection_slug,
    document_input,
    extract_text_from_file,
    file_upload,
    ingest_button,
    ingest_collection,
    max_chunk_tokens,
    mo,
    overlap_tokens,
    set_chat_target,
    store_chunk,
    token,
    topic,
    uuid,
):
    # This cell deliberately avoids `mo.stop`: `ingested` has to be bound on
    # every path, because the collections list keys off it to re-fetch, and a
    # stopped cell would leave it (and everything below it) un-run.
    def _resolve_sources():
        """→ (sources, error_output). Text box, file, or both — each becomes its
        own document, so retrieval can tell them apart by `source`."""
        sources = []
        uploaded = file_upload.value
        if uploaded:
            upload = uploaded[0]
            if len(upload.contents) > MAX_UPLOAD_BYTES:
                return [], mo.callout(
                    f"❌ **`{upload.name}` is too large** "
                    f"({len(upload.contents) / 1_048_576:.1f} MB). The limit is 2 MB — "
                    "upload a smaller file or paste an excerpt instead.",
                    kind="danger",
                )
            try:
                file_text = extract_text_from_file(upload.name, upload.contents).strip()
            except Exception as exc:
                return [], mo.callout(
                    f"❌ **Couldn't read `{upload.name}`:** {exc}", kind="danger"
                )
            if not file_text:
                return [], mo.callout(
                    f"❌ **No text found in `{upload.name}`.** Scanned or image-only "
                    "PDFs have no text layer — paste the text instead.",
                    kind="warn",
                )
            sources.append((file_text, upload.name))

        pasted = document_input.value.strip()
        if pasted:
            sources.append((pasted, "pasted text"))

        if not sources:
            return [], mo.callout(
                mo.md("**Nothing to add yet.** Paste some text, upload a file, or both."),
                kind="warn",
            )
        return sources, None

    ingested = 0

    if token is None:
        ingest_summary = mo.callout(
            mo.md("🔒 **Sign in first (Step 1)** to add documents."), kind="danger"
        )
    elif not ingest_button.value:
        ingest_summary = mo.md("")
    elif not collection_slug(ingest_collection.value):
        ingest_summary = mo.callout(
            "Name the collection to save into (letters or digits).", kind="warn"
        )
    else:
        _sources, _source_error = _resolve_sources()
        if _source_error is not None:
            ingest_summary = _source_error
        else:
            _plan = [
                (label, str(uuid.uuid4()), chunk_by_token_budget(
                    text, max_chunk_tokens.value, overlap_tokens.value
                ))
                for text, label in _sources
            ]
            _total = sum(len(chunks) for _, _, chunks in _plan)
            _failures: list[str] = []

            with mo.status.progress_bar(
                total=_total,
                title="Reading and saving your document",
                remove_on_exit=True,
            ) as _ingest_bar:
                for _label, _doc_id, _chunks in _plan:
                    for _idx, _chunk in enumerate(_chunks):
                        try:
                            _vec = call_embed(token, _chunk, input_type="document")
                            store_chunk(
                                token=token,
                                embedding=_vec,
                                chunk_text=_chunk,
                                collection=ingest_collection.value.strip(),
                                topic=topic.value,
                                metadata={
                                    "doc_id": _doc_id,
                                    "chunk_index": _idx,
                                    "chunk_count": len(_chunks),
                                    "source": _label,
                                },
                            )
                        except Exception as exc:
                            _failures.append(f"- `{_label}`, passage {_idx + 1}: {exc}")
                        _ingest_bar.update()

            ingested = _total - len(_failures)
            _what = " and ".join(f"`{label}`" for label, _, _ in _plan)
            if _failures:
                ingest_summary = mo.callout(
                    mo.md(
                        f"**Saved {ingested} of {_total} passages** from {_what}. "
                        "These failed:\n\n" + "\n".join(_failures)
                    ),
                    kind="danger",
                )
            else:
                ingest_summary = mo.callout(
                    mo.md(
                        f"**🎉 Document added** — {_what} saved as {_total} passages in "
                        f"`{collection_slug(ingest_collection.value)}`"
                        f"{f' (label `{topic.value}`)' if topic.value.strip() else ''}. "
                        "You can ask about it in **Step 3** below."
                    ),
                    kind="success",
                )
            if ingested:
                # Chat with what was just added, scoped to its label.
                set_chat_target(
                    {
                        "collection": collection_slug(ingest_collection.value),
                        "topic": topic.value.strip() or None,
                    }
                )

    return ingest_summary, ingested


@app.cell(hide_code=True)
def _ingest_summary_shown(ingest_summary, lab_mode):
    # Shown only in the RAG Lab. A separate cell so switching modes re-renders
    # this, not the inputs it holds — which would reset them.
    ingest_summary if lab_mode else None
    return


@app.cell(hide_code=True)
def _collections_state(mo, re):
    # The page state picks which page the fetch cell requests from the service.
    # The refresh counter is bumped to re-fetch the list.
    get_coll_page, set_coll_page = mo.state(0, allow_self_loops=True)
    get_coll_refresh, set_coll_refresh = mo.state(0)
    get_coll_notice, set_coll_notice = mo.state(None)
    # What the chat searches: {"collection", "topic"}, or None until you pick a
    # saved collection or ingest one. Self-loops for the same reason as the page.
    get_chat_target, set_chat_target = mo.state(None, allow_self_loops=True)
    # Names staged for deletion behind a confirmation, or None.
    get_del_pending, set_del_pending = mo.state(None)
    COLLECTIONS_PAGE_SIZE = 3

    def collection_slug(name: str) -> str:
        """The vector service's form of a collection name — it stores and lists
        them slugified, so `icicle-demo-collection` comes back as
        `icicle_demo_collection`. Compare names in this form."""
        return re.sub(r"[^a-z0-9]+", "_", (name or "").lower()).strip("_")

    return (
        COLLECTIONS_PAGE_SIZE,
        collection_slug,
        get_chat_target,
        get_coll_notice,
        get_coll_page,
        get_coll_refresh,
        get_del_pending,
        set_coll_notice,
        set_chat_target,
        set_del_pending,
        set_coll_page,
        set_coll_refresh,
    )


@app.cell(hide_code=True)
def _collections_fetch(
    COLLECTIONS_PAGE_SIZE, get_coll_page, get_coll_refresh, ingested, list_collections, token
):
    # Fetches only the page on screen. Re-runs on token validation, on a page
    # click, after every ingest, and on every refresh bump (Refresh, or a delete).
    get_coll_refresh()
    ingested  # noqa: B018 — referenced only so an ingest re-fetches the list
    coll_page = get_coll_page()
    user_collections, collections_total, collections_error = [], 0, None
    if token:
        try:
            _body = list_collections(
                token, COLLECTIONS_PAGE_SIZE, coll_page * COLLECTIONS_PAGE_SIZE
            )
            collections_total = _body.get("total", 0)
            _last = max(0, -(-collections_total // COLLECTIONS_PAGE_SIZE) - 1)
            if coll_page > _last:
                # A delete can leave you on a page that no longer exists.
                coll_page = _last
                _body = list_collections(
                    token, COLLECTIONS_PAGE_SIZE, coll_page * COLLECTIONS_PAGE_SIZE
                )
                collections_total = _body.get("total", 0)
            user_collections = _body.get("collections", [])
        except Exception as exc:
            collections_error = str(exc)
    return coll_page, collections_error, collections_total, user_collections


@app.cell(hide_code=True)
def _collections_view(
    COLLECTIONS_PAGE_SIZE,
    coll_page,
    collection_slug,
    collections_error,
    collections_total,
    get_chat_target,
    get_coll_notice,
    get_del_pending,
    mo,
    set_coll_page,
    set_coll_refresh,
    token,
    user_collections,
):
    _total = collections_total
    _pages = max(1, -(-_total // COLLECTIONS_PAGE_SIZE))
    _page = coll_page
    _start = _page * COLLECTIONS_PAGE_SIZE
    _active = collection_slug((get_chat_target() or {}).get("collection") or "")
    _rows = [
        {
            "In chat": "💬 Selected" if collection_slug(c.get("collection")) == _active else "",
            "Collection": c.get("collection"),
            "Passages": c.get("points", 0),
            # The service caps topics at 100 and flags the cut with `truncated`.
            "Labels": (", ".join(c.get("topics") or []) or "—")
            + (" …" if c.get("truncated") else ""),
        }
        for c in user_collections
    ]
    _active_rows = {str(i) for i, r in enumerate(_rows) if r["In chat"]}

    def _highlight(row_id, _column, _value):
        # The collection the chat is using stands out, so it's never in doubt.
        if str(row_id) in _active_rows:
            return {"backgroundColor": "rgba(34, 197, 94, 0.16)", "fontWeight": "600"}
        return {}

    # Paging is ours (numbered buttons below), so the table's own is off.
    # Always built, so the actions cell below can read it on every path.
    collections_table = mo.ui.table(
        _rows, selection="multi", pagination=False, style_cell=_highlight
    )
    use_in_chat_button = mo.ui.run_button(
        label="💬 Use in chat",
        kind="success",
        tooltip="Ask questions about the selected collection (select exactly one).",
    )
    delete_collections_button = mo.ui.run_button(
        label="🗑️ Delete selected…",
        kind="danger",
        tooltip="You'll be asked to confirm before anything is deleted.",
    )
    confirm_delete_button = mo.ui.run_button(label="Yes, delete permanently", kind="danger")
    cancel_delete_button = mo.ui.run_button(label="Cancel")

    _refresh = mo.ui.button(
        label="🔄 Refresh", on_click=lambda _: set_coll_refresh(lambda n: n + 1)
    )
    _page_buttons = [
        mo.ui.button(
            label=str(i + 1),
            kind="success" if i == _page else "neutral",
            on_click=lambda _, i=i: set_coll_page(i),
        )
        for i in range(_pages)
    ]

    _notice = get_coll_notice()
    _pending = get_del_pending()
    _heading = mo.md(
        "### 🗂️ Your saved collections\n\n"
        "Documents you added earlier are kept here. **Select one** and click "
        "**💬 Use in chat** to ask about it — the one in use is highlighted."
    )
    if not token:
        _body = mo.md("_Sign in (Step 1) to see your saved collections._")
    elif collections_error:
        _body = mo.callout(
            mo.md(f"❌ Couldn't list collections: {collections_error}"), kind="danger"
        )
    elif not _total:
        _body = mo.hstack(
            [mo.md("_Nothing saved yet — add a document above to create one._"), _refresh],
            justify="start",
            align="center",
        )
    else:
        _body = mo.vstack(
            [
                collections_table,
                mo.hstack(
                    [
                        mo.md(
                            f"Showing {_start + 1}–{_start + len(_rows)} of {_total}"
                        ),
                        mo.hstack(_page_buttons, justify="start", gap=0.25),
                    ],
                    justify="space-between",
                    align="center",
                ),
                mo.hstack(
                    [use_in_chat_button, delete_collections_button, _refresh],
                    justify="start",
                    gap=0.5,
                ),
            ]
        )

    if _pending:
        _confirm = mo.callout(
            mo.vstack(
                [
                    mo.md(
                        "**⚠️ Permanently delete "
                        + ", ".join(f"`{n}`" for n in _pending)
                        + "?** Every passage saved in "
                        + ("it" if len(_pending) == 1 else "them")
                        + " is removed. This can't be undone."
                    ),
                    mo.hstack(
                        [confirm_delete_button, cancel_delete_button],
                        justify="start",
                        gap=0.5,
                    ),
                ],
                gap=0.5,
            ),
            kind="danger",
        )
    else:
        _confirm = mo.md("")

    collections_view = mo.vstack(
        [
            _heading,
            _body,
            _confirm,
            mo.callout(mo.md(_notice[1]), kind=_notice[0]) if _notice else mo.md(""),
        ]
    )
    return (
        cancel_delete_button,
        collections_table,
        collections_view,
        confirm_delete_button,
        delete_collections_button,
        use_in_chat_button,
    )


@app.cell(hide_code=True)
def _collections_view_shown(collections_view, lab_mode):
    # Shown only in the RAG Lab. A separate cell so switching modes re-renders
    # this, not the inputs it holds — which would reset them.
    collections_view if lab_mode else None
    return


@app.cell(hide_code=True)
def _collections_actions(
    cancel_delete_button,
    collections_table,
    confirm_delete_button,
    delete_collection,
    delete_collections_button,
    get_del_pending,
    mo,
    set_chat_target,
    set_coll_notice,
    set_coll_refresh,
    set_del_pending,
    token,
    use_in_chat_button,
):
    mo.stop(
        not token
        or not (
            use_in_chat_button.value
            or delete_collections_button.value
            or confirm_delete_button.value
            or cancel_delete_button.value
        )
    )
    _selected = [row["Collection"] for row in collections_table.value]

    if use_in_chat_button.value:
        if len(_selected) != 1:
            set_coll_notice(
                ("warn", "Select **exactly one** collection, then click **💬 Use in chat**.")
            )
        else:
            set_chat_target({"collection": _selected[0], "topic": None})
            set_coll_notice(
                ("success", f"✅ Now asking about **`{_selected[0]}`** — go to **Step 3** below.")
            )
    elif delete_collections_button.value:
        # Two steps: this only stages the names; the confirm button deletes.
        if not _selected:
            set_coll_notice(("warn", "Select at least one collection to delete."))
        else:
            set_del_pending(_selected)
            set_coll_notice(None)
    elif cancel_delete_button.value:
        set_del_pending(None)
        set_coll_notice(("info", "Nothing was deleted."))
    else:
        _names = get_del_pending() or []
        _done, _failed = [], []
        with mo.status.spinner(title="Deleting…"):
            for _name in _names:
                try:
                    _done.append(f"`{_name}` ({delete_collection(token, _name)} passages)")
                except Exception as exc:
                    _failed.append(f"`{_name}`: {exc}")
        _lines = []
        if _done:
            _lines.append("🗑️ Deleted " + ", ".join(_done) + ".")
        if _failed:
            _lines.append("❌ Failed — " + "; ".join(_failed))
        set_del_pending(None)
        set_coll_notice(("danger" if _failed else "success", "\n\n".join(_lines)))
        set_coll_refresh(lambda n: n + 1)
    return


@app.cell(hide_code=True)
def _chat_section(lab_mode, mo):
    if lab_mode:
        _md = mo.md("""
        ## Step 3 · Ask questions

        Type a question about your document and click **Ask**. The AI answers using
        only the passages it finds in your document — under each answer you can open
        the exact passages it used. Your newest answer appears right under the
        question box; earlier questions are listed below it.
        """)
    else:
        _md = mo.md("## Step 2 · Chat with ICICLE AI")
    _md
    return


@app.cell(hide_code=True)
def _shared_kb(SHARED_COLLECTION, embed_model_info, get_shared_collection, token):
    """The shared ICICLE collection ICICLE Chat searches: its summary, or why
    it can't be used. Looked up once per sign-in, not on every mode switch."""
    shared_kb, shared_kb_problem = None, None
    if not SHARED_COLLECTION:
        shared_kb_problem = (
            "ICICLE Chat isn't set up on this server yet: no shared collection is "
            "configured (`KB_COLLECTION`)."
        )
    elif token:
        try:
            shared_kb = get_shared_collection(token, SHARED_COLLECTION)
            if shared_kb is None:
                shared_kb_problem = (
                    f"The shared collection `{SHARED_COLLECTION}` isn't declared on "
                    "the vector service."
                )
        except Exception as exc:
            shared_kb_problem = f"Couldn't reach the shared ICICLE collection: {exc}."
        # Same-size vectors from a different model would search without error and
        # return unrelated passages, so a mismatch is a hard stop.
        _embed_model = embed_model_info.get("model")
        _embed_dim = embed_model_info.get("dim")
        if shared_kb and _embed_dim and shared_kb.get("vector_dim") not in (None, _embed_dim):
            shared_kb_problem = (
                f"The shared collection holds {shared_kb['vector_dim']}-number "
                f"vectors, but the embed service makes {_embed_dim}."
            )
            shared_kb = None
        elif (
            shared_kb
            and _embed_model
            and shared_kb.get("embedding_model") not in (None, "", _embed_model)
        ):
            shared_kb_problem = (
                f"The shared collection was built with `{shared_kb['embedding_model']}`, "
                f"but the embed service runs `{_embed_model}`."
            )
            shared_kb = None
        elif shared_kb is not None and not shared_kb.get("points"):
            shared_kb_problem = (
                f"The shared collection `{SHARED_COLLECTION}` is empty — nothing "
                "has been added to it yet."
            )
            shared_kb = None
    return shared_kb, shared_kb_problem


@app.cell(hide_code=True)
def _chat_scope(
    SHARED_TOPIC,
    get_chat_target,
    get_coll_refresh,
    get_collection,
    ingested,
    lab_mode,
    mo,
    set_chat_target,
    shared_kb,
    token,
):
    """Which collection (and topic) the chat searches — the bridge between the
    collections list / ingest above and the chat below."""
    # Looked up by name rather than from the table, which only holds one page.
    # Re-runs after an ingest or delete so the counts and topics stay current.
    get_coll_refresh()
    ingested  # noqa: B018 — referenced only so an ingest re-fetches the target
    _target = get_chat_target()
    _info = None
    if lab_mode and token and _target:
        try:
            _info = get_collection(token, _target["collection"])
        except Exception:
            _info = None
    _topics = list(_info.get("topics") or []) if _info else []

    if not lab_mode:
        # ICICLE Chat: the shared collection, whole, with nothing to pick.
        chat_collection = shared_kb["collection"] if shared_kb else None
        chat_topic = SHARED_TOPIC
        _scope = mo.md("")
    else:
        # A collection that has since been deleted (or can't be fetched) can't
        # be chatted with, so it counts as nothing picked.
        chat_collection = _info["collection"] if _info else None
        chat_topic = (
            _target.get("topic") if _target and _target.get("topic") in _topics else None
        )
        _topic_select = mo.ui.dropdown(
            options={"All labels": "", **{t: t for t in _topics}},
            value=chat_topic or "All labels",
            label="**Only documents labelled**",
            on_change=lambda v: set_chat_target(
                lambda t: {**(t or {}), "topic": v or None}
            ),
        )
        _scope = (
            mo.hstack(
                [
                    mo.callout(
                        mo.md(
                            f"📚 **Now asking about `{chat_collection}`** "
                            f"— {_info.get('points', 0)} passages"
                        ),
                        kind="success",
                    ),
                    _topic_select,
                ],
                justify="start",
                align="center",
                gap=1,
            )
            if chat_collection
            else mo.md("")
        )
    _scope
    return chat_collection, chat_topic


@app.cell(hide_code=True)
def _config_form(
    EVAL_ENABLED_DEFAULT,
    chat_models,
    get_health,
    get_picks,
    get_probing,
    mo,
    recheck_button,
    set_picks,
):
    # Options come from the live /v1/models roster, so these rebuild once when you
    # validate a token — selections reset at that moment, by design.
    _answer_default = "llama4-17b" if "llama4-17b" in chat_models else chat_models[0]

    # ✅ / ❌ come from the background availability check; until it lands models
    # are listed bare rather than guessed at. The label carries the mark, the
    # value stays the plain model id, so nothing downstream strips anything.
    _health = get_health()

    def _label(model: str) -> str:
        if model not in _health:
            return model
        return f"✅ {model}" if _health[model] else f"❌ {model}"

    # Working models first — the ones you can actually pick.
    _ranked = sorted(chat_models, key=lambda m: (_health.get(m, True) is False, m))

    _choice = get_picks().get("chat")
    if _choice not in chat_models:
        _choice = _answer_default
    # Don't hand someone a model that just failed its ping.
    if _health.get(_choice) is False:
        _choice = next((m for m in _ranked if _health.get(m)), _choice)

    chat_model = mo.ui.dropdown(
        options={_label(m): m for m in _ranked},
        value=_label(_choice),
        label="**AI model**",
        on_change=lambda v: set_picks(lambda p: {**p, "chat": v}),
    )
    # Values are style keys; the token budget for each lives with the model
    # limits (next cell), where the model's own maximum is known.
    answer_length = mo.ui.radio(
        options={"Short": "short", "Medium": "medium", "Detailed": "long"},
        value="Detailed",
        inline=True,
        label="**Answer length**",
    )
    # On: the last few turns go to the model with each new question, so follow-ups
    # like "tell me more" make sense. Off: every question is answered on its own.
    remember = mo.ui.switch(
        value=True,
        label="**🧠 Remember the conversation** — follow-ups like “tell me more” work",
    )

    # Experiment settings — rendered with the checker model in a cell below.
    top_k = mo.ui.slider(
        start=1, stop=10, step=1, value=4, label="**Passages to read per question**"
    )
    # Values are the vector service's method names; "" skips reranking.
    rerank_method = mo.ui.dropdown(
        options={
            "Relevant and varied (recommended)": "mmr",
            "Most accurate, slowest": "cross_encoder",
            "Exact re-sort": "cosine_rescore",
            "Closest matches only": "",
        },
        value="Relevant and varied (recommended)",
        label="**How to pick passages**",
    )
    eval_enabled = mo.ui.switch(
        value=EVAL_ENABLED_DEFAULT, label="**Check each answer with a second AI**"
    )

    # One quiet line — which models answered, and a way to ask again. The reasons
    # a model is down are a backend problem, not something to put in front of
    # someone choosing from a dropdown.
    if get_probing():
        _health_line = mo.md("⏳ _Checking which models are available…_")
    elif _health:
        _up = sum(1 for ok in _health.values() if ok)
        _health_line = mo.hstack(
            [
                mo.md(f"_{_up} of {len(_health)} models are working right now (✅ / ❌ in the list)._"),
                recheck_button,
            ],
            justify="start",
            align="center",
            gap=1,
        )
    else:
        _health_line = mo.md("")

    _model_row = mo.hstack([chat_model, answer_length], justify="start", align="end", gap=3)
    # ICICLE Chat keeps it to the model and length; the conversation is always
    # remembered there, as any chat app does.
    chat_settings_view = _model_row
    lab_settings_view = mo.vstack(
        [mo.md("### ⚙️ Answer settings"), _model_row, _health_line, remember],
        gap=0.5,
    )
    return (
        answer_length,
        chat_model,
        chat_settings_view,
        eval_enabled,
        lab_settings_view,
        remember,
        rerank_method,
        top_k,
    )


@app.cell(hide_code=True)
def _settings_shown(chat_settings_view, lab_mode, lab_settings_view, shared_kb):
    # Separate from the widgets so switching modes doesn't reset them. ICICLE
    # Chat shows no settings while it can't answer — the note below says why.
    (
        lab_settings_view
        if lab_mode
        else (chat_settings_view if shared_kb else None)
    )
    return


@app.cell(hide_code=True)
def _model_limits_note(answer_length, chat_model, lab_mode, mo, model_limits):
    # Reply budget per answer length, in tokens (~¾ of a word each). The
    # model's own ceiling, when it publishes one, always wins.
    ANSWER_TOKENS = {"short": 400, "medium": 1200, "long": 3000}

    _limits = model_limits.get(chat_model.value) or {}
    model_context_tokens = _limits.get("context")
    _max_output = _limits.get("max_output")

    answer_max_tokens = ANSWER_TOKENS.get(answer_length.value, 3000)
    if _max_output:
        answer_max_tokens = min(answer_max_tokens, _max_output)
    if model_context_tokens:
        # Never let the reply claim more than half the window: the document
        # passages and the conversation need the rest.
        answer_max_tokens = min(answer_max_tokens, max(256, model_context_tokens // 2))

    def _words(tokens: int) -> str:
        return f"{int(tokens * 0.75):,}"

    _can = []
    if model_context_tokens:
        _can.append(f"read about {_words(model_context_tokens)} words at once")
    if _max_output:
        _can.append(f"write up to {_words(_max_output)} words in one reply")
    _cap = f"answers here can run to about **{_words(answer_max_tokens)} words**"
    (
        mo.md(
            f"📏 This model can {' and '.join(_can)}; {_cap}."
            if _can
            else f"📏 This model doesn't publish its length limits, so {_cap}."
        )
        if lab_mode
        else None
    )
    return answer_max_tokens, model_context_tokens


@app.cell(hide_code=True)
def _experiment_settings(
    JUDGE_MODEL_ENV,
    MLFLOW_ENABLED,
    MLFLOW_TRACKING_URI,
    chat_model,
    chat_models,
    eval_enabled,
    get_health,
    get_picks,
    lab_mode,
    mo,
    rerank_method,
    set_picks,
    top_k,
):
    # The checker is never the answering model — a model grading its own output
    # scores it generously — so the answering model isn't even offered here.
    _health = get_health()
    _others = [m for m in chat_models if m != chat_model.value]
    _ranked = sorted(_others, key=lambda m: (_health.get(m, True) is False, m))

    def _label(model: str) -> str:
        if model not in _health:
            return model
        return f"✅ {model}" if _health[model] else f"❌ {model}"

    _choice = get_picks().get("judge")
    if _choice not in _others:
        _choice = JUDGE_MODEL_ENV if JUDGE_MODEL_ENV in _others else None
    if _choice is None or _health.get(_choice) is False:
        _choice = next(
            (m for m in _ranked if _health.get(m) is not False),
            _ranked[0] if _ranked else None,
        )

    judge_model = mo.ui.dropdown(
        options={_label(m): m for m in _ranked},
        value=_label(_choice) if _choice else None,
        label="**Checker model** (never the same as the AI model)",
        on_change=lambda v: set_picks(lambda p: {**p, "judge": v}),
    )

    _checker = (
        mo.hstack([eval_enabled, judge_model], justify="start", align="center", gap=2)
        if _ranked
        else mo.md("_Answer checking needs a second model, and only one is available._")
    )
    _mlflow = (
        mo.md("_Scores are also recorded on the ICICLE MLflow server._")
        if MLFLOW_ENABLED and MLFLOW_TRACKING_URI
        else mo.md("")
    )

    _experiment = mo.accordion(
        {
            "**🔬 Experiment settings** — try different setups and compare the results": mo.vstack(
                [
                    mo.md(
                        "**1 · Finding passages**\n\n"
                        "Before answering, the app finds the passages of your "
                        "document closest to your question. Reading more passages "
                        "helps broad questions but adds noise to narrow ones."
                    ),
                    mo.hstack([top_k, rerank_method], justify="start", align="end", gap=2),
                    mo.md("---"),
                    mo.md(
                        "**2 · Checking answers**\n\n"
                        "A second AI rates each answer from 1 to 5: does it stick to "
                        "the document, answer the question, use the right passages, "
                        "and read clearly? Scores appear under the answer a few "
                        "seconds later."
                    ),
                    _checker,
                    _mlflow,
                ],
                gap=0.75,
            )
        }
    )
    _experiment if lab_mode else None
    return (judge_model,)


@app.cell(hide_code=True)
def _geval(Any, litellm_chat, re):
    """G-Eval: task intro → criteria → auto-generated CoT steps → form-filling.

    Faithful to the paper's structure. The one departure is scoring: G-Eval weights
    the score by output-token probability, which needs logprobs. We *ask* for them
    (`logprobs=True`) and compute the real weighted score when the backend passes
    them through; otherwise we fall back to the integer the judge wrote. Which path
    ran is recorded as `mode`, so the two are never silently mixed up.
    """

    GEVAL_DIMENSIONS = {
        "faithfulness": {
            "name": "Sticks to the document",
            "hint": "Is every claim backed by your document, with nothing made up?",
            "needs": ("question", "context", "answer"),
            "task": "You will be given a question, retrieved context, and an answer produced from that context.",
            "criteria": (
                "Faithfulness (1-5) — is every factual claim in the answer supported by the "
                "retrieved context? Penalise any claim that is not stated in or entailed by the "
                "context, however plausible it sounds. An answer that correctly says it lacks "
                "information scores high, not low."
            ),
        },
        "answer_relevance": {
            "name": "Answers the question",
            "hint": "Does it address what you actually asked, without dodging or padding?",
            "needs": ("question", "answer"),
            "task": "You will be given a question and an answer.",
            "criteria": (
                "Answer relevance (1-5) — does the answer actually address what was asked? "
                "Penalise evasion, padding, and answers to a different question. Judge only "
                "relevance to the question, not factual correctness."
            ),
        },
        "context_relevance": {
            "name": "Found the right passages",
            "hint": "Were the passages pulled from your document useful for this question?",
            # Deliberately never sees the answer: this scores the *retriever*, so
            # a good answer must not be able to rescue a bad chunk set.
            "needs": ("question", "context"),
            "task": "You will be given a question and the context chunks retrieved for it.",
            "criteria": (
                "Context relevance (1-5) — how useful is the retrieved context for answering "
                "this question? Penalise chunks that are off-topic or redundant, and penalise "
                "a context set that lacks the information needed to answer at all."
            ),
        },
        "coherence": {
            "name": "Clearly written",
            "hint": "Is it well organised and easy to read?",
            "needs": ("question", "answer"),
            "task": "You will be given a question and an answer.",
            "criteria": (
                "Coherence (1-5) — is the answer well organised and clearly written? Judge "
                "structure and readability only, not factual accuracy or relevance."
            ),
        },
    }

    def geval_steps(chat_fn, dimension: str) -> list[str]:
        """G-Eval step 1: have the judge derive its own evaluation steps.

        The steps depend only on the criteria, never on a specific question or
        answer, so callers cache them for the session — which is both what the
        paper describes and what keeps this to 4 calls per answer instead of 8.
        """
        spec = GEVAL_DIMENSIONS[dimension]
        out = chat_fn(
            [
                {
                    "role": "user",
                    "content": (
                        f"{spec['task']}\n\n"
                        f"Evaluation Criteria:\n{spec['criteria']}\n\n"
                        "Write 3-5 concise, numbered evaluation steps a careful grader would "
                        "follow to apply this criterion. Output only the numbered steps."
                    ),
                }
            ],
            temperature=0.0,
        )
        if out.get("error") or not out.get("content"):
            return []
        return [
            line.strip()
            for line in out["content"].splitlines()
            if re.match(r"^\s*\d+[.)]", line)
        ] or [out["content"].strip()]

    def _weighted_from_logprobs(raw: dict) -> float | None:
        """G-Eval's actual scoring: Σ P(d)·d over the score token's distribution.

        Finds the last bare 1-5 digit token in the completion — which is why the
        judge is asked to end with `SCORE: <n>` — and renormalises the 1-5
        candidates in its top_logprobs.

        Note: some backends apply temperature to the logprobs they return, so the
        calibration of this number is backend-dependent. It is still strictly more
        granular than the integer.
        """
        import math

        try:
            content = (raw.get("choices") or [{}])[0].get("logprobs", {}).get("content")
        except (AttributeError, IndexError):
            return None
        if not content:
            return None

        target = None
        for entry in content:
            if (entry.get("token") or "").strip() in {"1", "2", "3", "4", "5"}:
                target = entry
        if target is None:
            return None

        dist = {}
        for cand in target.get("top_logprobs") or []:
            tok = (cand.get("token") or "").strip()
            if tok in {"1", "2", "3", "4", "5"} and cand.get("logprob") is not None:
                dist[int(tok)] = dist.get(int(tok), 0.0) + math.exp(cand["logprob"])
        if not dist:
            return None
        total = sum(dist.values())
        if total <= 0:
            return None
        return sum(d * w for d, w in dist.items()) / total

    def geval_score(
        chat_fn,
        dimension: str,
        *,
        question: str = "",
        context: str = "",
        answer: str = "",
        steps: list[str] | None = None,
    ) -> dict[str, Any]:
        """G-Eval step 2: form-filling. Never raises."""
        spec = GEVAL_DIMENSIONS[dimension]
        blank = {
            "score": None,
            "integer_score": None,
            "reasoning": "",
            "mode": "integer",
            "error": None,
        }

        parts = [spec["task"], "", f"Evaluation Criteria:\n{spec['criteria']}"]
        if steps:
            parts += ["", "Evaluation Steps:\n" + "\n".join(steps)]
        supplied = {"question": question, "context": context, "answer": answer}
        for field in spec["needs"]:
            parts += ["", f"{field.capitalize()}:\n{supplied[field]}"]
        parts += [
            "",
            "Work through the evaluation steps in two or three sentences, then end your "
            "reply with a final line of exactly this form:",
            "SCORE: <a single integer from 1 to 5>",
        ]
        prompt = "\n".join(parts)

        last_error = None
        for _attempt in range(2):  # one retry: judges sometimes omit the SCORE line
            out = chat_fn(
                [{"role": "user", "content": prompt}],
                temperature=0.0,
                logprobs=True,
                top_logprobs=20,
            )
            if out.get("error"):
                last_error = out["error"]
                continue
            text = out.get("content") or ""
            match = re.search(r"SCORE:\s*([1-5])", text) or re.search(
                r"\b([1-5])\b(?!.*\b[1-5]\b)", text, re.S
            )
            if not match:
                last_error = "judge did not return a parseable score"
                continue

            integer_score = int(match.group(1))
            weighted = _weighted_from_logprobs(out.get("raw") or {})
            reasoning = re.sub(r"SCORE:\s*[1-5]\s*$", "", text).strip()
            return {
                "score": round(weighted, 3) if weighted is not None else float(integer_score),
                "integer_score": integer_score,
                "reasoning": reasoning,
                "mode": "weighted" if weighted is not None else "integer",
                "error": None,
            }

        return {**blank, "error": last_error or "judge unavailable"}

    return GEVAL_DIMENSIONS, geval_score, geval_steps


@app.cell(hide_code=True)
def _mlflow(
    Any,
    MLFLOW_EXPERIMENT,
    MLFLOW_LOG_CONTENT,
    MLFLOW_TIMEOUT_SECONDS,
    MLFLOW_TRACKING_URI,
    json,
    requests,
    threading,
    time,
):
    """Fail-open MLflow logger over the REST API, authenticated with X-Tapis-Token.

    Ported from `icicle-ai-embed-service/src/app/metrics.py` (sync `requests`
    instead of async `httpx`). Same reasoning applies: talking to the REST API
    directly means no `mlflow` client dependency, and reusing the caller's
    already-validated token means no service account and no refresh logic.

    Every operation is best-effort. MLflow down, pod asleep, token not authorised
    on the pod, network blip — recorded on the session and swallowed, so metric
    logging can never break or delay an answer.

    Divergences from the sibling service, both deliberate:
      * one run per *session* with turns as steps, not one run per request —
        turn-over-turn trends are the entire point here;
      * content (questions, answers, judge rationales) is logged unless
        MLFLOW_LOG_CONTENT=0, whereas the service logs only anonymous shape.
    """

    # MLflow's log-batch caps: 1000 metrics / 100 params / 100 tags per call.
    _BATCH_CAPS = {"metrics": 1000, "params": 100, "tags": 100}

    class EvalSession:
        def __init__(self) -> None:
            self.enabled = bool(MLFLOW_TRACKING_URI)
            self.base = MLFLOW_TRACKING_URI
            self.experiment_id: str | None = None
            self.run_id: str | None = None
            self.last_error: str | None = None
            self.logged_turns = 0
            self.steps_cache: dict[str, list[str]] = {}
            self.geval_mode: str | None = None
            # Two questions asked in quick succession spawn two eval threads; the
            # lock keeps them from each creating their own run for the session.
            self.lock = threading.Lock()

        @property
        def status(self) -> str:
            if not self.enabled:
                return "off"
            if self.last_error:
                return "unreachable"
            return "ok" if self.run_id else "pending"

        def _api(self, method: str, path: str, token: str, **kw) -> dict:
            resp = requests.request(
                method,
                f"{self.base}/api/2.0/mlflow{path}",
                headers={"X-Tapis-Token": token, "Content-Type": "application/json"},
                cookies={"X-Tapis-Token": token},
                timeout=MLFLOW_TIMEOUT_SECONDS,
                allow_redirects=False,
                **kw,
            )
            if 300 <= resp.status_code < 400:
                raise RuntimeError("redirected to login — token not valid for this pod")
            resp.raise_for_status()
            return resp.json() if resp.content else {}

        def _ensure_experiment(self, token: str) -> str | None:
            if self.experiment_id is not None:
                return self.experiment_id
            # Prefer an existing experiment; create only if absent; re-fetch once
            # in case another client won the race.
            try:
                data = self._api(
                    "GET", "/experiments/get-by-name", token,
                    params={"experiment_name": MLFLOW_EXPERIMENT},
                )
                self.experiment_id = data["experiment"]["experiment_id"]
                return self.experiment_id
            except Exception:
                pass
            try:
                data = self._api(
                    "POST", "/experiments/create", token, json={"name": MLFLOW_EXPERIMENT}
                )
                self.experiment_id = data["experiment_id"]
                return self.experiment_id
            except Exception:
                try:
                    data = self._api(
                        "GET", "/experiments/get-by-name", token,
                        params={"experiment_name": MLFLOW_EXPERIMENT},
                    )
                    self.experiment_id = data["experiment"]["experiment_id"]
                    return self.experiment_id
                except Exception as exc:
                    self.last_error = f"could not resolve experiment: {exc}"
                    return None

        def ensure_run(self, token: str, session_id: str, params: dict) -> str | None:
            """Create the session run lazily, on the first turn actually evaluated."""
            if self.run_id or not self.enabled:
                return self.run_id
            with self.lock:
                if self.run_id:  # another eval thread won the race
                    return self.run_id
                return self._create_run(token, session_id, params)

        def _create_run(self, token: str, session_id: str, params: dict) -> str | None:
            experiment_id = self._ensure_experiment(token)
            if experiment_id is None:
                return None
            ts = int(time.time() * 1000)
            try:
                run = self._api(
                    "POST", "/runs/create", token,
                    json={
                        "experiment_id": experiment_id,
                        "start_time": ts,
                        "tags": [
                            {"key": "mlflow.runName", "value": f"chatbook-{session_id[:8]}"},
                            {"key": "session_id", "value": session_id},
                            {"key": "source", "value": "icicle-chatbook"},
                        ],
                    },
                )
                self.run_id = run["run"]["info"]["run_id"]
                self._log_batch(token, params=[
                    {"key": k, "value": str(v)[:5000]} for k, v in params.items()
                ])
                self.last_error = None
            except Exception as exc:
                self.last_error = f"run create failed: {exc}"
            return self.run_id

        def _log_batch(self, token: str, **kinds) -> None:
            """POST /runs/log-batch, chunked to stay under the API's caps."""
            for kind, items in kinds.items():
                cap = _BATCH_CAPS[kind]
                for i in range(0, len(items), cap):
                    self._api(
                        "POST", "/runs/log-batch", token,
                        json={"run_id": self.run_id, kind: items[i : i + cap]},
                    )

        def log_turn(
            self, token: str, step: int, metrics: dict, content: dict | None
        ) -> None:
            """Log one turn's metrics (and optionally its content). Never raises."""
            if not self.enabled or not self.run_id:
                return
            ts = int(time.time() * 1000)
            try:
                self._log_batch(token, metrics=[
                    {"key": k, "value": float(v), "timestamp": ts, "step": step}
                    for k, v in metrics.items()
                    if isinstance(v, (int, float))
                ])
                if content and MLFLOW_LOG_CONTENT:
                    self._log_content(token, step, content)
                self.logged_turns += 1
                self.last_error = None
            except Exception as exc:
                self.last_error = f"log failed: {exc}"
            self._mark_finished(token)

        def _mark_finished(self, token: str) -> None:
            """Close the run after every turn, re-closing it as later turns land.

            A notebook session has no shutdown event we can hook — the tab is
            closed, the kernel is killed, the pod scales down — so a run left open
            until "the end" is a run left RUNNING forever, with its duration
            climbing long after the last question. Terminating on each turn keeps
            the run's end_time honest whatever happens next: MLflow gates further
            logging on lifecycle_stage (active vs deleted), not on status, so a
            FINISHED run still accepts the next turn's metrics.
            """
            if not self.run_id:
                return
            try:
                self._api(
                    "POST", "/runs/update", token,
                    json={
                        "run_id": self.run_id,
                        "status": "FINISHED",
                        "end_time": int(time.time() * 1000),
                    },
                )
            except Exception:
                # Fail-open like everything else here: a run left RUNNING is
                # cosmetic, and must never surface as a logging error.
                pass

        def _log_content(self, token: str, step: int, content: dict) -> None:
            """Questions, answers, chunks and judge rationales.

            Tries the artifact proxy first; many deployments don't enable it, so
            falls back to truncated run tags. Both paths are best-effort.
            """
            body = json.dumps(content, indent=2).encode("utf-8")
            try:
                resp = requests.post(
                    f"{self.base}/api/2.0/mlflow-artifacts/artifacts"
                    f"/{self.run_id}/turns/{step:03d}.json",
                    headers={"X-Tapis-Token": token},
                    cookies={"X-Tapis-Token": token},
                    data=body,
                    timeout=MLFLOW_TIMEOUT_SECONDS,
                    allow_redirects=False,
                )
                if resp.status_code < 300:
                    return
            except requests.RequestException:
                pass

            tags = [{"key": f"turn_{step:03d}_question", "value": str(content.get("question", ""))[:4900]}]
            for dim, detail in (content.get("scores") or {}).items():
                reasoning = (detail or {}).get("reasoning") or ""
                if reasoning:
                    tags.append(
                        {"key": f"turn_{step:03d}_{dim}_reasoning", "value": reasoning[:4900]}
                    )
            self._log_batch(token, tags=tags)

    return (EvalSession,)


@app.cell(hide_code=True)
def _study_state(mo):
    # Notes pad items: {"id", "kind": "question" | "note", "text"}.
    #
    # allow_self_loops=True is required here: the cell that renders the pad also
    # owns the per-item ✖ buttons, so it has to re-run after its own setter fires
    # or the list goes stale. It terminates — a re-run only rebuilds the buttons,
    # it never calls the setter again.
    get_notes, set_notes = mo.state([], allow_self_loops=True)

    # The one conversation. Both ways of asking append here:
    # [{"question", "answer", "results", "error", "topic", "top_k"}].
    get_history, set_history = mo.state([])

    # Batched questions staged behind the confirmation gate, or None when idle.
    # allow_self_loops=True because `_study_confirm` both renders the gate and
    # clears it: without it, clearing from that cell never re-renders it and the
    # dialog lingers after the batch has already been sent.
    get_pending, set_pending = mo.state(None, allow_self_loops=True)

    # The single work order the executor consumes: {"questions": [...], "mode": ...}
    # or None. Every entry point — composer, starter chip, confirmed batch — sets
    # this, and setting it is what re-runs the executor.
    get_work, set_work = mo.state(None)

    # turn_id -> {"status", "scores", "error"}. Written from the background eval
    # thread; marimo re-runs the transcript when it lands (see _eval_runner).
    get_evals, set_evals = mo.state({})

    # What the background answerer is working on: {"questions", "done"} or None.
    # The answer slot shows it, so nothing above the chat changes size.
    get_busy, set_busy = mo.state(None)
    return (
        get_busy,
        get_evals,
        get_history,
        get_notes,
        get_pending,
        get_work,
        set_busy,
        set_evals,
        set_history,
        set_notes,
        set_pending,
        set_work,
    )


@app.cell(hide_code=True)
def _note_form(mo, set_notes, uuid):
    ASK_LATER = "❓ Ask later"

    # A form (rather than a bare text area + button) so `clear_on_submit` empties
    # the box for us — there's no way to reset a text area's value from Python.
    # `.batch()` lays the widgets out through a markdown template; `mo.ui.dictionary`
    # would render them inside a JSON-style tree with the raw keys showing.
    note_form = (
        mo.md("{text}\n\n{kind}")
        .batch(
            text=mo.ui.text_area(
                placeholder="Type a question or a note…",
                rows=3,
                full_width=True,
            ),
            kind=mo.ui.radio(
                options=[ASK_LATER, "📝 Just a note"],
                value=ASK_LATER,
                inline=True,
            ),
        )
        .form(
            submit_button_label="➕ Add",
            clear_on_submit=True,
            bordered=False,
            validate=lambda v: (
                None if (v or {}).get("text", "").strip() else "Write something first."
            ),
            on_change=lambda v: (
                set_notes(
                    lambda ns: ns
                    + [
                        {
                            "id": str(uuid.uuid4()),
                            "kind": "question" if v["kind"] == ASK_LATER else "note",
                            "text": v["text"].strip(),
                        }
                    ]
                )
                if v and v.get("text", "").strip()
                else None
            ),
        )
    )
    return (note_form,)


@app.cell(hide_code=True)
def _study_pad(get_notes, mo, set_notes, set_pending):
    notes = get_notes()
    queued_questions = [n for n in notes if n["kind"] == "question"]

    # mo.ui.array is what makes a run-time-determined number of elements work:
    # it clones each button (preserving on_change) and routes frontend updates
    # back to the right one.
    remove_buttons = mo.ui.array(
        [
            mo.ui.run_button(
                label="✖",
                tooltip="Remove from pad",
                on_change=(
                    lambda _v, note_id=n["id"]: set_notes(
                        lambda ns: [x for x in ns if x["id"] != note_id]
                    )
                ),
            )
            for n in notes
        ]
    )

    def _rows(kind):
        return [
            mo.hstack(
                [mo.md(n["text"]), remove_buttons[i]],
                widths=[1, 0],
                align="start",
                gap=0.5,
            )
            for i, n in enumerate(notes)
            if n["kind"] == kind
        ]

    kept_notes = [n for n in notes if n["kind"] == "note"]
    sections = []
    if queued_questions:
        sections += [
            mo.md(f"**❓ To ask ({len(queued_questions)})**"),
            *_rows("question"),
        ]
    if kept_notes:
        sections += [mo.md(f"**📝 My notes ({len(kept_notes)})**"), *_rows("note")]
    pad_rows = (
        mo.vstack(sections, gap=0.25)
        if sections
        else mo.md(
            "_Jot down questions as you read, then ask them all at once. "
            "Notes just stay here for you._"
        )
    )

    ask_mode = mo.ui.checkbox(label="Answer them together in one reply")

    send_button = mo.ui.run_button(
        label=(
            f"📤 Ask {len(queued_questions)} question"
            f"{'' if len(queued_questions) == 1 else 's'}"
        ),
        kind="success",
        disabled=not queued_questions,
        full_width=True,
        tooltip="You'll get to review them before anything is sent.",
        # The questions move out of the pad and into the gate *here*, on click —
        # not in the executor. The executor must never call set_notes, because
        # allow_self_loops=True would then make it re-run itself forever.
        on_change=lambda _v: (
            set_notes(lambda ns: [n for n in ns if n["kind"] != "question"]),
            set_pending(
                {
                    "questions": [n["text"] for n in queued_questions],
                    "mode": "Ask together" if ask_mode.value else "Ask separately",
                }
            ),
        ),
    )

    # The combine option only means something with two or more questions, and the
    # send button only once there's something to send.
    send_block = mo.vstack(
        ([ask_mode] if len(queued_questions) > 1 else [])
        + ([send_button] if queued_questions else []),
        gap=0.5,
    )
    return ask_mode, pad_rows, remove_buttons, send_block, send_button


@app.cell(hide_code=True)
def _study_confirm(get_pending, mo, set_notes, set_pending, set_work, uuid):
    pending = get_pending()

    # Hands the staged batch to the work order and clears the gate. The executor
    # re-runs because `work` changed — not because this button was clicked — which
    # is what lets the composer and the starter chips share the same executor.
    # Both handlers read the gate through `get_pending()` rather than closing over
    # the `pending` above: whatever the render state, once the gate is empty a
    # second click is a no-op, so a batch can never be sent twice.
    def _confirm():
        staged = get_pending()
        if staged is None:
            return
        set_pending(None)
        set_work(staged)

    def _cancel():
        staged = get_pending()
        if staged is None:
            return
        set_pending(None)
        set_notes(
            lambda ns: ns
            + [
                {"id": str(uuid.uuid4()), "kind": "question", "text": q}
                for q in staged.get("questions", [])
            ]
        )

    confirm_button = mo.ui.run_button(
        label="✅ Yes, send",
        kind="success",
        on_change=lambda _v: _confirm(),
    )

    cancel_button = mo.ui.run_button(
        label="✖️ Cancel",
        on_change=lambda _v: _cancel(),
    )

    if pending is None:
        confirm_block = mo.md("")
    else:
        listed = "\n".join(
            f"{i}. {q}" for i, q in enumerate(pending["questions"], start=1)
        )
        mode_note = (
            "Each question gets its own answer."
            if pending["mode"] == "Ask separately"
            else "They'll be answered together in one reply."
        )
        confirm_block = mo.callout(
            mo.vstack(
                [
                    mo.md(
                        f"**Send {len(pending['questions'])} question"
                        f"{'' if len(pending['questions']) == 1 else 's'} to the model?**\n\n"
                        f"{listed}\n\n_{mode_note}_"
                    ),
                    mo.hstack(
                        [confirm_button, cancel_button], justify="start", gap=0.5
                    ),
                ],
                gap=0.5,
            ),
            kind="warn",
        )
    return cancel_button, confirm_block, confirm_button


@app.cell(hide_code=True)
def _eval_session(EvalSession, uuid):
    # No volatile dependencies, so this is constructed once and survives every
    # re-render — which is what makes "one MLflow run per session" hold.
    eval_session = EvalSession()
    session_id = str(uuid.uuid4())
    return eval_session, session_id


@app.cell(hide_code=True)
def _eval_runner(
    GEVAL_DIMENSIONS,
    MLFLOW_ENABLED,
    eval_session,
    geval_score,
    geval_steps,
    litellm_chat,
    mo,
    session_id,
    set_evals,
    time,
):
    def evaluate_turns(token, turns, *, judge_model, params, first_step):
        """Judge a batch of turns and log them. Runs inside mo.Thread.

        Calling a marimo state setter from an mo.Thread is supported and is what
        makes this work without polling: marimo marks the reading cells stale and
        re-runs them (see `register_state_update` in marimo/_runtime/runtime.py),
        so scores appear in the transcript on their own.
        """
        thread = mo.current_thread()

        def chat_fn(messages, **kw):
            return litellm_chat(token, judge_model, messages, max_tokens=700, **kw)

        def _mark(turn_id, payload):
            set_evals(lambda e: {**e, turn_id: payload})

        for offset, turn in enumerate(turns):
            if thread.should_exit:
                return
            if turn.get("error"):
                continue  # nothing to judge

            turn_id = turn["id"]
            _mark(turn_id, {"status": "running", "scores": {}, "error": None})

            scores, judge_started = {}, time.perf_counter()
            for dimension in GEVAL_DIMENSIONS:
                if thread.should_exit:
                    return
                # Steps depend only on the criteria, so they're generated once per
                # session — the paper's design, and it halves the call count.
                if dimension not in eval_session.steps_cache:
                    eval_session.steps_cache[dimension] = geval_steps(chat_fn, dimension)
                scores[dimension] = geval_score(
                    chat_fn,
                    dimension,
                    question=turn.get("question", ""),
                    context=turn.get("context", ""),
                    answer=turn.get("answer", ""),
                    steps=eval_session.steps_cache[dimension],
                )
            judge_ms = (time.perf_counter() - judge_started) * 1000

            graded = [d for d in scores.values() if d.get("score") is not None]
            if graded and eval_session.geval_mode is None:
                eval_session.geval_mode = graded[0]["mode"]

            _mark(
                turn_id,
                {
                    "status": "done" if graded else "failed",
                    "scores": scores,
                    "error": None if graded else "judge returned no usable scores",
                },
            )

            if not (MLFLOW_ENABLED and eval_session.enabled):
                continue

            eval_session.ensure_run(
                token, session_id, {**params, "geval_mode": eval_session.geval_mode}
            )
            retrieval = [
                r.get("score")
                for r in (turn.get("results") or [])
                if isinstance(r.get("score"), (int, float))
            ]
            timings = turn.get("timings") or {}
            metrics = {
                **{d: v["score"] for d, v in scores.items() if v.get("score") is not None},
                **{
                    f"{d}_integer": v["integer_score"]
                    for d, v in scores.items()
                    if v.get("integer_score") is not None
                },
                "chunks_returned": len(turn.get("results") or []),
                "answer_chars": len(turn.get("answer") or ""),
                "answer_truncated": 1 if turn.get("truncated") else 0,
                **{
                    k: v
                    for k, v in (turn.get("usage") or {}).items()
                    if k in ("prompt_tokens", "completion_tokens", "total_tokens")
                    and isinstance(v, (int, float))
                },
                "latency_judge_ms": judge_ms,
                **{f"latency_{k}": v for k, v in timings.items()},
            }
            if retrieval:
                metrics["retrieval_score_mean"] = sum(retrieval) / len(retrieval)
                metrics["retrieval_score_max"] = max(retrieval)
                metrics["retrieval_score_min"] = min(retrieval)

            eval_session.log_turn(
                token,
                first_step + offset,
                metrics,
                {
                    "question": turn.get("question", ""),
                    "answer": turn.get("answer", ""),
                    "chunks": turn.get("results") or [],
                    "scores": scores,
                    "config": params,
                },
            )

    return (evaluate_turns,)


@app.cell(hide_code=True)
def _composer(lab_mode, mo, set_work):
    # A form (not a bare text area + button) because `clear_on_submit` is the only
    # way to empty an input from Python.
    composer = mo.ui.form(
        mo.ui.text_area(
            placeholder=(
                "Type your question about the document…"
                if lab_mode
                else "Ask anything about ICICLE…"
            ),
            rows=2,
            full_width=True,
        ),
        submit_button_label="Ask ➤",
        clear_on_submit=True,
        bordered=False,
        validate=lambda v: None if (v or "").strip() else "Type a question first.",
        on_change=lambda v: (
            set_work({"questions": [v.strip()], "mode": "Ask separately"})
            if v and v.strip()
            else None
        ),
    )

    # Unlike mo.ui.chat's prompt chips, these *ask* the question outright rather
    # than pre-filling a box.
    STARTERS = (
        [
            "Summarize the document in two sentences.",
            "What are the main components mentioned?",
            "List any specific technologies referenced.",
        ]
        if lab_mode
        else [
            "What is ICICLE, in a few sentences?",
            "What components and services does ICICLE build?",
            "How can I use ICICLE AI services in my own research?",
        ]
    )
    starter_chips = mo.ui.array(
        [
            mo.ui.run_button(
                label=text,
                on_change=(
                    lambda _v, q=text: set_work(
                        {"questions": [q], "mode": "Ask separately"}
                    )
                ),
            )
            for text in STARTERS
        ]
    )
    return composer, starter_chips


@app.cell(hide_code=True)
def _study_run(
    SHARED_SEARCH_MODE,
    SHARED_TOP_K,
    answer_length,
    answer_max_tokens,
    answer_question,
    chat_collection,
    chat_model,
    chat_topic,
    embed_model_info,
    eval_enabled,
    evaluate_turns,
    get_busy,
    get_history,
    get_work,
    judge_model,
    lab_mode,
    max_chunk_tokens,
    mo,
    model_context_tokens,
    overlap_tokens,
    remember,
    rerank_method,
    set_busy,
    set_history,
    set_work,
    shared_kb_problem,
    token,
    top_k,
    uuid,
):
    # Driven by the `work` state rather than any one button's .value — that is what
    # lets the composer, the starter chips and a confirmed batch all land here.
    #
    # Nothing is drawn by this cell. A spinner here would sit above the chat and
    # push the question box down; instead answering runs in a background thread
    # and progress shows in the answer slot (via `busy`), and problems are toasts.
    work = get_work()
    mo.stop(not work)
    # Safe to clear from this cell: `work` keeps allow_self_loops=False.
    set_work(None)

    if get_busy():
        mo.status.toast(
            "Still answering your last question",
            "Ask again once it's done: " + " · ".join(work["questions"])[:200],
            kind="danger",
        )
        mo.stop(True)
    if not chat_collection:
        mo.status.toast(
            "Nothing to ask about yet" if lab_mode else "ICICLE Chat isn't available",
            "Add a document (Step 2) or pick a saved collection first."
            if lab_mode
            else (shared_kb_problem or "The shared ICICLE collection can't be reached."),
            kind="danger",
        )
        mo.stop(True)
    if token is None:
        mo.status.toast(
            "You've been signed out", "Sign in again (Step 1) and retry.", kind="danger"
        )
        mo.stop(True)

    questions = work["questions"]
    if work["mode"] == "Ask together":
        numbered = "\n".join(f"{i}. {q}" for i, q in enumerate(questions, start=1))
        batch = [
            "Answer each of the following questions about the document, "
            "labelling each answer with its number:\n" + numbered
        ]
    else:
        batch = list(questions)

    # Snapshot everything now: the thread must answer with the settings in force
    # when Ask was clicked, whatever the widgets say by the time it runs. Every
    # question in a batch also sees the same prior conversation.
    # ICICLE Chat uses fixed retrieval settings (the Lab's experiment knobs
    # don't apply there), always remembers the conversation, and isn't judged.
    _app = "lab" if lab_mode else "chat"
    _snap = {
        "app": _app,
        "collection": chat_collection,
        "topic": chat_topic,
        "top_k": top_k.value if lab_mode else SHARED_TOP_K,
        "rerank": rerank_method.value if lab_mode else "",
        "search": (
            None
            if lab_mode
            else {
                "mode": SHARED_SEARCH_MODE,
                "embedding_model": embed_model_info.get("model"),
            }
        ),
        "chat_model": chat_model.value,
        "answer_length": answer_length.value,
        "max_tokens": answer_max_tokens,
        "context_window": model_context_tokens,
    }
    _remember = remember.value if lab_mode else True
    _judge = judge_model.value
    _evaluate = bool(
        lab_mode and eval_enabled.value and _judge and _judge != _snap["chat_model"]
    )
    _params = {
        "chat_model": _snap["chat_model"],
        "judge_model": _judge or "",
        "top_k": _snap["top_k"],
        "rerank": _snap["rerank"] or "none",
        "max_chunk_tokens": max_chunk_tokens.value,
        "overlap_tokens": overlap_tokens.value,
        "topic": chat_topic or "",
        "collection": chat_collection,
        "memory_enabled": _remember,
        "answer_length": _snap["answer_length"],
        "max_tokens": answer_max_tokens,
        "dimensions": "faithfulness,answer_relevance,context_relevance,coherence",
    }
    # Each mode keeps its own conversation; the other mode's turns never leak in.
    _mine = [t for t in get_history() if t.get("app", "lab") == _app]
    _prior = _mine if _remember else None
    _first_step = len(_mine)

    def _run_one(question_text):
        turn = {
            "id": str(uuid.uuid4()),  # stable handle for matching eval results back
            "question": question_text,
            # Kept with the turn so an old answer still shows what produced it.
            **{k: _snap[k] for k in ("app", "collection", "topic", "top_k", "rerank",
                                    "chat_model", "answer_length")},
            "search_mode": (_snap["search"] or {}).get("mode"),
        }
        try:
            turn.update(
                answer_question(
                    token,
                    question_text,
                    collection=_snap["collection"],
                    topic=_snap["topic"],
                    top_k=_snap["top_k"],
                    chat_model=_snap["chat_model"],
                    history=_prior,
                    rerank=_snap["rerank"],
                    answer_style=_snap["answer_length"],
                    max_tokens=_snap["max_tokens"],
                    context_window=_snap["context_window"],
                    search=_snap["search"],
                )
            )
        except Exception as exc:  # never lose the question to a stray exception
            turn.update({"answer": "", "results": [], "context": "", "error": f"❌ {exc}"})
        return turn

    def _answer_all():
        turns = []
        try:
            for i, question_text in enumerate(batch):
                set_busy({"questions": batch, "done": i, "app": _app})
                turns.append(_run_one(question_text))
        finally:
            set_history(lambda h: h + turns)
            set_busy(None)
        # Judge after the answers are on screen; scores land via `set_evals`.
        if _evaluate and any(not t.get("error") for t in turns):
            evaluate_turns(
                token, turns, judge_model=_judge, params=_params, first_step=_first_step
            )

    set_busy({"questions": batch, "done": 0, "app": _app})
    mo.Thread(target=_answer_all, daemon=True).start()
    return


@app.cell(hide_code=True)
def _study_transcript(
    COLLECTION, GEVAL_DIMENSIONS, get_busy, get_evals, get_history, lab_mode, mo
):
    # Each mode shows only its own conversation (turns from before the switch
    # existed count as Lab turns).
    _app = "lab" if lab_mode else "chat"
    _turns = [t for t in get_history() if t.get("app", "lab") == _app]
    _evals = get_evals()
    _busy = get_busy()
    if _busy and _busy.get("app", "lab") != _app:
        _busy = None

    def _dot(score):
        return "🟢" if score >= 4 else "🟡" if score >= 3 else "🔴"

    def _passages_md(turn):
        rows = []
        for i, r in enumerate(turn.get("results") or [], start=1):
            if not isinstance(r.get("score"), (int, float)):
                continue
            match = f"match {r['score']:.2f}"
            if isinstance(r.get("rerank_score"), (int, float)):
                match = f"rerank {r['rerank_score']:.2f} · {match}"
            text = " ".join(" ".join(r.get("chunks") or []).split())
            short = text[:400] + ("…" if len(text) > 400 else "")
            rows.append(f"**Passage {i}** · _{match}_\n\n> {short}")
        rerank = turn.get("rerank")
        if turn.get("search_mode") in ("hybrid", "keyword"):
            # Fused/BM25 scores aren't 0–1 similarities; only the order means much.
            lead = (
                "Passages were found by meaning and by keyword match together; "
                "they're listed best first, and scores only compare within this answer."
            )
        else:
            lead = "Higher match scores mean a closer fit to your question." + (
                f" Passages were picked with `{rerank}`." if rerank else ""
            )
        return lead + "\n\n" + "\n\n".join(rows)

    def _checks(turn):
        """The answer check under an answer — arrives on its own from the eval thread.

        Built from components rather than an HTML <details> block: markdown inside
        raw HTML isn't rendered, which is what left literal ** on screen."""
        entry = _evals.get(turn.get("id"))
        if not entry:
            return []
        if entry["status"] == "running":
            return [mo.md("🧪 _Checking this answer…_")]
        if entry["status"] == "failed":
            return [mo.md(f"🧪 _Answer check unavailable — {entry.get('error', 'unknown')}._")]
        scored = {
            d: round(v["score"], 1)
            for d, v in entry["scores"].items()
            if v.get("score") is not None
        }
        if not scored:
            return [mo.md("🧪 _Answer check unavailable — no scores came back._")]

        summary = mo.md(
            "🧪 **Answer check:** "
            + " · ".join(
                f"{_dot(sc)} {GEVAL_DIMENSIONS[d]['name']} **{sc:g}/5**"
                for d, sc in scored.items()
            )
        )
        sections = [
            "A second AI rates each answer from **1** (poor) to **5** (great). "
            "🟢 4–5 good · 🟡 3–3.9 so-so · 🔴 below 3 — worth double-checking."
        ]
        for d, sc in scored.items():
            sections.append(
                f"**{_dot(sc)} {GEVAL_DIMENSIONS[d]['name']} — {sc:g}/5**\n\n"
                f"{GEVAL_DIMENSIONS[d]['hint']}"
            )
            reasoning = (entry["scores"][d].get("reasoning") or "").strip()
            if reasoning:
                sections.append(f"_Checker's note:_ {reasoning}")
        return [
            summary,
            mo.accordion({"**What do these scores mean?**": mo.md("\n\n".join(sections))}),
        ]

    def _render(turn):
        question = f"#### 💬 {turn['question']}"
        if turn.get("error"):
            return mo.callout(mo.md(f"{question}\n\n{turn['error']}"), kind="danger")
        parts = [mo.md(f"{question}\n\n{turn['answer']}")]
        if turn.get("truncated"):
            parts.append(
                mo.callout(
                    mo.md(
                        "✂️ **This answer hit the length limit and was cut off.** "
                        "Choose a longer **Answer length**, or ask “please continue”."
                    ),
                    kind="warn",
                )
            )
        n = len(turn.get("results") or [])
        label = f", label `{turn['topic']}`" if turn.get("topic") else ""
        model = f" · answered by `{turn['chat_model']}`" if turn.get("chat_model") else ""
        parts.append(
            mo.accordion(
                {
                    f"**📎 Sources** — {n} passage{'' if n == 1 else 's'} from "
                    f"`{turn.get('collection') or COLLECTION}`{label}{model}": mo.md(
                        _passages_md(turn)
                    )
                }
            )
        )
        parts += _checks(turn)
        return mo.callout(mo.vstack(parts, gap=0.5), kind="neutral")

    # Fixed order, top to bottom: question box → newest answer → older
    # questions. The box never moves, however long the conversation gets.
    if _busy:
        _qs = _busy["questions"]
        _done = _busy.get("done", 0)
        _now = _qs[min(_done, len(_qs) - 1)]
        _progress = f" (question {_done + 1} of {len(_qs)})" if len(_qs) > 1 else ""
        latest_block = mo.callout(
            mo.md(
                f"#### 💬 {_now}\n\n"
                f"⏳ _Finding the right passages and writing an answer{_progress}… "
                "this usually takes 5–30 seconds._"
            ),
            kind="info",
        )
        older = list(reversed(_turns))
    elif not _turns:
        latest_block = mo.callout(
            mo.md(
                "**Nothing asked yet.** Type a question in the box above, or click "
                "one of the example questions."
            ),
            kind="neutral",
        )
        older = []
    else:
        latest_block = _render(_turns[-1])
        older = list(reversed(_turns[:-1]))

    if older:
        _n = len(_turns)
        # Keys must be unique — the same question can be asked twice — so each
        # is numbered with its turn index.
        older_block = mo.vstack(
            [
                mo.md(f"### 🕘 Earlier questions ({len(older)})"),
                mo.accordion(
                    {
                        f"**{_n - i - (0 if _busy else 1)}.** {t['question']}": _render(t)
                        for i, t in enumerate(older)
                    },
                    multiple=True,
                ),
            ],
            gap=0.25,
        )
    else:
        older_block = mo.md("")
    return latest_block, older_block


@app.cell(hide_code=True)
def _layout_mode(mo):
    # In its own cell so toggling re-runs only the layout below. History lives in
    # `mo.state`, so the flip is a pure re-render — nothing is lost, which is
    # exactly what a stateful chat widget inside tabs could not do.
    layout_mode = mo.ui.switch(label="**📚 Study mode** (notes beside the chat)", value=False)
    return (layout_mode,)


@app.cell(hide_code=True)
def _chat_surface(
    GEVAL_DIMENSIONS,
    MLFLOW_ENABLED,
    chat_collection,
    composer,
    confirm_block,
    eval_session,
    get_busy,
    get_evals,
    get_history,
    get_notes,
    lab_mode,
    latest_block,
    layout_mode,
    mo,
    note_form,
    older_block,
    pad_rows,
    send_block,
    set_history,
    shared_kb_problem,
    starter_chips,
    token,
    tracer,
):
    _app = "lab" if lab_mode else "chat"

    def _mine(turns):
        return [t for t in turns if t.get("app", "lab") == _app]

    def session_markdown() -> bytes:
        lines = [
            "# ICICLE AI Chatbook — " + ("RAG Lab run" if lab_mode else "ICICLE Chat"),
            "",
        ]
        turns = _mine(get_history())
        if turns:
            lines += ["## Questions & answers", ""]
            evals = get_evals()
            for t in turns:
                setup = " · ".join(
                    f"{k}: {t[k]}"
                    for k in ("collection", "topic", "chat_model", "answer_length", "top_k", "rerank")
                    if t.get(k) not in (None, "")
                )
                lines += [
                    f"### 💬 {t['question']}",
                    "",
                    t.get("error") or t.get("answer", ""),
                    "",
                ]
                if setup:
                    lines += [f"_Setup — {setup}_", ""]
                entry = evals.get(t.get("id")) or {}
                scored = [
                    f"{GEVAL_DIMENSIONS[d]['name']} {round(v['score'], 1):g}/5"
                    for d, v in (entry.get("scores") or {}).items()
                    if v.get("score") is not None
                ]
                if scored:
                    lines += [f"_Answer check — {' · '.join(scored)}_", ""]
        # Same plain style as "Questions & answers": a heading and bullets, no icons.
        kept = get_notes() if lab_mode else []
        for heading, kind in (("Notes", "note"), ("Questions not yet asked", "question")):
            items = [n["text"] for n in kept if n["kind"] == kind]
            if items:
                lines += [f"## {heading}", ""] + [f"- {text}" for text in items] + [""]
        return "\n".join(lines).encode("utf-8")

    download_button = mo.download(
        data=session_markdown,
        filename="chatbook-run.md" if lab_mode else "icicle-chat.md",
        mimetype="text/markdown",
        label="⬇️ Download this run (.md)" if lab_mode else "⬇️ Download this chat (.md)",
    )
    # Clears only this mode's conversation; the other mode keeps its own.
    clear_button = mo.ui.button(
        label="🧹 Start a new conversation",
        tooltip="Clears the questions and answers on screen. Download first to keep them.",
        on_click=lambda _: set_history(
            lambda h: [t for t in h if t.get("app", "lab") != _app]
        ),
    )

    if not MLFLOW_ENABLED or not eval_session.enabled:
        _mlflow_status = ""
    elif eval_session.status == "unreachable":
        _mlflow_status = f"MLflow unreachable — {eval_session.last_error}"
    elif eval_session.run_id:
        _mlflow_status = f"MLflow: {eval_session.logged_turns} turns logged"
    else:
        _mlflow_status = "MLflow ready"

    # Tracing is a separate surface with a separate failure mode — it can be off,
    # or on and unable to reach the pod — so it gets its own indicator rather than
    # being folded into the metrics one.
    if tracer.status == "error":
        _mlflow_status += f" · tracing failed — {tracer.error}"
    elif tracer.status == "ok":
        _mlflow_status += " · tracing on"
    elif tracer.status != "off":
        _mlflow_status += " · tracing pending"
    _mlflow_line = mo.md(f"<small>{_mlflow_status.strip(' ·')}</small>") if _mlflow_status else mo.md("")

    _busy = get_busy()
    if _busy and _busy.get("app", "lab") != _app:
        _busy = None
    _history = _mine(get_history())

    if token is None:
        chat_surface = mo.callout(
            mo.md("🔒 **Sign in first (Step 1)** to ask questions."), kind="danger"
        )
    elif not chat_collection and not lab_mode:
        chat_surface = mo.callout(
            mo.md(
                f"**ICICLE Chat isn't available right now.** {shared_kb_problem or ''}\n\n"
                "You can still use the **🧪 RAG Lab** tab with your own document."
            ),
            kind="warn",
        )
    elif not chat_collection:
        chat_surface = mo.callout(
            mo.md(
                "**Nothing to ask about yet.** Add a document in **Step 2**, or "
                "pick one from **🗂️ Your saved collections** and click **💬 Use in chat**."
            ),
            kind="neutral",
        )
    else:
        # Starter chips only earn their space before the first question.
        _starters = (
            mo.vstack(
                [
                    mo.md("_Not sure what to ask? Try one:_"),
                    mo.hstack(list(starter_chips), justify="start", wrap=True, gap=0.5),
                ],
                gap=0.25,
            )
            if not _history and not _busy
            else mo.md("")
        )
        _conversation = mo.vstack(
            [
                (
                    mo.hstack(
                        [mo.md("### 💬 Your question"), layout_mode],
                        justify="space-between",
                        align="center",
                    )
                    if lab_mode
                    else mo.md("")
                ),
                # Question box first and always in the same place; the newest
                # answer sits right under it, older ones below that.
                composer,
                _starters,
                # The gate sits by the box so a staged batch is never hidden.
                confirm_block,
                latest_block,
                older_block,
                mo.md("---"),
                mo.hstack(
                    [download_button] + ([clear_button] if _history and not _busy else []),
                    justify="start",
                    gap=0.5,
                    align="center",
                ),
                mo.md(
                    "<small>Chats aren't saved — download to keep a copy."
                    + (
                        ""
                        if lab_mode
                        else " Answers come from the shared ICICLE knowledge base; "
                        "open 📎 Sources under an answer to see the passages."
                    )
                    + "</small>"
                ),
                _mlflow_line,
            ],
            gap=0.75,
        )

        if not (lab_mode and layout_mode.value):
            chat_surface = _conversation
        else:
            chat_surface = mo.hstack(
                [
                    _conversation,
                    mo.vstack(
                        [
                            mo.md(
                                "### 📓 Study notes\n\n"
                                "_Jot down questions while you read, then ask "
                                "them all at once._"
                            ),
                            note_form,
                            pad_rows,
                            send_block,
                        ],
                        gap=0.5,
                    ),
                ],
                widths=[2, 1],
                align="start",
                gap=1.5,
            )

    chat_surface
    return (chat_surface,)


@app.cell(hide_code=True)
def _footer(EMBED_BASE_URL, VECTOR_BASE_URL, mo):
    mo.md(f"""
    ---
    Built on the **ICICLE AI** Tapis tenant.
    [Embed service]({EMBED_BASE_URL}/docs) ·
    [Vector service]({VECTOR_BASE_URL}/docs)
    """)
    return


if __name__ == "__main__":
    app.run()
