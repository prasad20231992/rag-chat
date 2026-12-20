# Ask your documents

A small RAG (retrieval-augmented generation) chat app. It finds the passages in your
documents that match a question and has Claude answer from them, with citations like [1].
Follow-up questions work: the app remembers the last few exchanges.

- `rag.py`: the pipeline (chunking, BM25 search, prompts, Claude calls). Also a command-line tool.
- `app.py`: the Streamlit chat page.
- `docs/`: the knowledge base. Put your `.md` / `.txt` files here.

## Run locally

```bash
pip install -r requirements.txt
ant auth login               # or: export ANTHROPIC_API_KEY=sk-ant-...
streamlit run app.py
```

Command line, without the web page:

```bash
python rag.py "How much is the home office stipend?"
python rag.py --retrieve-only "How long should cold brew steep?"   # search only, no API call
```

## Deploy on Streamlit Community Cloud

1. **Put your documents in `docs/`.** The app ships with three sample files; replace them.
   Everything in `docs/` becomes readable by anyone who can open the app.
2. **Push this folder to a GitHub repository.** The `.gitignore` keeps
   `.streamlit/secrets.toml` out, so your key is never committed.
   ```bash
   git init && git add . && git commit -m "RAG chat app"
   git remote add origin https://github.com/<you>/<repo>.git
   git push -u origin main
   ```
3. **Create the app** at [share.streamlit.io](https://share.streamlit.io): **Create app** →
   pick the repository and branch, and set **Main file path** to `app.py`
   (or `rag/app.py` if this folder is a subfolder of the repo).
4. **Add secrets** under **Advanced settings → Secrets** (or later in the app's
   **Settings → Secrets**), in the format of `.streamlit/secrets.toml.example`:
   ```toml
   ANTHROPIC_API_KEY = "sk-ant-..."
   APP_PASSWORD = "choose-a-strong-password"
   ```
   Get an API key at [console.anthropic.com](https://console.anthropic.com) → API Keys.
5. **Deploy.** The first build takes a minute or two.

### Before you share the link

- **Set `APP_PASSWORD`.** Without it, anyone with the link can ask questions, and every
  question is billed to your API key. Community Cloud apps are public by default.
- **Set a spending limit** for the key in the Anthropic Console, so a leaked link can't
  run up a large bill.
- **Don't put confidential documents in a public repository.** Community Cloud can deploy
  from private repositories; use one if `docs/` holds anything sensitive.
- Uploaded files only last for the browser session; to keep documents, commit them to `docs/`.
- Free apps go to sleep after a period without visitors and take a moment to wake up.

## Offline mode (no API key or credits)

The app works without Claude. When there's no API key, the key is invalid, or the account
has no credits, it answers by quoting the sentences from your documents that best match the
question, with the same [1] citations, and says so under the answer. Add a working key and it
switches to Claude on the next question, with no redeploy.

Set `RAG_LLM` (environment variable or Streamlit secret) to choose:

| `RAG_LLM` | Behaviour |
|---|---|
| `auto` (default) | Claude when it works, offline otherwise |
| `claude` | Claude only; shows an error if it can't be reached |
| `offline` | Never calls Claude, so nothing is ever billed |

Offline answers are quotes, not summaries: they can't combine facts or say "I don't know",
so a question the documents don't cover still gets the closest sentence.

## Settings

At the top of `rag.py`:

| Setting | Default | What it does |
|---|---|---|
| `MODEL` | `claude-opus-5-5` | Writes the answers |
| `REWRITE_MODEL` | `claude-haiku-5-5` | Rewrites follow-up questions into standalone searches |
| `MAX_HISTORY_MESSAGES` | `6` | How much of the chat is sent with each question (6 = last 3 exchanges) |

In `.streamlit/config.toml`: the upload size limit (10 MB) and usage statistics (off).
