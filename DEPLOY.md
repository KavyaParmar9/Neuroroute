# Deploying the NeuroRoute site

Two parts, both on free plans:

| Part | Folder | Host | What it runs |
|---|---|---|---|
| Website | `web/` (React + Vite) | Vercel | results, charts, build log, live demo UI |
| API | `server/` (FastAPI + Ollama, Docker) | Hugging Face Spaces (free CPU: 2 vCPU, 16 GB) | the real router in cloud mode |

The hosted API runs the calculator, `qwen3:0.6b` and `nomic-embed-text` (retrieval and the risk classifier)
locally in the container, and the Groq tiers (`gpt-oss-20b` / `gpt-oss-120b`). The 4B/8B fallback ladder,
images and audio need the laptop and are not hosted; if Groq is unavailable the API answers 503.
The website works without the API too: it shows recorded runs.

## 0. Refresh the data the site shows

From a checkout that has the saved benchmark runs (`data/runs/`):

```bash
python -m scripts.export_site_data --runs data/runs     # -> web/src/data/results.json + progress.md
```

`web/src/data/examples.json` holds recorded traces from the real API (used when the live API is asleep).

## 1. API on Hugging Face Spaces

1. Create a Space at <https://huggingface.co/new-space>: SDK **Docker**, template **Blank**, hardware
   **CPU basic (free)**, visibility public.
2. In the Space's **Settings → Variables and secrets** add:
   - secret `GROQ_API_KEY` = your Groq key (never commit it)
   - variable `ALLOWED_ORIGINS` = your Vercel URL, e.g. `https://neuroroute.vercel.app` (add it after step 2;
     `*` until then)
   - optional: `RATE_PER_MINUTE` (default 6), `RATE_PER_DAY` (60 per visitor), `RATE_GLOBAL_PER_DAY` (600)
3. Push the files (needs `git-lfs` installed, Hugging Face rejects binary files without it):

   ```bash
   git lfs install
   git clone https://huggingface.co/spaces/<user>/<space> ../hf-space
   sh server/make_space.sh ../hf-space
   cd ../hf-space && git add -A && git commit -m "NeuroRoute API" && git push
   ```

   The first build takes ~10 minutes (it bakes both Ollama models into the image).
4. Check: `https://<user>-<space>.hf.space/api/health` should return `{"ok":true,"groq_key":true,...}`.
   API docs: `/api/docs`.

Free Spaces sleep after 48 hours without traffic; the first request then takes about a minute.

Test the image locally first (optional):

```bash
docker build -f server/Dockerfile -t neuroroute-api .
docker run --rm -p 7860:7860 -e GROQ_API_KEY="$GROQ_API_KEY" neuroroute-api
```

## 2. Website on Vercel

1. Push this branch to GitHub.
2. At <https://vercel.com/new> import the repository, then:
   - **Root Directory**: `web`
   - Framework preset: **Vite** (detected); build `npm run build`, output `dist`
   - **Environment variable** `VITE_API_URL` = `https://<user>-<space>.hf.space` (no trailing slash)
   - **Production branch**: `site` (Settings → Git), or merge `site` into `main` first
3. Deploy. Then set `ALLOWED_ORIGINS` on the Space to the Vercel URL (step 1.2).

Local preview:

```bash
cd web && npm install
VITE_API_URL=http://localhost:7860 npm run dev
```

## Protecting the Groq free quota

Groq's free plan allows 1,000 requests and 200K tokens per day per model. The API limits each visitor to
6 queries a minute and 60 a day, and all visitors together to 600 a day (`RATE_*` variables). Repeated
queries are answered from the response cache without calling Groq.
