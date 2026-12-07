# Run the demo directly on Windows

React page and FastAPI server in one process (one worker), your local PostgreSQL, Groq (or Ollama) for the model. No
Docker, no WSL. It listens on this computer only: nothing here makes it public.

All commands are typed in PowerShell, in `C:\Personal agent`.

## Step 0. Once

The virtual environment and the built web page are already there. Rebuild the page only after changing `web\src`:

```powershell
npm --prefix web run build
```

## Step 1. The demo's own PostgreSQL (once, nothing to type)

The demo runs a second, private PostgreSQL made with the installed PostgreSQL 16 programs. It lives in
`%USERPROFILE%\PersonalAgent\pgdata`, listens on `127.0.0.1:5433` only, accepts passwords only (SCRAM-SHA-256) and
holds one restricted role, `pa_demo`, with its own database. The PostgreSQL service already on the computer is not
signed into or changed.

```powershell
.\.venv\Scripts\python.exe deploy
ativeun.py database
```

Every password is generated and stored in `%USERPROFILE%\PersonalAgent`, never shown. The command never writes into a
data folder it did not make, and refuses to replace an existing settings file.

(The folder is in your profile, not `%LOCALAPPDATA%`: Windows redirects what a packaged app writes under AppData into
that app's own folder.)

## Step 2. A Groq key for the demo only (you, once)

At <https://console.groq.com>, create a new API key used only for this demo, on a **free plan account with no payment
method**, so nothing can be charged. Keep it in your password manager.

## Step 3. Add the key (you, once)

```powershell
.\.venv\Scripts\python.exe deploy
ativeun.py key
```

Paste the key (nothing is shown) and press Enter. It then asks Groq whether the key may use the demo's model, which
uses no tokens. Check again later with `run.py models`.

## Step 4. Check, then start

```powershell
.\deploy\native\start.ps1 --check-only
```

It should print the model, `database : pa_demo as pa_demo`, the address, and "everything is in order". Then:

```powershell
.\deploy\native\start.ps1
```

Open **<http://localhost:8000>**, exactly that (with `127.0.0.1` in the address bar, the app refuses your clicks as
coming from another site). The script starts the private PostgreSQL if it is not running, and Ctrl+C stops the app and
then that PostgreSQL; the data stays. If a terminal was closed abruptly and PostgreSQL is still running,
`run.py db-stop` stops it.

To use this computer's Ollama instead of Groq for one run: `.\deploy\native\start.ps1 --provider ollama`.

## Step 5. Smoke test in the browser (about 10 minutes, real model)

Type the messages in **Chat** exactly. Each guest has 15 messages a day, and this computer can start 3 demos an hour.

| # | Do | Expect |
|---|----|--------|
| 1 | Open the address, press **Try Demo** | the chat page; the side bar says **Groq · Cloud**; a "Temporary demo account" banner |
| 2 | `give me one tip for a calm evening` | a real answer from the model within a few seconds |
| 3 | `add water the ferns to my list` | "Added … water the ferns" at once |
| 4 | `what's on my list?` | the sample to-dos and "water the ferns" |
| 5 | `make a note that the studio opens at nine` | "Saved note …" |
| 6 | `remember that I like green tea` | "Remembered …" |
| 7 | `what do you remember about me?` | mentions green tea |
| 8 | Open **To-dos**, **Notes**, **Memory** | each shows what you just added |
| 9 | `what should I do with a free evening?` | a sensible model answer |
| 10 | Reload the page (F5), open **To-dos** | still signed in, data still there |
| 11 | Open a **private/incognito window** at the same address, press **Try Demo** | a second guest |
| 12 | There, open **To-dos**, **Notes**, **Memory**; ask `what do you remember about me?` | **no** ferns, **no** studio note, **no** green tea |
| 13 | Back in the first window, open **Usage** | the model calls are listed |
| 14 | **Sign out**, then press the browser's Back button | the data is not shown again |

Pass: every row as expected, and no message mentions a setting, a file or an error code. Write down anything else, with
the row number. Known product gaps (research is offered but off for guests, the help text, to-dos can't be ticked on
their page) are the next phase.

## Settings (all in the settings file; steps 1 and 3 fill in the secrets)

| Name | What it is |
|---|---|
| `GROQ_DEMO_API_KEY` | the demo's own Groq key (secret). Not needed with Ollama |
| `PA_SESSION_SECRET` | signs the visitors' session cookies (secret, made by setup) |
| `PA_DATABASE_URL` | `postgresql://pa_demo:…@127.0.0.1:5433/pa_demo` (secret: holds the password) |
| `PA_API_PUBLIC_URL` | the address in the browser. `http://localhost:8000` privately; the https address once published |
| `PA_MODEL_PROVIDER` | `groq` or `ollama` |
| `PA_STORAGE`, `PA_SHARED_STATE` | `database` |
| `PA_ENVIRONMENT`, `PA_PREVIEW_DATABASE_HOST`, `PA_MAIN_DATABASE_HOSTS` | the database guard: only `127.0.0.1`, never your main database |
| `PA_AUTH_MODE`, `PA_AUTH_ISSUERS`, `PA_GUEST_MODE` | guest sign-in only |
| `PA_GUEST_TRUSTED_PROXIES` | `none` until a tunnel is set up and checked |
| `PA_USAGE_*`, `PA_DEMO_*`, `PA_GUEST_*` | message and token limits; the template's values are the Docker demo's |

`run.py` itself sets `PA_WEB_DIR`, `PA_DEMO_ROOT` and CrewAI's folder.

## Secrets

- They live only in `%USERPROFILE%\PersonalAgent\demo.env`, readable by your Windows account.
- `run.py` reads them into its own process. Your PowerShell session never receives them, and it ignores `GROQ_API_KEY`
  and other keys already in your shell, so the demo cannot use your own.
- Messages name settings, never values. Setup refuses to write inside the repository, and Git ignores
  `deploy/native/*.env` and `.env*` in case a copy ends up there.

## If something goes wrong

| It says | Do |
|---|---|
| No settings file | step 1 |
| Can't use the database / did not start | see `%USERPROFILE%\PersonalAgent\postgres.log`; is port 5433 free? |
| The role has administrator rights / database not owned by the role | the settings point at another server; step 1 |
| Port 8000 is already in use | stop the other copy |
| The web page isn't built | step 0 |
| The browser says the request wasn't sent by the app | use `http://localhost:8000`, not `127.0.0.1` |
| Too many demo accounts | 3 new demos an hour from one computer: wait, or reuse the window |
| The model's answer is an error | check the key, the model's availability and Groq's limits; try `--provider ollama` |
