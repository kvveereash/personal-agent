# Run the demo directly on Windows

React page and FastAPI server in one process (one worker), your local PostgreSQL, Groq (or Ollama) for the model. No
Docker, no WSL. It listens on this computer only: nothing here makes it public.

All commands are typed in PowerShell, in the project folder.

## Step 0. On a new computer (once)

Install these with their usual installers, then open a new PowerShell:

- [Git](https://git-scm.com/download/win).
- [Python 3.12](https://www.python.org/downloads/release/python-31210/), "Windows installer (64-bit)".
- [Node.js 22 LTS](https://nodejs.org), used only to build the web page.
- [PostgreSQL 16](https://www.postgresql.org/download/windows/): version 16, in the default folder. Its installer asks
  for a password for its own service; the demo never uses that service or password.

Get the code (use your repository's address; for a private one, sign in as its owner when Git asks) and enter it. Name
the branch: this version is on `hosted-parity`, and until `main` is updated a plain clone gets an older one without
these steps.

```powershell
git clone --branch hosted-parity https://github.com/<owner>/personal-agent.git
```

```powershell
cd personal-agent
```

Create the environment, install the app and build the page:

```powershell
py -3.12 -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install -c constraints.txt -e ".[api,postgres]"
```

```powershell
npm.cmd --prefix web ci
```

```powershell
npm.cmd --prefix web run build
```

Copy nothing over from another computer: no `.env`, no secrets file, no `PersonalAgent` folder. The steps below make a
new database with new passwords, and you add a Groq key of your own. After pulling an update, run the install and build
commands again.

## Step 1. The demo's own PostgreSQL (once, nothing to type)

The demo runs a second, private PostgreSQL made with the installed PostgreSQL 16 programs. It lives in
`%USERPROFILE%\PersonalAgent\pgdata`, listens on `127.0.0.1:5433` only, accepts passwords only (SCRAM-SHA-256) and
holds one restricted role, `pa_demo`, with its own database. The PostgreSQL service already on the computer is not
signed into or changed.

```powershell
.\.venv\Scripts\python.exe deploy\native\run.py database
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
.\.venv\Scripts\python.exe deploy\native\run.py key
```

Paste the key (nothing is shown) and press Enter. It then asks Groq whether the key may use the demo's model, which
uses no tokens. Check again later with `run.py models`.

## Step 4. Check, then start

```powershell
.\.venv\Scripts\python.exe deploy\native\run.py start --check-only
```

It should print the model, `database : pa_demo as pa_demo`, the address, and "everything is in order". Then:

```powershell
.\.venv\Scripts\python.exe deploy\native\run.py start
```

Open **<http://localhost:8000>**, exactly that (with `127.0.0.1` in the address bar, the app refuses your clicks as
coming from another site). The script starts the private PostgreSQL if it is not running, and Ctrl+C stops the app and
then that PostgreSQL; the data stays. If a terminal was closed abruptly and PostgreSQL is still running,
`run.py db-stop` stops it.

To use this computer's Ollama instead of Groq, see [below](#using-ollama-instead-of-groq). `deploy\native\start.ps1`
is a shorthand for the start command, if your PowerShell is allowed to run scripts.

## Using Ollama instead of Groq

Nothing leaves the computer and no key is needed, but answers are much slower without a graphics card. Install
[Ollama](https://ollama.com/download), start it, then (once) download the model and make the copy the demo uses, with
an 8,192-token context ([Modelfile](Modelfile)):

```powershell
ollama pull qwen3.5:2b
```

```powershell
ollama create qwen3.5:2b-8k -f deploy\native\Modelfile
```

Then start with it:

```powershell
.\.venv\Scripts\python.exe deploy\native\run.py start --provider ollama
```

The two settings changes are for that run only. To make Ollama the default, set `PA_MODEL_PROVIDER=ollama` in the
settings file, with `PA_OLLAMA_BASE_URL=http://127.0.0.1:11434` and `PA_OLLAMA_MODEL=qwen3.5:2b-8k`.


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
the row number.

## Before anyone else can reach it

Run it under [a separate, restricted Windows account](restricted-account.md). This computer's folders under `C:\` are
open to every account until you close them there. Then follow
[public access through Tailscale Funnel](public-access.md).

## Back up and restore the database

The database holds everything the visitors made. The backup is a single file; keep it out of the repository, because it
holds what people typed. Demo accounts still expire on time after a restore.

**Back up** while the app is running (so its PostgreSQL is up). Each command in turn:

```powershell
New-Item -ItemType Directory -Force "$env:USERPROFILE\PersonalAgent\backups" | Out-Null
```

```powershell
$env:PGPASSWORD = Get-Content "$env:USERPROFILE\PersonalAgent\postgres-admin.secret"
```

```powershell
& "$env:ProgramFiles\PostgreSQL\16\bin\pg_dump.exe" -h 127.0.0.1 -p 5433 -U postgres -F c -f "$env:USERPROFILE\PersonalAgent\backups\pa_demo-$(Get-Date -Format yyyyMMdd-HHmm).dump" pa_demo
```

```powershell
Remove-Item Env:PGPASSWORD
```

**Restore** replaces what is in the database with the backup. Stop the app first (Ctrl+C), then start only its
PostgreSQL:

```powershell
& "$env:ProgramFiles\PostgreSQL\16\bin\pg_ctl.exe" -D "$env:USERPROFILE\PersonalAgent\pgdata" -l "$env:USERPROFILE\PersonalAgent\postgres.log" -w start
```

```powershell
$env:PGPASSWORD = Get-Content "$env:USERPROFILE\PersonalAgent\postgres-admin.secret"
```

Put your backup's file name in place of `BACKUP.dump`:

```powershell
& "$env:ProgramFiles\PostgreSQL\16\bin\pg_restore.exe" -h 127.0.0.1 -p 5433 -U postgres -d pa_demo --clean --if-exists --single-transaction "$env:USERPROFILE\PersonalAgent\backups\BACKUP.dump"
```

```powershell
Remove-Item Env:PGPASSWORD
```

```powershell
.\.venv\Scripts\python.exe deploy\native\run.py db-stop
```

The restore is one transaction: if it fails, the database is left as it was. On a new computer, do step 1 first (it
makes the role and the empty database), then restore.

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
| `PA_GUEST_TRUSTED_PROXIES` | `none` privately; `127.0.0.1` behind [Funnel](public-access.md) |
| `PA_USAGE_*`, `PA_DEMO_*`, `PA_GUEST_*` | message and token limits |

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
| The web page isn't built | the build command in step 0 |
| The browser says the request wasn't sent by the app | use `http://localhost:8000`, not `127.0.0.1` |
| Too many demo accounts | 3 new demos an hour from one computer: wait, or reuse the window |
| The model's answer is an error | check the key, the model's availability and Groq's limits; try `--provider ollama` |
