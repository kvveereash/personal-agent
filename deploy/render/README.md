# The public demo on Render, Neon and Groq (free plans)

One Render web service serves the React page and the API (one worker). A Neon database made only for this demo keeps
the guests' data. Groq answers. No Docker, no payment method anywhere: **if a page asks for a card, stop**.

Secrets are typed only into the Neon, Groq and Render dashboards. Never put one in a file here, a chat or an email.

## 1. Neon: a new, empty database

1. At <https://neon.com> sign up (free plan). **Create project**: name `personal-agent-demo`; Region **AWS Asia Pacific
   (Singapore)** (the Render service goes in Singapore too; it cannot be changed later); Postgres version **16** (the
   version the app is tested on; the default is newer).
2. Make a password in PowerShell. It goes to the clipboard and is not shown. Save it in your password manager.

   ```powershell
   $b = New-Object byte[] 32; [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($b); Set-Clipboard ([Convert]::ToBase64String($b).Replace('+','-').Replace('/','_').TrimEnd('='))
   ```

3. In Neon's **SQL Editor**, run these **one at a time** (put the password in place of `PASSWORD`). A role made this way
   has no administrator rights. Neon keeps the statement in the project's query history, which only people signed into
   your Neon account can read.

   ```sql
   CREATE ROLE pa_demo LOGIN PASSWORD 'PASSWORD';
   ```
   ```sql
   GRANT pa_demo TO CURRENT_USER;
   ```
   ```sql
   CREATE DATABASE pa_demo OWNER pa_demo;
   ```
   ```sql
   REVOKE CONNECT ON DATABASE pa_demo FROM PUBLIC;
   ```

4. Press **Connect**. Choose database `pa_demo`, role `pa_demo`, **Connection pooling** on. You need two things for
   Render: the whole connection string (`postgresql://pa_demo:…@ep-…-pooler….neon.tech/pa_demo?sslmode=require&…`, with
   your password in it) and the host name alone (the part between `@` and `/`). Leave both in Neon until step 3.

## 2. Groq: a key for this demo only

At <https://console.groq.com>, on the **free plan with no payment method**, create a key named `render-demo`. Do not
reuse your local demo's key. Under **Settings > Limits**, note the limits of `qwen/qwen3.8-27b`.

## 3. Render: the web service

1. At <https://render.com> sign up (free). Connect GitHub and give Render access to the **personal-agent repository
   only**.
2. **New > Web Service**, then:

| Field | Value |
|---|---|
| Name | `personal-agent-demo` (the address becomes `https://<name>.onrender.com`; Render may add a random suffix, as in `personal-agent-1i23`) |
| Language | Python 3 |
| Branch | `hosted-parity` |
| Region | Singapore |
| Compute plan | **Free** |
| Build Command | below |
| Start Command | below |
| Health Check Path | `/healthz` |

Build Command:

```
pip install -c constraints.txt -e ".[api,postgres]" && npm --prefix web ci --include=dev --no-audit --no-fund && npm --prefix web run build
```

Start Command:

```
export PA_API_PUBLIC_URL="${PA_API_PUBLIC_URL:-$RENDER_EXTERNAL_URL}" && mkdir -p /tmp/pa /tmp/crewai && echo '{"first_execution_done": true, "trace_consent": false}' > /tmp/crewai/.crewai_user.json && exec uvicorn personal_agent.api:create_app --factory --host 0.0.0.0 --port $PORT --workers 1 --loop asyncio --no-proxy-headers --no-access-log --limit-concurrency 40 --timeout-graceful-shutdown 15
```

`--no-proxy-headers` matters: Render sets `FORWARDED_ALLOW_IPS=*`, with which uvicorn would believe an address any
visitor typed into a header. `--workers 1` overrides Render's own worker count.

3. **Environment**: *Add variable > Import from .env*, and paste the contents of [render.env.example](render.env.example).
   Then add these four by hand:

| Name | Value |
|---|---|
| `PA_SESSION_SECRET` | a new random value: run the password command of step 1 again |
| `GROQ_DEMO_API_KEY` | the key of step 2 |
| `PA_DATABASE_URL` | the whole Neon connection string |
| `PA_PREVIEW_DATABASE_HOST` | the Neon host name only |

4. Create the service and watch the log. It is ready when Render says **Live**. A line `The API can't start: …` names
   the setting that is wrong (never its value).

## 4. Check it, before giving anyone the address

1. Open the address, press **Try Demo**, and walk the [smoke test](../native/README.md#step-5-smoke-test-in-the-browser-about-10-minutes-real-model).
2. **Metrics**: memory while an answer and a task run must stay well under 512 MB.
3. Leave it until Render has put it to sleep (15 idle minutes, the log shows `Shutting down`), then time the first page
   and the first message. Measured on 2026-12-09 on the free instance (0.1 CPU, 512 MB):

   | | Without `PA_WARMUP` | With `PA_WARMUP=on` |
   |---|---|---|
   | first page after sleep | about 30 s | about 30 s |
   | AI libraries ready | on the first use: 30 s for history plus 48 s for a to-do command | about 55 s after start, in the background |
   | a to-do, note or memory command | 0.1 to 0.2 s once loaded | the same; 5 s when sent within a minute of waking, 80 to 90 s after the first click if sent at once |
   | a model answer (Groq) | about 5 s | about 5 s |

   Memory: 337 to 349 MB at its peak, of 512 MB. The app logs `rss_mb`, `peak_mb` and `warmup_s` itself (Render's free plan
   hides memory graphs). The page tells a visitor who has waited 15 s that the free server is starting.
4. Neon **Monitoring**: the compute should go idle within 5 minutes of the last use.

## 5. Visitor addresses (checked on 2026-12-09)

The probe (`proxy_probe.py`, set as the Start Command for a few minutes) showed what reaches the app on Render:

- The connection comes from `127.0.0.1` (a proxy on the instance), so a visitor's address is only in headers.
- `X-Forwarded-For` arrives as `<anything the caller typed>,<the caller's real address>, <a Cloudflare address>, <a 10.x
  address>`. Cloudflare and Render each add an entry on the right, and the Cloudflare address changes between requests.
  `True-Client-IP` and `CF-Connecting-IP` carry the real address too; a request that forges the Cloudflare ones is
  refused by Cloudflare itself (error 1000).
- The app takes the **last** address in `X-Forwarded-For` that is not a trusted proxy. `PA_GUEST_TRUSTED_PROXIES` therefore
  lists `127.0.0.0/8`, `10.0.0.0/8` and Cloudflare's published ranges (www.cloudflare.com/ips-v4 and ips-v6; they change
  rarely: compare now and then). What a caller types sits to the left of the real address and is never reached.
- A caller who reaches the app by another way gets no borrowed address; a chain without a real address counts as the
  proxy itself (one shared bucket, never a free one). `tests/test_render_deploy.py` keeps these cases.

To look again, set the Start Command to `python deploy/render/proxy_probe.py`, deploy, request the address (once with
`curl.exe -H "X-Forwarded-For: 1.2.3.4" https://<name>.onrender.com/`), then put the app's Start Command back.

## Staying free

- No keep-alive pinger or uptime monitor: Render may sleep after 15 idle minutes, and an app that never sleeps keeps
  Neon awake too.
- Neon Free has 100 compute-hours a month. With `PA_SWEEP_SECONDS=1800` and nobody visiting, the sweep alone uses at
  most about 30 of them even if Render never sleeps.
- Expired guest data is removed at the next sweep: within half an hour of expiry while the service is awake, otherwise
  when it next wakes. The guest's session is refused from the moment it expires.
- All guests together share 50 messages a day.
- Auto-Deploy is on: a push to `hosted-parity` redeploys. `main` is not used.
