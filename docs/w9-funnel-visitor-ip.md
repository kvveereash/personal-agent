# How a visitor's address reaches the app through Tailscale Funnel

Checked in source on 2026-11-27. **Nothing was run through a tunnel**: Tailscale is not installed and nothing is
exposed. No proxy trust setting was changed; `deploy/local-demo/compose.yaml` keeps `PA_GUEST_TRUSTED_PROXIES: none`
until you approve the architecture below.

**Changed 2026-12-01:** a small gate (`deploy/local-demo/gate/gate.py`) now holds the published port and passes each
connection to the app byte for byte, so the app's caller is the gate (`172.30.1.2`), no longer the front network's
gateway. The headers tailscaled writes arrive unchanged.

## HTTP mode (`tailscale funnel 8080`): the one to use

```
visitor --TLS--> Funnel relay --(POST /v0/ingress, Tailscale-Ingress-Src: ip:port)--> tailscaled on this PC
        --HTTP, X-Forwarded-For set--> 127.0.0.1:8080 (Docker) --> gate --TCP, bytes unchanged--> app (peer = gate)
```

| Step | What happens | Where it was read |
|---|---|---|
| 1. Relay to this PC | `handleServeIngress` takes the visitor's address from `Tailscale-Ingress-Src`, only from a peer with the ingress capability (`canIngress`), and passes it to `HandleIngressTCPConn` | `ipn/ipnlocal/peerapi.go`, releases v1.62.0 and v1.82.0 (identical). On `main` the handler has moved |
| 2. Browser headers removed | The proxy is `httputil.ReverseProxy{Rewrite: ...}`. Go deletes the client's `Forwarded`, `X-Forwarded-For`, `X-Forwarded-Host` and `X-Forwarded-Proto` before `Rewrite` runs | Tailscale `ipn/ipnlocal/serve.go`; Go `net/http/httputil/reverseproxy.go` |
| 3. Address written | `addProxyForwardedHeaders` **sets** `X-Forwarded-For` to the visitor's address (one value). Client `Tailscale-User-*` and `Tailscale-Funnel-Request` are removed; `Tailscale-Funnel-Request: ?1` is set | Tailscale `serve.go` |
| 4. Into Docker | The gate receives the connection from the published port and opens its own to the app, copying the bytes: the header is unchanged and the app's caller is the gate. Only the gate and the app share that network | a test that the bytes arrive unchanged (`tests/test_w9_gate.py`) |
| 5. App | `X-Forwarded-For` is read only from an address in `PA_GUEST_TRUSTED_PROXIES`, taking the last entry; uvicorn runs with `--no-proxy-headers` | `api/guests.py`, tests |

Other headers a browser sends (`X-Real-IP`, custom ones) pass through step 2. The app reads none of them.

## TCP modes (`--tcp`, `--tls-terminated-tcp`): never with a trusted proxy

Tailscale pipes the bytes without reading them, so the browser's own `X-Forwarded-For` reaches the app. With the gateway
trusted, anyone could claim any address and dodge the per-visitor limit. The only way these modes carry the real
address is the PROXY protocol (`--proxy-protocol=1|2`), and uvicorn doesn't read it.

## A PROXY-protocol sidecar: evaluated, not recommended

Funnel in TCP mode with `--proxy-protocol=2`, then a small proxy (HAProxy, nginx or Caddy) in compose that sets
`X-Forwarded-For` from the PROXY header and drops the client's. It would add an image to download and a configuration
that can be wrong, and any program on this PC could send it a fake PROXY header exactly as it can send a fake
`X-Forwarded-For` today. HTTP mode already removes browser headers, so it gains nothing. Keep it in mind only if HTTP
mode ever stops doing so.

## The setting stays `none` until a real Funnel-to-container check passes

`PA_GUEST_TRUSTED_PROXIES: none` is what `deploy/local-demo/compose.yaml` ships. With `none`, every visitor shares one
per-visitor allowance (strict, not open: the overall caps still hold). Nothing below is done yet.

### Exact requirements, all of them

| Part | Requirement |
|---|---|
| Funnel command | HTTP mode only: `tailscale funnel 8080` (public port 443; `--bg` keeps it after a reboot). Never `--tcp` or `--tls-terminated-tcp` |
| Funnel status | `tailscale funnel status` shows the proxy to `http://127.0.0.1:8080` and nothing else |
| Turn off | `tailscale funnel --https=443 8080 off`, or `tailscale funnel reset` |
| Tailnet | Tailscale 1.38.3 or later, MagicDNS, HTTPS certificates, the `funnel` node attribute |
| Published port | the gate only, `127.0.0.1:8080:8080` |
| Network | the internal network `172.30.1.0/24`, with the gate at its fixed address `172.30.1.2`; check with `docker network inspect personal-agent-demo_inner --format "{{range .Containers}}{{.Name}} {{.IPv4Address}} {{end}}"` |
| Trust setting | exactly `172.30.1.2` (never the whole subnet) |
| Server | `--no-proxy-headers` (the image's command; the startup check refuses guest mode without it) |

The command forms are from Tailscale's CLI reference (checked 2026-11-27); only `http://127.0.0.1` backends are
supported there.

### The check, before changing the setting (needs approval: it exposes the port)

1. Run a stand-in that prints what it receives in the app's place (a tiny HTTP server named `app` behind the gate),
   not the app, then `tailscale funnel 8080`.
2. From a phone on mobile data: `curl -H "X-Forwarded-For: 9.9.9.9" https://<machine>.<tailnet>.ts.net/`.
3. It passes only if the stand-in shows the caller `172.30.1.2` and exactly one `X-Forwarded-For` value: the phone's
   public address, not `9.9.9.9`. Repeat from a second network: a second address.
4. Turn Funnel off. Only then set `PA_GUEST_TRUSTED_PROXIES: 172.30.1.2`, and check again that starting demos with
   made-up headers still hits the per-visitor limit.

Optional tightening, if wanted then: believe the header only when it holds exactly one address, which is what
tailscaled writes. The installed Tailscale version must be checked: the sources above are `main` and older releases.

Programs running on this PC can always reach `127.0.0.1:8080` and send any header; so can a container that reaches the
host, since the gate passes it on. That is the owner's own machine, and the overall caps apply to them.
