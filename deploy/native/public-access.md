# Public access through Tailscale Funnel

Funnel gives this computer a public `https://` address and forwards it to the demo on `127.0.0.1:8000`. No router
change, no domain, no payment (Funnel is on every Tailscale plan; it is still labelled beta, with bandwidth limits).

Do this only after the demo runs under the [restricted account](restricted-account.md).

## Once

1. **Install Tailscale** from <https://tailscale.com/download/windows> (needs an administrator password) and sign in
   with your own account, in your own Windows account.
2. **Rename the machine first**, in the Tailscale admin console under *Machines*, *Edit machine name*, to something
   neutral such as `pa-demo`. HTTPS certificates are listed in public logs, so the name becomes public.
3. **Keep it connected when you switch Windows accounts:** tray icon, *Preferences*, *Run unattended*.
4. **Tell the app its public address.** In the demo account, open `%USERPROFILE%\PersonalAgent\demo.env` in Notepad and
   change these two lines (use your machine's address as Tailscale shows it, with no `/` at the end), then restart the
   app:

   ```text
   PA_API_PUBLIC_URL=https://pa-demo.your-tailnet.ts.net
   PA_GUEST_TRUSTED_PROXIES=127.0.0.1
   ```

   The first makes the app answer to that name only (besides `localhost`), accept sign-ins only from that page and mark
   its cookie `Secure`. The second makes it read each visitor's address from what Tailscale forwards, so limits apply
   per visitor. After this, use the public address in your own browser too: `http://localhost:8000` no longer signs in.

## Turn it on

In your own account, with the app running in the demo account:

```powershell
tailscale funnel 8000
```

The first time it may print a link to allow Funnel for your tailnet. It then shows the public address and stays in the
foreground. **Ctrl+C turns it off.** Do not add `--bg`, which would keep it open after the window closes.

## Check it once, from outside

Use a phone with Wi-Fi off:

1. Open the address and press **Try Demo**; send `plan my day`, then one open question.
2. Sign out and press **Try Demo** again until it refuses: the fourth start within an hour must be refused.
3. From a different network (the computer's own browser is fine), **Try Demo** must still work. If it is refused too,
   visitors are not being told apart: turn the tunnel off.

Afterwards this must show no public address:

```powershell
tailscale funnel status
```

## Limits to know

- The demo is reachable only while the computer is on and awake, the demo account stays signed in and the tunnel runs.
- Guest limits are in the settings file: 3 new demos per visitor per hour, 20 per hour in all, 10 at once, 15 messages
  per guest per day, 50 model answers per day across guests. Groq's free plan has no charges; when its quota is used up,
  model answers stop until it resets.
- Anyone who can reach the address can use a demo. Turn the tunnel off when you are not showing it.
