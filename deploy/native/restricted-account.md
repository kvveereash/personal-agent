# Run the demo under a separate, restricted Windows account

Do this before the demo is ever made reachable from the internet. If the app were broken into, the intruder would get
the account it runs as. A separate **standard** account has its own profile and cannot open yours.

The demo account gets its own copy of the app and Python, its own PostgreSQL, its own passwords and Groq key setting,
all inside its profile. Only the PostgreSQL 16 programs in `Program Files` are shared.

**A new account is not enough by itself.** A folder directly under `C:\` can usually be read and changed by every account
on the computer, `.env` files included. Step 2 closes the folders you choose.

Stop the demo in your own account first: both use ports 8000 and 5433.

The steps use PowerShell scripts. If Windows says running scripts is disabled, allow your own local scripts once in
each account with `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## 1. Create the account (administrator)

In a PowerShell opened with *Run as administrator*. It asks for the new account's password twice and shows nothing:

```powershell
net user pademo * /add
```

It is a standard user. Do not add it to Administrators.

## 2. Close your folders to it (your account)

Write the list in `%USERPROFILE%\PersonalAgent\protect.txt`, outside the project: one line per folder or file the demo
account must not open, and optionally single files to test.

```text
close C:\a-project-with-secrets
close C:\my-notes
check C:\a-project-with-secrets\.env
```

See what would change (nothing is changed), then apply it:

```powershell
& "C:\Personal agent\deploy\native\protect.ps1"
```

```powershell
& "C:\Personal agent\deploy\native\protect.ps1" -Apply
```

It adds one "deny" rule for `pademo` on each listed folder, which Windows applies to everything inside. Your access,
the owners and other accounts do not change. `-Undo` removes the rules. A folder you do not own needs the same `icacls`
line in an administrator window. **A folder you create under `C:\` later is open until you list it and apply again.**

## 3. Build the kit (your account)

Copies the app, the built page, Python and its packages to `C:\Users\Public\PersonalAgentKit` (about 900 MB), so the
new account downloads nothing. It takes only what the app runs from: no `.env`, secrets, notes, test data or history.

```powershell
& "C:\Personal agent\deploy\native\pack.ps1"
```

## 4. Set up (the new account)

Switch to it: Start, your picture, then `pademo` (the first sign-in takes a few minutes). You stay signed in to your own
account. Open PowerShell there:

```powershell
& C:\Users\Public\PersonalAgentKit\setup-account.ps1
```

It first tries to open everything on your list and every other profile. **If anything opens, it stops** before any key
is entered and marks it `OPEN`; the report is also written beside the kit as `isolation-report.txt`. Then it copies the
files, makes the database, and asks once for the demo's Groq key, typed or pasted hidden. Use a key from a free Groq
account with no payment method.

## 5. Start it

In the new account:

```powershell
& $HOME\pa-app\deploy\native\start.ps1
```

Open <http://localhost:8000> and press **Try Demo**. The first reply after a fresh install can take half a minute while
Python compiles the libraries. The app runs while this account stays signed in: switching back to yours is fine,
signing out or restarting the computer stops it. Ctrl+C stops it.

Use *Switch user*, not `runas`: `runas` puts the demo's processes on your own desktop.

Afterwards delete the kit from your account:

```powershell
Remove-Item -Recurse -Force C:\Users\Public\PersonalAgentKit
```

**Updating later:** run step 3 again, stop the app, then run step 4's command again in the demo account. Its database,
settings and key are kept.

## What this does not do

- It is not a sandbox. The account can still use the internet, run installed programs and reach services on this
  computer, such as Ollama (which asks for no password) and the other PostgreSQL on port 5432 (which does).
- Only what you listed is closed. The check also names the other folders under `C:\` that the account can open.
- It does not protect against someone who has an administrator password.
- A tunnel, when you set one up, must forward port 8000 and nothing else.
