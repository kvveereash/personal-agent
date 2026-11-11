# Personal Agent UI prototype (Astryx)

A clickable, working design of Personal Agent's interface, built with the Astryx design system (React 19, theme
`neutral`). It is a prototype: a simulated agent and synthetic data, **not connected** to the Python app, which still
runs its own Streamlit UI (`python -m personal_agent ui`). Nothing leaves the browser.

## Screens

Every page starts from an Astryx page template, as the Astryx workflow asks:

| Screen | Template | File |
|---|---|---|
| App frame: New chat, Search (Ctrl+K), Chat, Tasks, Memory, Help, chats, the local model | `shell-side-nav` | `src/shell/page.tsx` |
| New chat: greeting, composer, what it can do in three groups | `ai-chat-landing` | `src/pages/home/page.tsx` |
| Chat: messages, tool record, sources, saved-fact note, how each answer was made | `ai-chat` | `src/pages/chat/page.tsx` |
| Task panel beside the chat (the template's artifact panel) | `ai-chat` | `src/TaskPanel.tsx` |
| Tasks: filter, table, the selected task | Layout + Table | `src/pages/tasks/page.tsx` |
| Memory: add, search, forget (asks first) | Layout + List | `src/pages/memory/page.tsx` |
| Cloud/Backup approval: exactly what is sent, and what never is | Dialog | `src/CloudApproval.tsx` |

## What you can try

- **Send messages.** "remember that …" and "add to my to-dos: …" are answered by code (no model call). "research …"
  shows the tool record while it works. Anything else shows the local model thinking, then an answer. Stop works
  while it answers.
- **Make a task.** "plan my day: a 30m, b, c" (or the *Plan my day* card) builds a plan-and-add task. Nothing runs
  until you approve it. Approve runs it step by step, then reads every to-do back and shows the verification.
  Cancel keeps finished steps. Reject runs nothing.
- **A delete that asks on its own.** Tasks → "Remove 'return the drill'": its step waits for its own yes.
- **Cloud for one message.** Pick *Cloud* or *Backup* under the message box. Sending opens an approval showing exactly
  what is sent and what never is. *Answer on this computer* keeps it local. After one message it is Local again.
- **Memory.** Add, search, forget (with a confirmation and a notification).
- **Command palette.** Ctrl+K (Cmd+K on a Mac), then arrow keys and Enter.

Status changes are announced to screen readers (`useAnnounce`). Notifications use `useToast`. On a phone the sidebar
becomes a menu and the task panel a full-screen dialog.

## Run

```bash
npm install
npm run dev      # http://localhost:5173
npm run build    # then: npx astryx doctor --built .
```

`astryx doctor` reports no failures. Its style findings are the templates' own frame styles (kept, as the workflow
asks). One change to a frame: the chat fills the shell's content area (`100%`), not the whole viewport (`100dvh`), so
the phone header no longer pushes the message box off the screen.
