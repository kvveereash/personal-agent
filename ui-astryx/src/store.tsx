// The prototype's app state and a simulated Personal Agent. It routes a message the way the real app does (code
// first, then the local model; the cloud only for one message the person approved), turns a planning request into
// a task that waits for approval, and runs an approved task step by step, reading the result back at the end. All
// data is synthetic and in memory; nothing leaves the browser.

import {createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode} from 'react';
import {useToast} from '@astryxdesign/core/Toast';
import {useAnnounce} from '@astryxdesign/core/hooks';

import {MODEL, TASKS, type Check, type Task, type TaskStep} from './data';

export type View = 'home' | 'chat' | 'tasks' | 'memory';
export type Mode = 'local' | 'cloud' | 'backup';

export type ToolCall = {name: string; target: string; status: 'running' | 'complete'; duration?: string};

export type Message =
  | {id: string; kind: 'user'; text: string; at: string; via?: Mode}
  | {id: string; kind: 'system'; text: string}
  | {
      id: string;
      kind: 'assistant';
      at: string;
      text: string;
      isThinking?: boolean;
      route: string;
      model?: string;
      seconds?: string;
      calls?: ToolCall[];
      source?: {title: string; detail: string};
      taskId?: string;
      remote?: boolean;
    };

export type Memory = {id: number; text: string; saved: string};

export const CLOUD = {name: 'Groq', model: 'Qwen 3.8 27B'};
export const BACKUP = {name: 'Backup model', model: 'GPT-OSS 120B'};

const now = () => new Date().toISOString();
let seq = 100;
const nextId = (p: string) => `${p}-${++seq}`;

const SEED: Message[] = [
  {id: 'm1', kind: 'user', text: 'Remember that I avoid dairy', at: '2026-11-11T13:58:00'},
  {
    id: 'm2',
    kind: 'assistant',
    at: '2026-11-11T13:58:01',
    text: 'Saved: "I avoid dairy" (memory #1). I\'ll keep it in mind in later chats.',
    route: 'Handled by code',
  },
  {id: 'm3', kind: 'user', text: 'research how to make paneer at home', at: '2026-11-11T13:59:00'},
  {
    id: 'm4',
    kind: 'assistant',
    at: '2026-11-11T13:59:13',
    text:
      'Bring two litres of whole milk to a gentle boil, stir in three tablespoons of lemon juice, and wait until the ' +
      'curds separate from the whey. Strain through a muslin cloth, rinse, and press under a weight for about an ' +
      'hour. Fresh paneer keeps two to three days in the fridge, covered with water.\n\n**Note:** this answer ' +
      'mentions milk, but you told me "I avoid dairy" (memory #1). Please don\'t rely on that part of the suggestion.',
    route: 'Research, local model',
    model: MODEL.name,
    seconds: '12.9 s',
    calls: [
      {name: 'search_web', target: 'how to make paneer at home', status: 'complete', duration: '0.6s'},
      {name: 'fetch_webpage', target: 'Making paneer at home', status: 'complete', duration: '0.4s'},
    ],
    source: {title: 'Making paneer at home', detail: 'Source read · 1,240 characters · checked'},
  },
  {
    id: 'm5',
    kind: 'user',
    text: 'plan my afternoon: repot the fern 30m, review the pottery invoice, call the plumber 15m',
    at: '2026-11-11T14:02:00',
  },
  {
    id: 'm6',
    kind: 'assistant',
    at: '2026-11-11T14:02:01',
    text:
      "That's a task of 5 steps: plan, read your list, then add three to-dos. **Nothing runs until you approve " +
      'it.** Here is exactly what it would do.',
    route: 'Task, built by code',
    taskId: 't-afternoon',
  },
];

const SEED_MEMORIES: Memory[] = [
  {id: 1, text: 'I avoid dairy', saved: '2026-11-11T13:58:00'},
  {id: 2, text: 'I work from home on Fridays', saved: '2026-11-09T09:12:00'},
  {id: 3, text: 'My sister Leena lives in Pune', saved: '2026-11-04T18:40:00'},
  {id: 4, text: 'I prefer short answers with the steps first', saved: '2026-10-30T08:05:00'},
];

const local = 'none (stays on this computer)';

function planTask(request: string): Task {
  const items = request.split(':').slice(1).join(':').split(',').map(s => s.trim()).filter(Boolean);
  const steps: TaskStep[] = [
    {id: 'plan', name: 'Plan the tasks', purpose: 'Put the tasks in order.', uses: 'Daily planner',
      changes: 'nothing', leaves: local, confirmation: 'No confirmation: it changes nothing', status: 'pending'},
    {id: 'check_list', name: 'Read the to-do list', purpose: 'So nothing already on it is added twice.',
      uses: 'List to-dos', changes: 'nothing', leaves: local, confirmation: 'No confirmation: it changes nothing',
      status: 'pending'},
    ...items.map((item, i) => ({
      id: `add_${i + 1}`, name: `Add a to-do: ${item}`, purpose: 'Add it to the to-do list.', uses: 'Add a to-do',
      changes: 'adds one to-do', leaves: local, confirmation: 'Covered by your approval of this task',
      status: 'pending' as const, after: 'Plan the tasks, Read the to-do list',
    })),
  ];
  return {
    id: nextId('t'), objective: request, template: 'Plan and add', status: 'awaiting_confirmation',
    created: now(), tokensUsed: 0, tokenCeiling: 20000, steps, checks: [],
  };
}

type Store = {
  view: View;
  setView: (v: View) => void;
  messages: Message[];
  tasks: Task[];
  memories: Memory[];
  todos: string[];
  mode: Mode;
  setMode: (m: Mode) => void;
  busy: boolean;
  activeTaskId: string | null;
  openTask: (id: string | null) => void;
  pendingCloud: {text: string; mode: Mode} | null;
  send: (text: string) => void;
  confirmCloud: (send: boolean) => void;
  stop: () => void;
  newChat: () => void;
  approve: (id: string) => void;
  reject: (id: string) => void;
  cancel: (id: string) => void;
  answerStep: (id: string, yes: boolean) => void;
  forget: (id: number) => void;
  remember: (text: string) => void;
  paletteOpen: boolean;
  setPaletteOpen: (open: boolean) => void;
};

const Ctx = createContext<Store | null>(null);

export function useStore(): Store {
  const s = useContext(Ctx);
  if (s == null) throw new Error('useStore outside StoreProvider');
  return s;
}

export function StoreProvider({children}: {children: ReactNode}) {
  const [view, setView] = useState<View>('chat');
  const [messages, setMessages] = useState<Message[]>(SEED);
  const [tasks, setTasks] = useState<Task[]>(TASKS);
  const [memories, setMemories] = useState<Memory[]>(SEED_MEMORIES);
  const [todos, setTodos] = useState<string[]>(['renew the library card', 'book the dentist', 'return the drill']);
  const [mode, setMode] = useState<Mode>('local');
  const [busy, setBusy] = useState(false);
  const [activeTaskId, setActiveTaskId] = useState<string | null>('t-afternoon');
  const [pendingCloud, setPendingCloud] = useState<{text: string; mode: Mode} | null>(null);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const timers = useRef<number[]>([]);
  const showToast = useToast();
  const announce = useAnnounce();

  const later = useCallback((ms: number, fn: () => void) => {
    timers.current.push(window.setTimeout(fn, ms));
  }, []);
  useEffect(() => () => timers.current.forEach(t => window.clearTimeout(t)), []);

  const patchTask = useCallback((id: string, fn: (t: Task) => Task) => {
    setTasks(prev => prev.map(t => (t.id === id ? fn(t) : t)));
  }, []);

  const push = useCallback((m: Message) => setMessages(prev => [...prev, m]), []);
  const replace = useCallback((id: string, m: Message) => setMessages(prev => prev.map(x => (x.id === id ? m : x))), []);

  // --- the task runner: one step at a time, from the latest state (updaters stay pure: StrictMode runs them
  // twice); a step that changes data and asks on its own would wait for its yes ---
  const tasksRef = useRef(tasks);
  const todosRef = useRef(todos);
  useEffect(() => {
    tasksRef.current = tasks;
    todosRef.current = todos;
  }, [tasks, todos]);

  const runNext = useCallback((id: string) => {
    const task = tasksRef.current.find(t => t.id === id);
    if (task == null || task.status !== 'running') return;
    const i = task.steps.findIndex(s => s.status === 'pending' || s.status === 'running');
    if (i === -1) {
      const listed = todosRef.current;
      const checks: Check[] = [
        {name: 'The plan names every task', passed: true, detail: 'all named'},
        ...task.steps.filter(s => s.id.startsWith('add_')).map(s => {
          const title = s.name.replace('Add a to-do: ', '');
          const at = listed.indexOf(title);
          return {name: `To-do "${title}" added`, passed: at !== -1,
            detail: at !== -1 ? `#${at + 1} is on the list` : 'it is not on the list'};
        }),
      ];
      const verified = checks.every(c => c.passed);
      patchTask(id, t => ({...t, status: verified ? 'completed' : 'partially_completed',
        verification: verified ? 'verified' : 'partially_verified', checks}));
      showToast({body: verified ? 'Task completed and verified: every change was read back from your list.'
        : 'Task finished, but not every change could be found on your list.'});
      announce(verified ? 'Task completed and verified' : 'Task partly verified');
      setMessages(prev => [...prev, {id: nextId('s'), kind: 'system',
        text: verified ? 'Task completed · every change verified' : 'Task finished · not every change verified'}]);
      return;
    }
    const step = task.steps[i];
    if (step.status === 'pending') {
      patchTask(id, t => ({...t, steps: t.steps.map((s, j) => (j === i ? {...s, status: 'running'} : s))}));
      later(700, () => runNext(id));
      return;
    }
    const title = step.name.replace('Add a to-do: ', '');
    const listed = todosRef.current;
    let result = 'plan made on the local model (526 tokens)';
    if (step.id === 'check_list') result = `${listed.length} open to-dos; none of these is on it`;
    if (step.id.startsWith('add_')) {
      const next = [...listed, title];
      todosRef.current = next;
      setTodos(next);
      result = `#${next.length} ${title}`;
    }
    patchTask(id, t => ({...t, tokensUsed: t.tokensUsed + (step.id === 'plan' ? 526 : 0),
      steps: t.steps.map((s, j) => (j === i ? {...s, status: 'succeeded', result} : s))}));
    later(400, () => runNext(id));
  }, [announce, later, patchTask, showToast]);

  const approve = useCallback((id: string) => {
    patchTask(id, t => ({...t, status: 'running'}));
    push({id: nextId('s'), kind: 'system', text: 'Approved by you · the task is running'});
    announce('Task approved; it is running');
    later(300, () => runNext(id));
  }, [announce, later, patchTask, push, runNext]);

  const reject = useCallback((id: string) => {
    patchTask(id, t => ({...t, status: 'cancelled', outcome: 'Rejected: nothing ran',
      steps: t.steps.map(s => ({...s, status: 'cancelled'}))}));
    push({id: nextId('s'), kind: 'system', text: 'Rejected by you · nothing ran'});
    announce('Task rejected; nothing ran');
  }, [announce, patchTask, push]);

  const cancel = useCallback((id: string) => {
    patchTask(id, t => ({...t, status: 'cancelled', outcome: 'Cancelled by you: finished steps are kept',
      steps: t.steps.map(s => (s.status === 'succeeded' ? s : {...s, status: 'cancelled',
        result: 'Not run: you cancelled the task'}))}));
    showToast({body: 'Task cancelled. Steps that already finished are kept and listed.'});
    announce('Task cancelled');
  }, [announce, patchTask, showToast]);

  const answerStep = useCallback((id: string, yes: boolean) => {
    const task = tasks.find(t => t.id === id);
    const step = task?.steps.find(s => s.status === 'awaiting_confirmation');
    if (task == null || step == null) return;
    if (!yes) {
      patchTask(id, t => ({...t, status: 'partially_completed', verification: 'partially_verified',
        outcome: 'You said no to a step',
        steps: t.steps.map(s => (s.id === step.id ? {...s, status: 'skipped', result: 'Skipped: you said no'} : s)),
        checks: t.steps.map((s, i) => ({name: `Step ${i + 1}`, passed: s.id === step.id ? false : true,
          detail: s.id === step.id ? 'you said no' : 'its own result'}))}));
      announce('Step skipped; nothing was deleted');
      return;
    }
    setTodos(list => list.filter(item => item !== 'return the drill'));
    patchTask(id, t => ({...t, status: 'completed', verification: 'verified',
      steps: t.steps.map(s => (s.id === step.id ? {...s, status: 'succeeded', result: 'Deleted #3 return the drill'} : s)),
      checks: [{name: 'Step 1', passed: true, detail: 'its own result'},
        {name: 'Step 2', passed: true, detail: 'read back: #3 is gone'}]}));
    showToast({body: 'Deleted "return the drill", and checked it is gone from your list.'});
    announce('Deleted and verified');
  }, [announce, patchTask, showToast, tasks]);

  // --- routing a message: code first, then the local model; the cloud only after an approval ---
  const answerLocally = useCallback((text: string) => {
    const lower = text.trim().toLowerCase();
    push({id: nextId('u'), kind: 'user', text, at: now()});
    if (/^remember( that)? /.test(lower)) {
      const fact = text.trim().replace(/^remember( that)? /i, '');
      setMemories(m => [{id: (m[0]?.id ?? 0) + 1, text: fact, saved: now()}, ...m]);
      push({id: nextId('a'), kind: 'assistant', at: now(), route: 'Handled by code',
        text: `Saved: "${fact}" (memory #${memories.length + 1}). I'll keep it in mind in later chats.`});
      return;
    }
    if (/^add to my to-?dos?:?/.test(lower)) {
      const item = text.replace(/^add to my to-?dos?:?\s*/i, '');
      setTodos(list => [...list, item]);
      push({id: nextId('a'), kind: 'assistant', at: now(), route: 'Handled by code',
        text: `Added #${todos.length + 1} [ ] ${item}`});
      return;
    }
    if (/^(could you |please )?(plan( out)? my|prioriti[sz]e|organi[sz]e my)/.test(lower) && text.includes(':')) {
      const task = planTask(text);
      setTasks(prev => [task, ...prev]);
      setActiveTaskId(task.id);
      push({id: nextId('a'), kind: 'assistant', at: now(), route: 'Task, built by code', taskId: task.id,
        text: `That's a task of ${task.steps.length} steps. **Nothing runs until you approve it.** Here is exactly ` +
          'what it would do.'});
      return;
    }
    if (lower === 'help' || lower === 'what can you do?') {
      push({id: nextId('a'), kind: 'assistant', at: now(), route: 'Handled by code',
        text: 'I can keep **to-dos**, save **notes**, **remember** facts for later chats, **plan** your day and ' +
          '**research** a topic from one page I read. Multi-step requests become **tasks** you approve first.'});
      return;
    }
    const research = lower.startsWith('research ');
    const id = nextId('a');
    setBusy(true);
    push({id, kind: 'assistant', at: now(), isThinking: true, text: '',
      route: research ? 'Research, local model' : 'Local model', model: MODEL.name,
      calls: research ? [{name: 'search_web', target: text.slice(9), status: 'running'}] : undefined});
    later(research ? 2200 : 1400, () => {
      setBusy(false);
      replace(id, {id, kind: 'assistant', at: now(), route: research ? 'Research, local model' : 'Local model',
        model: MODEL.name, seconds: research ? '11.8 s' : '4.2 s',
        calls: research ? [
          {name: 'search_web', target: text.slice(9), status: 'complete', duration: '0.5s'},
          {name: 'fetch_webpage', target: 'One page from the results', status: 'complete', duration: '0.4s'},
        ] : undefined,
        source: research ? {title: 'One page from the results', detail: 'Source read · checked'} : undefined,
        text: research
          ? 'Here is what that page says, summarised on this computer. (In the prototype the content is a ' +
            'placeholder; the real app writes it only from the page it read.)'
          : 'This is where the local model answers. In the prototype the reply is a placeholder; in the app it ' +
            'streams from qwen3.5:2b on this computer.'});
      announce('Answer ready');
    });
  }, [announce, later, memories.length, push, replace, todos.length]);

  const send = useCallback((text: string) => {
    if (!text.trim() || busy) return;
    if (view !== 'chat') setView('chat');
    if (mode !== 'local') {
      setPendingCloud({text, mode});
      return;
    }
    answerLocally(text);
  }, [answerLocally, busy, mode, view]);

  const confirmCloud = useCallback((go: boolean) => {
    const pending = pendingCloud;
    setPendingCloud(null);
    if (pending == null) return;
    if (!go) {
      setMode('local');
      answerLocally(pending.text);
      return;
    }
    const target = pending.mode === 'cloud' ? CLOUD : BACKUP;
    push({id: nextId('u'), kind: 'user', text: pending.text, at: now(), via: pending.mode});
    const id = nextId('a');
    setBusy(true);
    push({id, kind: 'assistant', at: now(), isThinking: true, text: '', remote: true,
      route: pending.mode === 'cloud' ? 'Cloud model, this message only' : 'Backup model, this message only',
      model: target.model});
    later(1600, () => {
      setBusy(false);
      replace(id, {id, kind: 'assistant', at: now(), remote: true, seconds: '2.1 s', model: target.model,
        route: pending.mode === 'cloud' ? 'Cloud model, this message only' : 'Backup model, this message only',
        text: `${target.name} answered this one message. It saw only the text you approved: no memories, notes, ` +
          'to-dos or earlier messages. The next message is answered on this computer again.'});
    });
    setMode('local');
    announce(`Sent to ${target.name}. Back to local mode.`);
  }, [announce, answerLocally, later, pendingCloud, push, replace]);

  const stop = useCallback(() => {
    timers.current.forEach(t => window.clearTimeout(t));
    timers.current = [];
    setBusy(false);
    setMessages(prev => prev.filter(m => !(m.kind === 'assistant' && m.isThinking)));
    push({id: nextId('s'), kind: 'system', text: 'Stopped by you'});
  }, [push]);

  const newChat = useCallback(() => {
    setMessages([]);
    setActiveTaskId(null);
    setView('home');
  }, []);

  const forget = useCallback((id: number) => {
    setMemories(m => m.filter(x => x.id !== id));
    showToast({body: 'Forgotten. It is no longer used in your chats.'});
    announce('Memory forgotten');
  }, [announce, showToast]);

  const remember = useCallback((text: string) => {
    if (!text.trim()) return;
    setMemories(m => [{id: Math.max(0, ...m.map(x => x.id)) + 1, text: text.trim(), saved: now()}, ...m]);
    showToast({body: `Remembered: "${text.trim()}"`});
  }, [showToast]);

  const value = useMemo<Store>(() => ({
    view, setView, messages, tasks, memories, todos, mode, setMode, busy, activeTaskId,
    openTask: setActiveTaskId, pendingCloud, send, confirmCloud, stop, newChat, approve, reject, cancel, answerStep,
    forget, remember, paletteOpen, setPaletteOpen,
  }), [view, messages, tasks, memories, todos, mode, busy, activeTaskId, pendingCloud, send, confirmCloud, stop,
    newChat, approve, reject, cancel, answerStep, forget, remember, paletteOpen]);

  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}
