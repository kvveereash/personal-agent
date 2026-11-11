// Synthetic content for the Personal Agent UI prototype. Every task, step and check mirrors what the real task
// engine stores (src/personal_agent/task_*.py); none of it is real user data.

export type StepStatus =
  | 'pending'
  | 'awaiting_confirmation'
  | 'running'
  | 'succeeded'
  | 'skipped'
  | 'cancelled';

export type TaskStatus =
  | 'awaiting_confirmation'
  | 'running'
  | 'waiting'
  | 'completed'
  | 'partially_completed'
  | 'cancelled';

export type TaskStep = {
  id: string;
  name: string;
  purpose: string;
  uses: string;
  changes: string;
  leaves: string;
  confirmation: string;
  status: StepStatus;
  result?: string;
  after?: string;
};

export type Check = {name: string; passed: boolean | null; detail: string};

export type Task = {
  id: string;
  objective: string;
  template: string;
  status: TaskStatus;
  outcome?: string;
  verification?: 'verified' | 'partially_verified' | 'failed_verification';
  created: string;
  tokensUsed: number;
  tokenCeiling: number;
  steps: TaskStep[];
  checks: Check[];
};

const local = 'none (stays on this computer)';

export const TASKS: Task[] = [
  {
    id: 't-afternoon',
    objective:
      'plan my afternoon: repot the fern 30m, review the pottery invoice, call the plumber 15m',
    template: 'Plan and add',
    status: 'awaiting_confirmation',
    created: '2026-11-11T14:02:00',
    tokensUsed: 0,
    tokenCeiling: 20000,
    steps: [
      {
        id: 'plan',
        name: 'Plan the tasks',
        purpose: 'Put the tasks in order with their times. Changes nothing.',
        uses: 'Daily planner',
        changes: 'nothing',
        leaves: local,
        confirmation: 'No confirmation: it changes nothing',
        status: 'pending',
      },
      {
        id: 'check_list',
        name: 'Read the to-do list',
        purpose: 'So nothing already on it is added twice.',
        uses: 'List to-dos',
        changes: 'nothing',
        leaves: local,
        confirmation: 'No confirmation: it changes nothing',
        status: 'pending',
      },
      {
        id: 'add_1',
        name: 'Add a to-do: repot the fern 30m',
        purpose: 'Add it to the to-do list.',
        uses: 'Add a to-do',
        changes: 'adds one to-do',
        leaves: local,
        confirmation: 'Covered by your approval of this task',
        status: 'pending',
        after: 'Plan the tasks, Read the to-do list',
      },
      {
        id: 'add_2',
        name: 'Add a to-do: review the pottery invoice',
        purpose: 'Add it to the to-do list.',
        uses: 'Add a to-do',
        changes: 'adds one to-do',
        leaves: local,
        confirmation: 'Covered by your approval of this task',
        status: 'pending',
        after: 'Plan the tasks, Read the to-do list',
      },
      {
        id: 'add_3',
        name: 'Add a to-do: call the plumber 15m',
        purpose: 'Add it to the to-do list.',
        uses: 'Add a to-do',
        changes: 'adds one to-do',
        leaves: local,
        confirmation: 'Covered by your approval of this task',
        status: 'pending',
        after: 'Plan the tasks, Read the to-do list',
      },
    ],
    checks: [],
  },
  {
    id: 't-sourdough',
    objective:
      'research how to keep a sourdough starter healthy and save the findings in my notes',
    template: 'Research and save',
    status: 'completed',
    verification: 'verified',
    created: '2026-11-11T11:40:00',
    tokensUsed: 552,
    tokenCeiling: 20000,
    steps: [
      {
        id: 'research',
        name: 'Research the topic',
        purpose:
          'Search for the topic, read one page and summarise only what it says. Sends the search words only.',
        uses: 'Web research',
        changes: 'nothing',
        leaves: 'the search words only, never your notes, to-dos or memories',
        confirmation: 'No confirmation: it changes nothing',
        status: 'succeeded',
        result: '1 page read',
      },
      {
        id: 'save_note',
        name: 'Save the note "Sourdough starter"',
        purpose: 'Save the summary as a new note. An existing note is never overwritten.',
        uses: 'Create note',
        changes: 'creates a new note',
        leaves: local,
        confirmation: 'Covered by your approval of this task',
        status: 'succeeded',
        result: "note 'research-how-to-keep-a-sourdough-starter-healthy'",
        after: 'Research the topic',
      },
    ],
    checks: [
      {name: 'Research read at least one page', passed: true, detail: '1 page read'},
      {
        name: 'Note saved',
        passed: true,
        detail: 'it holds exactly the research summary',
      },
    ],
  },
  {
    id: 't-drill',
    objective: "Remove 'return the drill' from my list",
    template: 'Steps',
    status: 'waiting',
    created: '2026-11-11T10:15:00',
    tokensUsed: 0,
    tokenCeiling: 20000,
    steps: [
      {
        id: 'list',
        name: 'List the to-dos',
        purpose: 'Read the list first.',
        uses: 'List to-dos',
        changes: 'nothing',
        leaves: local,
        confirmation: 'No confirmation: it changes nothing',
        status: 'succeeded',
        result: '3 open to-dos',
      },
      {
        id: 'delete',
        name: 'Delete to-do #3',
        purpose: 'Deletes a to-do, after asking.',
        uses: 'Delete to-do',
        changes: 'deletes one to-do',
        leaves: local,
        confirmation: 'Asks you separately, just before it runs',
        status: 'awaiting_confirmation',
        after: 'List the to-dos',
      },
    ],
    checks: [],
  },
  {
    id: 't-tidal',
    objective: 'Plan my day, research tidal power and remind me to read it',
    template: 'Steps',
    status: 'partially_completed',
    outcome: 'Budget used up',
    verification: 'partially_verified',
    created: '2026-11-10T16:30:00',
    tokensUsed: 480,
    tokenCeiling: 3000,
    steps: [
      {
        id: 'plan',
        name: 'Plan the day',
        purpose: 'Put the tasks in order.',
        uses: 'Daily planner',
        changes: 'nothing',
        leaves: local,
        confirmation: 'No confirmation: it changes nothing',
        status: 'succeeded',
        result: 'plan made',
      },
      {
        id: 'research',
        name: 'Research tidal power',
        purpose: 'Search and summarise one page.',
        uses: 'Web research',
        changes: 'nothing',
        leaves: 'the search words only',
        confirmation: 'No confirmation: it changes nothing',
        status: 'skipped',
        result: "Not started: it would pass the task's token budget",
      },
      {
        id: 'add',
        name: 'Add a to-do: read about tidal power',
        purpose: 'Remind you to read it.',
        uses: 'Add a to-do',
        changes: 'adds one to-do',
        leaves: local,
        confirmation: 'Covered by your approval of this task',
        status: 'skipped',
        result: 'Skipped: the research it needs did not run',
        after: 'Research tidal power',
      },
    ],
    checks: [
      {name: 'Step 1', passed: true, detail: 'its own result'},
      {name: 'Step 2', passed: false, detail: 'it was skipped'},
      {name: 'Step 3', passed: false, detail: 'it was skipped'},
    ],
  },
  {
    id: 't-craft',
    objective:
      'could you plan out my tasks: sand the stool, rinse the paintbrushes, label the jars',
    template: 'Plan and add',
    status: 'cancelled',
    created: '2026-11-10T09:05:00',
    tokensUsed: 512,
    tokenCeiling: 20000,
    steps: [
      {
        id: 'plan',
        name: 'Plan the tasks',
        purpose: 'Put the tasks in order.',
        uses: 'Daily planner',
        changes: 'nothing',
        leaves: local,
        confirmation: 'No confirmation: it changes nothing',
        status: 'succeeded',
      },
      {
        id: 'add_1',
        name: 'Add a to-do: sand the stool',
        purpose: 'Add it to the to-do list.',
        uses: 'Add a to-do',
        changes: 'adds one to-do',
        leaves: local,
        confirmation: 'Covered by your approval of this task',
        status: 'succeeded',
        result: '#1 sand the stool',
      },
      {
        id: 'add_2',
        name: 'Add a to-do: rinse the paintbrushes',
        purpose: 'Add it to the to-do list.',
        uses: 'Add a to-do',
        changes: 'adds one to-do',
        leaves: local,
        confirmation: 'Covered by your approval of this task',
        status: 'succeeded',
        result: '#2 rinse the paintbrushes',
      },
      {
        id: 'add_3',
        name: 'Add a to-do: label the jars',
        purpose: 'Add it to the to-do list.',
        uses: 'Add a to-do',
        changes: 'adds one to-do',
        leaves: local,
        confirmation: 'Covered by your approval of this task',
        status: 'cancelled',
        result: 'Not run: you cancelled the task',
      },
    ],
    checks: [],
  },
];

export const TASK_STATUS: Record<
  TaskStatus,
  {label: string; badge: 'warning' | 'info' | 'neutral' | 'error' | 'success'}
> = {
  awaiting_confirmation: {label: 'Needs approval', badge: 'warning'},
  running: {label: 'Running', badge: 'info'},
  waiting: {label: 'Needs your yes', badge: 'warning'},
  completed: {label: 'Completed', badge: 'neutral'},
  partially_completed: {label: 'Partly done', badge: 'error'},
  cancelled: {label: 'Cancelled', badge: 'neutral'},
};

export const STEP_STATUS: Record<
  StepStatus,
  {label: string; dot: 'success' | 'warning' | 'error' | 'accent' | 'neutral'}
> = {
  pending: {label: 'Waiting to run', dot: 'neutral'},
  awaiting_confirmation: {label: 'Asking you', dot: 'warning'},
  running: {label: 'Running', dot: 'accent'},
  succeeded: {label: 'Done', dot: 'success'},
  skipped: {label: 'Skipped', dot: 'error'},
  cancelled: {label: 'Cancelled', dot: 'neutral'},
};

export const CHATS = {
  today: ['Plan my afternoon', 'Sourdough starter notes', 'What can you do?'],
  earlier: ['Tidal power reading list', 'Craft day', 'Dentist reminder'],
};

export const MODEL = {name: 'qwen3.5:2b', where: 'Ollama, on this computer'};
