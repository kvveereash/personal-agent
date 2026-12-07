// The FastAPI contracts this client reads, as the backend returns them (docs/react-fastapi-architecture.md §3.3,
// §3.11, §3.12; src/personal_agent/api/). Nothing here holds a tenant id: the backend never sends one, and no request
// carries one. The person is whoever the HttpOnly session cookie says, and only the backend reads that cookie.

export interface Me {
  display_name: string;
  email: string;
  signed_in_at: string;
  expires_at: string;
  guest?: boolean; // a temporary demo account (api/guests.py); only sent for one
  local_model?: boolean; // answers come from a model on the demo's own computer; only sent then
}

/** GET /auth/options: which ways in this server offers (the route exists only when the demo is on). */
export interface AuthOptions {
  google: boolean;
  guest: boolean;
  guest_minutes: number | null;
  local_model?: boolean;
}

export interface Todo {
  id: number;
  title: string;
  done: boolean;
  created_at: string;
  completed_at: string | null;
}

export interface Fact {
  id: number;
  content: string;
  category: string;
  source: string;
  created_at: string;
  updated_at: string;
}

export interface UsageToday {
  requests: number;
  input_tokens: number;
  output_tokens: number;
  cost_usd: number;
}

export interface Usage {
  model: string;
  provider: string;
  limits: {daily_requests: number; daily_input_tokens: number; daily_output_tokens: number; daily_cost_usd: number} | null;
  today: UsageToday | null;
  calls_today: number;
  blocked_today: number;
  unavailable: boolean;
}

export interface Storage {
  memory_facts: number | null;
  history_messages: number | null;
  todos_open: number | null;
  todos_done: number | null;
  notes: number | null;
  tasks: number | null;
  tasks_open: number | null;
}

export interface Account extends Me {
  model: string;
  provider: string;
  where: string;
  data_location: string;
  memory_facts: number | null;
  history_messages: number | null;
  storage: Storage;
}

export interface Sessions {
  current: {signed_in_at: string; expires_at: string; provider: string; ends_on_sign_out: boolean};
  others_listed: boolean;
  others_can_be_ended: boolean;
  note: string;
}

// --- chat (W4) ---

export interface Source {
  title: string;
  url: string;
  excerpt: string;
}

export interface Reply {
  kind: string; // answer, help, error, refused, ... as the hosted engine labels it
  text: string;
  route: string;
  model: string;
  seconds: number;
  notes: string[];
  sources: Source[];
  facts: {id: number; category: string; text: string}[];
}

export interface ChatState {
  chat_id: string | null;
  busy: boolean;
  pending_confirmation: string | null;
  progress: {stage: string; text: string} | null;
  last: Reply | null;
  interrupted: boolean; // W8d: the worker answering stopped before the reply was finished
  messages_left: number | null;
  messages_limit: number | null;
}

export interface HistoryMessage {
  role: 'user' | 'assistant';
  text: string;
  kind?: string;
}

// --- tasks (W5) ---

export type TaskStatus =
  | 'draft'
  | 'awaiting_confirmation'
  | 'ready'
  | 'running'
  | 'waiting'
  | 'partially_completed'
  | 'failed'
  | 'completed'
  | 'cancelled';

export type TaskAction = 'approve' | 'reject' | 'execute' | 'cancel' | 'delete';

export interface TaskSummary {
  id: string;
  objective: string;
  status: TaskStatus;
  outcome_code: string | null;
  template: string | null;
  created_at: string;
  updated_at: string;
  finished_at: string | null;
  verification: string | null;
  approval_expires_at: string | null;
  tokens_used: number;
  token_ceiling: number | null;
}

export interface TaskStep {
  id: string;
  ref_id: string | null;
  position: number;
  description: string;
  purpose: string | null;
  capability: string;
  status: string;
  confirm: string;
  confirmation: string | null;
  attempts: number;
  max_attempts: number;
  effect: string | null;
  error_class: string | null;
  error_code: string | null;
  depends_on: string[];
  started_at: string | null;
  finished_at: string | null;
  needs: 'confirmation' | 'decision' | null;
}

export interface TaskDetail {
  task: TaskSummary;
  running: boolean;
  actions: TaskAction[];
  steps: TaskStep[];
  approvals: {at: string; event: string; code: string | null}[];
  resume_plan: {step_id: string; ref_id: string | null; status: string; category: string}[];
}

export interface PreviewStep {
  position: number;
  ref_id: string;
  name: string;
  purpose: string;
  capability: string;
  capability_name: string;
  reads: string;
  writes: string;
  web: boolean;
  external: string;
  confirm: string;
  confirm_note: string;
  depends_on: string[];
  side_effects: string;
  expected: string;
}

export interface Preview {
  task_id: string;
  objective: string;
  template: string | null;
  status: TaskStatus;
  fingerprint: string;
  needs_task_approval: boolean;
  asks_separately: string[];
  steps: PreviewStep[];
  text: string;
}

export interface TaskStatusView {
  id: string;
  status: TaskStatus;
  outcome_code: string | null;
  running: boolean;
  finished: boolean;
  steps: number;
  step_status: Record<string, number>;
  waiting_for: string[];
  needs_decision: string[];
  tokens_used: number;
  token_ceiling: number | null;
  attempts_used: number;
  max_total_attempts: number;
  approval_expires_at: string | null;
  verification: string | null;
  updated_at: string;
  actions: TaskAction[];
}

export interface TaskResults {
  id: string;
  status: TaskStatus;
  outcome_code: string | null;
  finished: boolean;
  report: string;
  verification: string | null;
  checks: {name: string; passed: boolean | null; detail: string}[];
  steps: {
    id: string;
    ref_id: string | null;
    description: string;
    status: string;
    error_class: string | null;
    error_code: string | null;
    output: Record<string, unknown> | null;
  }[];
}
