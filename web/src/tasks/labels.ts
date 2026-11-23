import type {TaskStatus} from '../api/types';

type TokenColor = 'gray' | 'blue' | 'green' | 'orange' | 'red';
type DotVariant = 'neutral' | 'accent' | 'success' | 'warning' | 'error';

export const TASK_STATUS: Record<TaskStatus, {label: string; color: TokenColor}> = {
  draft: {label: 'Draft', color: 'gray'},
  awaiting_confirmation: {label: 'Needs your approval', color: 'orange'},
  ready: {label: 'Approved, ready to run', color: 'blue'},
  running: {label: 'Running', color: 'blue'},
  waiting: {label: 'Waiting for you', color: 'orange'},
  completed: {label: 'Completed', color: 'green'},
  partially_completed: {label: 'Partly completed', color: 'orange'},
  failed: {label: 'Failed', color: 'red'},
  cancelled: {label: 'Cancelled', color: 'gray'},
};

export const STEP_STATUS: Record<string, {label: string; dot: DotVariant}> = {
  pending: {label: 'Waiting for earlier steps', dot: 'neutral'},
  ready: {label: 'Ready', dot: 'neutral'},
  awaiting_confirmation: {label: 'Asks you first', dot: 'warning'},
  running: {label: 'Running', dot: 'accent'},
  succeeded: {label: 'Done', dot: 'success'},
  failed: {label: 'Failed', dot: 'error'},
  skipped: {label: 'Skipped', dot: 'neutral'},
  cancelled: {label: 'Cancelled', dot: 'neutral'},
};

// the engine's outcome and error codes, in words (task_store, task_runners); anything else shows as the code
const CODES: Record<string, string> = {
  rejected: 'you rejected the plan',
  superseded: 'replaced by a new plan',
  cancelled: 'cancelled',
  budget_exhausted: 'stopped at a limit',
  completed: 'completed',
  partially_completed: 'partly completed',
  failed: 'failed',
  session_quota: "this session's message limit was reached",
  daily_budget: "the app's daily message budget was reached",
  busy: 'the app was busy with other requests',
  task_token_ceiling: "this task's token limit was reached",
  hosted_budget: 'the per-minute model budget was used up',
  interrupted: 'the app stopped while it ran',
  dependency_failed: 'an earlier step did not succeed',
  provider: 'the model service failed',
  tool_rejected: 'the tool refused it',
  model_failure: 'the model gave no usable answer',
  malformed_arguments: 'its inputs did not pass the checks',
  confirmation_declined: 'you said no',
};

export function inWords(code: string | null | undefined): string {
  if (!code) return '';
  if (CODES[code]) return CODES[code];
  if (code.startsWith('usage_')) return 'your usage limit was reached';
  return code.replaceAll('_', ' ');
}

export const TEMPLATE_NAME: Record<string, string> = {
  plan_and_add: 'Plan and add to-dos',
  research_and_save: 'Research and save a note',
};
