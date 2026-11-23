// One task: its permission preview before approval, each step as it runs, what needs the person, and the results with
// the verification read back from their stores. Adapted from the ui-astryx prototype's TaskPanel, now fed by the W5
// API. Every button shown is one the backend listed in `actions` (or a step's `needs`); this panel decides nothing.

import {useCallback, useEffect, useState} from 'react';
import {VStack, HStack, StackItem} from '@astryxdesign/core/Layout';
import {Text, Heading} from '@astryxdesign/core/Text';
import {AlertDialog} from '@astryxdesign/core/AlertDialog';
import {Banner} from '@astryxdesign/core/Banner';
import {Button} from '@astryxdesign/core/Button';
import {Divider} from '@astryxdesign/core/Divider';
import {Icon} from '@astryxdesign/core/Icon';
import {List, ListItem} from '@astryxdesign/core/List';
import {Markdown} from '@astryxdesign/core/Markdown';
import {ProgressBar} from '@astryxdesign/core/ProgressBar';
import {StatusDot} from '@astryxdesign/core/StatusDot';
import {Token} from '@astryxdesign/core/Token';
import {CheckCircleIcon, GlobeAltIcon, QuestionMarkCircleIcon, ServerStackIcon, ShieldCheckIcon, XCircleIcon} from
  '@heroicons/react/24/outline';

import {api, seg} from '../api/client';
import type {Preview, TaskDetail, TaskResults, TaskStatusView, TaskStep} from '../api/types';
import {ErrorState, Loading, useAction, useResource, when} from '../components/kit';
import {sleep} from '../chat/ChatProvider';
import {inWords, STEP_STATUS, TASK_STATUS, TEMPLATE_NAME} from './labels';

export const STATUS_POLL_MS = 1000;
const FINISHED = new Set(['completed', 'partially_completed', 'failed', 'cancelled']);

function output(step: TaskResults['steps'][number] | undefined): string | null {
  const out = step?.output;
  if (!out) return null;
  for (const key of ['saved', 'changed', 'already', 'refused']) {
    if (typeof out[key] === 'string') return out[key] as string;
  }
  if (out.reconciled === true) return 'Found already done after the app restarted (not repeated).';
  return null;
}

function StepRow({step, result, onAnswer, onDecide, pending}: {
  step: TaskStep;
  result: TaskResults['steps'][number] | undefined;
  onAnswer: (step: TaskStep, yes: boolean) => void;
  onDecide: (step: TaskStep, retry: boolean) => void;
  pending: boolean;
}) {
  const status = STEP_STATUS[step.status] ?? {label: step.status, dot: 'neutral' as const};
  const detail = [
    step.purpose,
    step.attempts > 1 ? `${step.attempts} attempts` : null,
    step.error_class ? `Not done: ${inWords(step.error_code && step.error_class === 'budget_exhausted'
      ? step.error_code : step.error_class)}` : null,
    output(result),
  ].filter(Boolean).join(' · ');
  return (
    <ListItem
      align="start"
      startContent={<StatusDot variant={status.dot} label={status.label} isPulsing={step.status === 'running'} />}
      label={step.description}
      description={
        <VStack gap={1}>
          {detail && <Text type="supporting">{detail}</Text>}
          {step.needs === 'confirmation' && (
            <HStack gap={2} wrap="wrap">
              <Text type="supporting" color="secondary">This step changes your data, so it asks first.</Text>
              <Button label="No, skip it" variant="secondary" size="sm" isDisabled={pending}
                onClick={() => onAnswer(step, false)} />
              <Button label="Yes, do it" variant="primary" size="sm" isDisabled={pending}
                onClick={() => onAnswer(step, true)} />
            </HStack>
          )}
          {step.needs === 'decision' && (
            <VStack gap={1}>
              <Text type="supporting" color="secondary">
                The app stopped while this step ran, and whether it finished can't be told. Check your to-dos or
                notes, then choose.
              </Text>
              <HStack gap={2} wrap="wrap">
                <Button label="Run it again" variant="secondary" size="sm" isDisabled={pending}
                  onClick={() => onDecide(step, true)} />
                <Button label="Leave it" variant="secondary" size="sm" isDisabled={pending}
                  onClick={() => onDecide(step, false)} />
              </HStack>
            </VStack>
          )}
        </VStack>
      }
      endContent={<Text type="supporting">{status.label}</Text>}
    />
  );
}

function PreviewSection({preview}: {preview: Preview}) {
  return (
    <VStack gap={3}>
      <Banner
        status="info"
        icon={<Icon icon={ShieldCheckIcon} size="md" />}
        title="Nothing has run yet"
        description={'Approving runs exactly this plan. If it changes, you are asked again. An approval lapses after '
          + '15 minutes, and a task must start within 10 minutes of being planned.'}
      />
      <List header={<Text type="label" weight="semibold">What it would do, in order</Text>} hasDividers edge="flush">
        {preview.steps.map(step => (
          <ListItem
            key={step.ref_id}
            align="start"
            startContent={<Icon icon={step.web ? GlobeAltIcon : ServerStackIcon} size="sm" color="secondary" />}
            label={`${step.position + 1}. ${step.name}`}
            description={
              <VStack gap={0.5}>
                <Text type="supporting">{step.purpose}</Text>
                <Text type="supporting" color="secondary">
                  Reads {step.reads} · changes {step.writes} · {step.web ? 'uses the web' : 'no web'}
                </Text>
                <Text type="supporting" color="secondary">Leaves the app: {step.external}</Text>
                <Text type="supporting" color="secondary">{step.confirm_note}</Text>
              </VStack>
            }
          />
        ))}
      </List>
      {preview.asks_separately.length > 0 && (
        <Text type="supporting">These steps will still ask you on their own: {preview.asks_separately.join(', ')}.</Text>
      )}
    </VStack>
  );
}

export function TaskPanel({taskId, onChanged, onDeleted}: {
  taskId: string;
  onChanged: () => void;
  onDeleted: () => void;
}) {
  const detail = useResource<TaskDetail>(signal => api.get(`/api/tasks/${seg(taskId)}`, signal), taskId);
  const task = detail.data?.task;
  const status = task?.status;
  const preview = useResource<Preview | null>(
    signal => (status === 'awaiting_confirmation' ? api.get(`/api/tasks/${seg(taskId)}/preview`, signal)
      : Promise.resolve(null)),
    `${taskId}:${status}`,
  );
  const results = useResource<TaskResults | null>(
    signal => (status && status !== 'awaiting_confirmation' ? api.get(`/api/tasks/${seg(taskId)}/results`, signal)
      : Promise.resolve(null)),
    `${taskId}:${status}:${task?.updated_at}`,
  );
  const action = useAction();
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [progress, setProgress] = useState<TaskStatusView | null>(null);
  const running = Boolean(detail.data?.running) || status === 'running';

  const reloadDetail = detail.reload; // stable: the polling loop below is not restarted by every render
  const refresh = useCallback(async () => {
    await reloadDetail();
    onChanged();
  }, [reloadDetail, onChanged]);

  // while it runs: poll its status (reads only) until the backend says the run is over, then read it all again
  useEffect(() => {
    if (!running) return;
    const controller = new AbortController();
    void (async () => {
      while (!controller.signal.aborted) {
        await sleep(STATUS_POLL_MS, controller.signal);
        if (controller.signal.aborted) return;
        try {
          const view = await api.get<TaskStatusView>(`/api/tasks/${seg(taskId)}/status`, controller.signal);
          setProgress(view);
          if (!view.running) {
            void refresh();
            return;
          }
        } catch {
          return; // shown by the next read; never hammered
        }
      }
    })();
    return () => controller.abort();
  }, [running, taskId, refresh]);

  if (detail.loading && !detail.data) return <Loading label="Loading the task" />;
  if (detail.error && !detail.data) return <ErrorState error={detail.error} onRetry={() => void detail.reload()} />;
  if (!detail.data || !task) return null;

  const actions = new Set(detail.data.actions);
  const steps = detail.data.steps;
  const done = (progress?.step_status.succeeded ?? steps.filter(s => s.status === 'succeeded').length);
  const label = TASK_STATUS[task.status];
  const resultFor = (id: string) => results.data?.steps.find(s => s.id === id);
  const finished = FINISHED.has(task.status);

  const post = (name: string, path: string, body?: unknown) =>
    action.run(name, async () => {
      await api.post(path, body);
      await refresh();
    });

  return (
    <VStack gap={4}>
      <VStack gap={1}>
        <HStack gap={2} vAlign="center" wrap="wrap">
          <Text type="supporting">{TEMPLATE_NAME[task.template ?? ''] ?? 'Task'}</Text>
          <Token color={label.color} label={label.label} />
          {task.verification && <Token color={task.verification === 'verified' ? 'green' : 'orange'}
            label={task.verification === 'verified' ? 'Verified' : inWords(task.verification)} />}
        </HStack>
        <Heading level={2}>{task.objective}</Heading>
        <Text type="supporting" color="secondary">
          Planned {when(task.created_at)} · {steps.length} steps · {task.tokens_used.toLocaleString()}
          {task.token_ceiling ? ` of ${task.token_ceiling.toLocaleString()}` : ''} tokens used
          {task.outcome_code && finished ? ` · ${inWords(task.outcome_code)}` : ''}
          {task.approval_expires_at ? ` · approval lapses ${when(task.approval_expires_at)}` : ''}
        </Text>
      </VStack>

      <ErrorState error={action.error} />

      {task.status !== 'awaiting_confirmation' && (
        <ProgressBar
          label="Steps done"
          value={done}
          max={Math.max(steps.length, 1)}
          hasValueLabel
          isIndeterminate={running && done === 0}
          formatValueLabel={(v, max) => `${v} of ${max} steps`}
          variant={task.status === 'completed' ? 'success' : task.status === 'failed' ? 'error'
            : task.status === 'partially_completed' ? 'warning' : task.status === 'cancelled' ? 'neutral' : 'accent'}
        />
      )}

      {task.status === 'awaiting_confirmation' && (preview.data ? <PreviewSection preview={preview.data} />
        : preview.error ? <ErrorState error={preview.error} onRetry={() => void preview.reload()} />
          : <Loading label="Loading the preview" />)}

      {task.status === 'waiting' && !running && (
        <Banner status="warning" icon={<Icon icon={QuestionMarkCircleIcon} size="md" />} title="This task is waiting"
          description={steps.some(s => s.needs) ? 'A step below needs your answer. Then choose Resume.'
            : 'Choose Resume to carry on from where it stopped. Finished steps are not repeated.'} />
      )}

      {task.status !== 'awaiting_confirmation' && (
        <List header={<Text type="label" weight="semibold">Steps, in order</Text>} hasDividers edge="flush">
          {steps.map(step => (
            <StepRow
              key={step.id}
              step={step}
              result={resultFor(step.id)}
              pending={action.pending != null}
              onAnswer={(s, yes) => void post('confirm', `/api/tasks/${seg(taskId)}/steps/${seg(s.id)}/confirm`,
                {answer: yes})}
              onDecide={(s, retry) => void post(retry ? 'retry' : 'give-up',
                `/api/tasks/${seg(taskId)}/steps/${seg(s.id)}/${retry ? 'retry' : 'give-up'}`)}
            />
          ))}
        </List>
      )}

      {results.data && results.data.checks.length > 0 && (
        <>
          <Divider />
          <List
            header={<Text type="label" weight="semibold">Verification, read back from your to-dos and notes</Text>}
            edge="flush"
            density="compact">
            {results.data.checks.map(check => (
              <ListItem
                key={check.name}
                startContent={<Icon icon={check.passed ? CheckCircleIcon : XCircleIcon} size="sm"
                  color={check.passed ? 'success' : check.passed === null ? 'secondary' : 'error'} />}
                label={check.name}
                description={check.detail || (check.passed === null ? 'not checked' : undefined)}
              />
            ))}
          </List>
        </>
      )}
      {finished && results.data?.steps[0]?.output?.plan != null && (
        <>
          <Divider />
          <VStack gap={1}>
            <Text type="label" weight="semibold">The plan</Text>
            <Markdown density="compact">{String(results.data.steps[0].output.plan)}</Markdown>
          </VStack>
        </>
      )}

      <HStack gap={2} vAlign="center" wrap="wrap">
        <StackItem size="fill">
          <Text type="supporting" color="secondary">
            {running ? 'Running. Cancelling lets the step that is running finish; nothing else starts.'
              : task.status === 'awaiting_confirmation' ? 'Approve runs exactly the plan above.' : ''}
          </Text>
        </StackItem>
        {actions.has('reject') && (
          <Button label="Reject" variant="secondary" isDisabled={action.pending != null}
            onClick={() => void post('reject', `/api/tasks/${seg(taskId)}/reject`)} />
        )}
        {actions.has('cancel') && (
          <Button label="Cancel task" variant="secondary" isDisabled={action.pending != null}
            onClick={() => void post('cancel', `/api/tasks/${seg(taskId)}/cancel`)} />
        )}
        {actions.has('approve') && (
          <Button label="Approve" variant="primary" isLoading={action.pending === 'approve'}
            isDisabled={!preview.data || action.pending != null}
            onClick={() => void post('approve', `/api/tasks/${seg(taskId)}/approve`,
              {fingerprint: preview.data?.fingerprint})} />
        )}
        {actions.has('execute') && !running && (
          <Button label={task.status === 'waiting' ? 'Resume' : 'Run it'} variant="primary"
            isLoading={action.pending === 'execute'} isDisabled={action.pending != null}
            onClick={() => void post('execute', `/api/tasks/${seg(taskId)}/execute`)} />
        )}
        {actions.has('delete') && (
          <Button label="Delete record" variant="secondary" isDisabled={action.pending != null}
            onClick={() => setConfirmDelete(true)} />
        )}
      </HStack>

      <AlertDialog
        isOpen={confirmDelete}
        onOpenChange={setConfirmDelete}
        title="Delete this task's record?"
        description="The task and its steps leave your task history. Your to-dos and notes stay as they are."
        actionLabel="Delete record"
        isActionLoading={action.pending === 'delete'}
        onAction={() =>
          void action.run('delete', async () => {
            await api.delete(`/api/tasks/${seg(taskId)}`);
            setConfirmDelete(false);
            onDeleted();
          })
        }
      />
    </VStack>
  );
}
