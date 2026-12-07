// The Tasks view (from the ui-astryx prototype): plan a request, every task grouped by what needs the person, and the
// selected task's panel. Planning is code on the server (no model call); the plan only runs after approval.

import {useCallback, useRef, useState} from 'react';
import {VStack, HStack, StackItem} from '@astryxdesign/core/Layout';
import {Text} from '@astryxdesign/core/Text';
import {Button} from '@astryxdesign/core/Button';
import {Card} from '@astryxdesign/core/Card';
import {EmptyState} from '@astryxdesign/core/EmptyState';
import {Icon} from '@astryxdesign/core/Icon';
import {SegmentedControl, SegmentedControlItem} from '@astryxdesign/core/SegmentedControl';
import {Table, proportional, pixel} from '@astryxdesign/core/Table';
import {TextInput} from '@astryxdesign/core/TextInput';
import {useMediaQuery} from '@astryxdesign/core/hooks';
import {Token} from '@astryxdesign/core/Token';
import {ClipboardDocumentCheckIcon} from '@heroicons/react/24/outline';

import {api, clientToken} from '../api/client';
import {useMe} from '../auth';
import type {TaskDetail, TaskSummary} from '../api/types';
import {ErrorState, Loading, Page, useAction, useResource, when} from '../components/kit';
import {useRouter} from '../router';
import {TASK_STATUS} from '../tasks/labels';
import {TaskPanel} from '../tasks/TaskPanel';

interface Row extends Record<string, unknown> {
  id: string;
  objective: string;
  status: TaskSummary['status'];
  created: string;
}

const FINISHED = ['completed', 'partially_completed', 'failed', 'cancelled'];
const FILTERS: Record<string, {label: string; keep: (t: TaskSummary) => boolean; empty: string}> = {
  needs: {label: 'Needs you', keep: t => t.status === 'awaiting_confirmation' || t.status === 'waiting',
    empty: 'Nothing is waiting for your approval or an answer.'},
  active: {label: 'Active', keep: t => t.status === 'ready' || t.status === 'running', empty: 'No task is running.'},
  finished: {label: 'Finished', keep: t => FINISHED.includes(t.status),
    empty: 'Finished tasks stay here for 30 days.'},
  all: {label: 'All', keep: () => true, empty: 'Plan one above.'},
};

export default function TasksPage({taskId}: {taskId: string | null}) {
  const {navigate} = useRouter();
  const guest = useMe().guest === true; // a demo account has no web research to offer
  const narrow = useMediaQuery('(max-width: 640px)'); // a phone: the table keeps the task and its status
  const list = useResource<{tasks: TaskSummary[]; open: number; max_open: number}>(
    signal => api.get('/api/tasks', signal));
  const [filter, setFilter] = useState('all');
  const [request, setRequest] = useState('');
  const token = useRef(clientToken()); // one per submission: sending it again returns the same task
  const create = useAction();
  const reloadList = list.reload;
  const onChanged = useCallback(() => void reloadList(), [reloadList]);

  const tasks = list.data?.tasks ?? [];
  const shown = tasks.filter(FILTERS[filter].keep);
  const selected = taskId ?? null;
  const needYou = tasks.filter(FILTERS.needs.keep).length;

  const plan = async () => {
    const created = await create.run('plan', () =>
      api.post<TaskDetail>('/api/tasks', {request: request.trim(), client_token: token.current}));
    if (created) {
      token.current = clientToken();
      setRequest('');
      void list.reload();
      navigate({page: 'tasks', taskId: created.task.id});
    }
  };

  const rows: Row[] = shown.map(t => ({id: t.id, objective: t.objective, status: t.status, created: t.created_at}));

  return (
    <Page
      title="Tasks"
      description={`Requests with several steps: you see the plan, approve it, and follow each step. ${needYou > 0
        ? `${needYou} need${needYou === 1 ? 's' : ''} you.` : 'Nothing needs you.'}`}>
      <Card padding={4}>
        <VStack gap={2}>
          <HStack gap={2} vAlign="end" wrap="wrap">
            <StackItem size="fill">
              <TextInput
                label="What should I do?"
                value={request}
                onChange={value => {
                  setRequest(value);
                  create.clearError();
                }}
                placeholder="e.g. plan my day: write the report for 2 hours, call the bank for 15 minutes"
                onKeyDown={(e: React.KeyboardEvent) => {
                  if (e.key === 'Enter' && request.trim()) void plan();
                }}
              />
            </StackItem>
            <Button label="Prepare the plan" variant="primary" isLoading={create.pending === 'plan'}
              isDisabled={!request.trim() || create.pending != null} onClick={() => void plan()} />
          </HStack>
          <Text type="supporting" color="secondary">
            Tasks today: "plan my day: …" with your tasks (give each a time, like "for 30 minutes", and no model is
            needed){guest ? '.' : ', or "research … and save it in my notes".'} {list.data
              ? `${list.data.open} of ${list.data.max_open} open tasks used.` : ''}
          </Text>
          <ErrorState error={create.error} title={create.error?.code === 'not_a_task' ? "That isn't a task" : undefined} />
        </VStack>
      </Card>

      {selected && (
        <Card padding={5}>
          <TaskPanel key={selected} taskId={selected} onChanged={onChanged}
            onDeleted={() => {
              void list.reload();
              navigate({page: 'tasks', taskId: null});
            }} />
        </Card>
      )}

      <HStack gap={3} vAlign="center" wrap="wrap">
        <StackItem size="fill">
          <Text type="label" weight="semibold">Your tasks</Text>
        </StackItem>
        <SegmentedControl label="Show tasks" value={filter} onChange={setFilter} size="sm">
          {Object.entries(FILTERS).map(([key, f]) => (
            <SegmentedControlItem key={key} value={key} label={f.label} />
          ))}
        </SegmentedControl>
      </HStack>

      {list.loading && !list.data ? (
        <Loading label="Loading your tasks" />
      ) : list.error ? (
        <ErrorState error={list.error} onRetry={() => void list.reload()} />
      ) : rows.length === 0 ? (
        <EmptyState icon={<Icon icon={ClipboardDocumentCheckIcon} size="lg" color="secondary" />}
          title={`No tasks: ${FILTERS[filter].label.toLowerCase()}`} description={FILTERS[filter].empty} />
      ) : (
        <Table<Row>
          data={rows}
          idKey="id"
          density="compact"
          columns={[
            {
              key: 'objective',
              header: 'Task',
              width: proportional(3, {minWidth: narrow ? 120 : 200}),
              renderCell: row => (
                <Button label={`Open ${row.objective}`} variant="ghost" size="sm"
                  onClick={() => navigate({page: 'tasks', taskId: row.id})}>
                  <Text maxLines={1} weight={row.id === selected ? 'semibold' : 'normal'}>{row.objective}</Text>
                </Button>
              ),
            },
            {
              key: 'status',
              header: 'Status',
              width: pixel(narrow ? 160 : 190),
              renderCell: row => <Token color={TASK_STATUS[row.status].color} label={TASK_STATUS[row.status].label} />,
            },
            ...(narrow ? [] : [{key: 'created', header: 'Planned', width: pixel(170),
              renderCell: (row: Row) => <Text type="supporting">{when(row.created)}</Text>}]),
          ]}
        />
      )}
    </Page>
  );
}
