// The Tasks view: every task, filtered by what needs the person, newest first, and the selected task's steps and
// verification. Rows are a Table (dense data); the detail is the same task panel the chat shows.

import {useState} from 'react';

import {VStack, HStack, StackItem, Layout, LayoutContent} from '@astryxdesign/core/Layout';
import {Text, Heading} from '@astryxdesign/core/Text';
import {Badge} from '@astryxdesign/core/Badge';
import {Card} from '@astryxdesign/core/Card';
import {EmptyState} from '@astryxdesign/core/EmptyState';
import {Icon} from '@astryxdesign/core/Icon';
import {SegmentedControl, SegmentedControlItem} from '@astryxdesign/core/SegmentedControl';
import {Table, proportional, pixel} from '@astryxdesign/core/Table';
import {Timestamp} from '@astryxdesign/core/Timestamp';
import {Button} from '@astryxdesign/core/Button';
import {ClipboardDocumentCheckIcon} from '@heroicons/react/24/outline';

import {TASK_STATUS, type Task} from '../../data';
import {TaskPanel} from '../../TaskPanel';
import {useStore} from '../../store';

interface Row extends Record<string, unknown> {
  id: string;
  objective: string;
  status: Task['status'];
  steps: string;
  created: string;
}

const FILTERS: Record<string, {label: string; keep: (t: Task) => boolean; empty: string}> = {
  needs: {label: 'Needs you', keep: t => t.status === 'awaiting_confirmation' || t.status === 'waiting',
    empty: 'Nothing is waiting for your approval or a yes.'},
  running: {label: 'Running', keep: t => t.status === 'running', empty: 'No task is running right now.'},
  finished: {label: 'Finished', keep: t => ['completed', 'partially_completed', 'cancelled'].includes(t.status),
    empty: 'Finished tasks appear here for 30 days.'},
  all: {label: 'All', keep: () => true, empty: 'Ask for something with several steps, like "plan my day: …".'},
};

export default function TasksPage() {
  const {tasks, approve, reject, cancel, answerStep, setView, activeTaskId, openTask} = useStore();
  const [filter, setFilter] = useState('all');
  const shown = tasks.filter(FILTERS[filter].keep);
  const selected = shown.find(t => t.id === activeTaskId) ?? shown[0];
  const needYou = tasks.filter(FILTERS.needs.keep).length;

  const rows: Row[] = shown.map(t => ({
    id: t.id,
    objective: t.objective,
    status: t.status,
    steps: `${t.steps.filter(s => s.status === 'succeeded').length} of ${t.steps.length}`,
    created: t.created,
  }));

  return (
    <Layout
      height="fill"
      content={
        <LayoutContent padding={6}>
          <VStack gap={5}>
            <HStack gap={3} vAlign="end" wrap="wrap">
              <StackItem size="fill">
                <VStack gap={1}>
                  <Heading level={1}>Tasks</Heading>
                  <Text type="supporting">
                    Requests with several steps: you see the plan, approve it, and follow each step.{' '}
                    {needYou > 0 ? `${needYou} need you.` : 'Nothing needs you.'}
                  </Text>
                </VStack>
              </StackItem>
              <SegmentedControl label="Show tasks" value={filter} onChange={setFilter} size="sm">
                {Object.entries(FILTERS).map(([key, f]) => (
                  <SegmentedControlItem key={key} value={key} label={f.label} />
                ))}
              </SegmentedControl>
            </HStack>

            {rows.length === 0 ? (
              <Card padding={6}>
                <EmptyState
                  icon={<Icon icon={ClipboardDocumentCheckIcon} size="lg" color="secondary" />}
                  title={`No tasks: ${FILTERS[filter].label.toLowerCase()}`}
                  description={FILTERS[filter].empty}
                  actions={<Button label="Start in chat" variant="secondary" onClick={() => setView('home')} />}
                />
              </Card>
            ) : (
              <Table<Row>
                data={rows}
                density="compact"
                columns={[
                  {
                    key: 'objective',
                    header: 'Task',
                    width: proportional(3, {minWidth: 240}),
                    renderCell: row => (
                      <Button label={`Show ${row.objective}`} variant="ghost" size="sm" onClick={() => openTask(row.id)}>
                        <Text maxLines={1} weight={row.id === selected?.id ? 'semibold' : 'normal'}>
                          {row.objective}
                        </Text>
                      </Button>
                    ),
                  },
                  {
                    key: 'status',
                    header: 'Status',
                    width: pixel(150),
                    renderCell: row => {
                      const s = TASK_STATUS[row.status];
                      return s.badge === 'neutral' ? <Text type="supporting">{s.label}</Text> : <Badge variant={s.badge} label={s.label} />;
                    },
                  },
                  {key: 'steps', header: 'Steps done', width: pixel(110)},
                  {
                    key: 'created',
                    header: 'Started',
                    width: pixel(150),
                    renderCell: row => <Timestamp value={row.created} format="relative" />,
                  },
                ]}
              />
            )}

            {selected != null && (
              <Card padding={5}>
                <TaskPanel
                  task={selected}
                  onApprove={() => approve(selected.id)}
                  onReject={() => reject(selected.id)}
                  onCancel={() => cancel(selected.id)}
                  onAnswerStep={yes => answerStep(selected.id, yes)}
                />
              </Card>
            )}
          </VStack>
        </LayoutContent>
      }
    />
  );
}
