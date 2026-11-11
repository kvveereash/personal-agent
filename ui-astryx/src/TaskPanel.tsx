// The task panel: the permission preview before approval, then each step's state as it runs, and the verification
// read back from the stores. Used beside the chat and in the Tasks view.

import type {CSSProperties} from 'react';
import {VStack, HStack, StackItem} from '@astryxdesign/core/Layout';
import {Text, Heading} from '@astryxdesign/core/Text';
import {Badge} from '@astryxdesign/core/Badge';
import {Banner} from '@astryxdesign/core/Banner';
import {Button} from '@astryxdesign/core/Button';
import {Divider} from '@astryxdesign/core/Divider';
import {Icon} from '@astryxdesign/core/Icon';
import {List, ListItem} from '@astryxdesign/core/List';
import {ProgressBar} from '@astryxdesign/core/ProgressBar';
import {Section} from '@astryxdesign/core/Section';
import {StatusDot} from '@astryxdesign/core/StatusDot';
import {
  CheckCircleIcon,
  XCircleIcon,
  ComputerDesktopIcon,
  GlobeAltIcon,
  ShieldCheckIcon,
} from '@heroicons/react/24/outline';

import {STEP_STATUS, TASK_STATUS, type Task, type TaskStep} from './data';

function StepDetail({step}: {step: TaskStep}) {
  const web = !step.leaves.startsWith('none');
  return (
    <VStack gap={0.5}>
      <HStack gap={1} vAlign="center">
        <Icon icon={web ? GlobeAltIcon : ComputerDesktopIcon} size="sm" color="secondary" />
        <Text type="supporting">
          {step.uses} · changes {step.changes} · {web ? `sends ${step.leaves}` : 'stays on this computer'}
        </Text>
      </HStack>
      <Text type="supporting">
        {step.confirmation}
        {step.after ? ` · after ${step.after}` : ''}
      </Text>
      {step.result != null && (
        <Text type="supporting" color="primary">
          {step.result}
        </Text>
      )}
    </VStack>
  );
}

export function TaskPanel({
  task,
  onApprove,
  onReject,
  onCancel,
  onAnswerStep,
  style,
}: {
  task: Task;
  onApprove?: () => void;
  onReject?: () => void;
  onCancel?: () => void;
  onAnswerStep?: (yes: boolean) => void;
  // the scroll style of the frame that holds the panel (the ai-chat template's artifact scroll)
  style?: CSSProperties;
}) {
  const status = TASK_STATUS[task.status];
  const asking = task.steps.find(s => s.status === 'awaiting_confirmation');
  const changes = task.steps.filter(s => s.changes !== 'nothing').length;
  const done = task.steps.filter(s => s.status === 'succeeded').length;
  const isOpen = task.status === 'running' || task.status === 'waiting';

  return (
    <Section variant="transparent" style={style}>
      <VStack gap={4}>
        <VStack gap={1}>
          <HStack gap={2} vAlign="center">
            <Text type="supporting">{task.template}</Text>
            {status.badge === 'neutral' ? (
              <Text type="supporting">· {status.label}</Text>
            ) : (
              <Badge variant={status.badge} label={status.label} />
            )}
          </HStack>
          <Heading level={3}>{task.objective}</Heading>
          <Text type="supporting">
            {task.steps.length} steps · {changes} change your data · {task.tokensUsed.toLocaleString()} of{' '}
            {task.tokenCeiling.toLocaleString()} tokens used
            {task.outcome ? ` · ${task.outcome}` : ''}
          </Text>
        </VStack>

        {task.status !== 'awaiting_confirmation' && (
          <ProgressBar
            label="Steps done"
            value={done}
            max={task.steps.length}
            hasValueLabel
            formatValueLabel={(v, max) => `${v} of ${max} steps`}
            variant={task.status === 'completed' ? 'success' : task.status === 'partially_completed' ? 'warning' : task.status === 'cancelled' ? 'neutral' : 'accent'}
          />
        )}

        {task.status === 'awaiting_confirmation' && (
          <Banner
            status="info"
            icon={<Icon icon={ShieldCheckIcon} size="md" />}
            title="Nothing has run yet"
            description="Approve this exact plan to run it. If the plan changes, you are asked again. Approval lapses after 15 minutes."
          />
        )}
        {asking != null && (
          <Banner
            status="warning"
            title={`${asking.name}: it asks you first`}
            description="This step changes your data, so it waits for its own yes even though the task is approved."
            endContent={
              <HStack gap={2}>
                <Button label="No" variant="secondary" size="sm" onClick={() => onAnswerStep?.(false)} />
                <Button label="Yes, go ahead" variant="primary" size="sm" onClick={() => onAnswerStep?.(true)} />
              </HStack>
            }
          />
        )}

        <List header={<Text type="label" weight="semibold">Steps, in order</Text>} hasDividers edge="flush">
          {task.steps.map(step => (
            <ListItem
              key={step.id}
              align="start"
              startContent={
                <StatusDot
                  variant={STEP_STATUS[step.status].dot}
                  label={STEP_STATUS[step.status].label}
                  isPulsing={step.status === 'running'}
                />
              }
              label={step.name}
              description={<StepDetail step={step} />}
              endContent={<Text type="supporting">{STEP_STATUS[step.status].label}</Text>}
            />
          ))}
        </List>

        {task.checks.length > 0 && (
          <>
            <Divider />
            <List
              header={
                <HStack gap={2} vAlign="center">
                  <Text type="label" weight="semibold">
                    Verification, read back from your stores
                  </Text>
                  {task.verification !== 'verified' && <Badge variant="warning" label="Not all checked" />}
                </HStack>
              }
              edge="flush"
              density="compact">
              {task.checks.map(check => (
                <ListItem
                  key={check.name}
                  startContent={
                    <Icon icon={check.passed ? CheckCircleIcon : XCircleIcon} size="sm" color={check.passed ? 'success' : 'error'} />
                  }
                  label={check.name}
                  description={check.detail}
                />
              ))}
            </List>
          </>
        )}

        {task.status === 'awaiting_confirmation' && (
          <HStack gap={2} vAlign="center">
            <StackItem size="fill">
              <Text type="supporting">You can also type "approve", "reject" or what to change.</Text>
            </StackItem>
            <Button label="Reject" variant="secondary" onClick={onReject} />
            <Button label="Approve" variant="primary" onClick={onApprove} />
          </HStack>
        )}
        {isOpen && (
          <HStack gap={2} vAlign="center">
            <StackItem size="fill">
              <Text type="supporting">Cancelling keeps the steps that already finished.</Text>
            </StackItem>
            <Button label="Cancel task" variant="destructive" onClick={onCancel} />
          </HStack>
        )}
      </VStack>
    </Section>
  );
}
