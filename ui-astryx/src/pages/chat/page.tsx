// Copyright (c) Meta Platforms, Inc. and affiliates.
// Scaffolded from the Astryx `ai-chat` page template; frame, gap and padding kept, content replaced with Personal
// Agent's chat. The template's artifact panel holds the task panel: a multi-step task's preview and its run.

'use client';

import {useRef, useState, type CSSProperties} from 'react';

import {HStack, VStack, StackItem, Layout, LayoutContent} from '@astryxdesign/core/Layout';
import {Text} from '@astryxdesign/core/Text';
import {
  ChatComposer,
  ChatComposerInput,
  ChatLayout,
  ChatMessage,
  ChatMessageBubble,
  ChatMessageList,
  ChatMessageMetadata,
  ChatSystemMessage,
  ChatToolCalls,
} from '@astryxdesign/core/Chat';
import {Avatar} from '@astryxdesign/core/Avatar';
import {Spinner} from '@astryxdesign/core/Spinner';
import {Card} from '@astryxdesign/core/Card';
import {ClickableCard} from '@astryxdesign/core/ClickableCard';
import {EmptyState} from '@astryxdesign/core/EmptyState';
import {Markdown} from '@astryxdesign/core/Markdown';
import {Timestamp} from '@astryxdesign/core/Timestamp';
import {Token} from '@astryxdesign/core/Token';
import {Button} from '@astryxdesign/core/Button';
import {Icon} from '@astryxdesign/core/Icon';
import {Dialog, DialogHeader} from '@astryxdesign/core/Dialog';
import {Toolbar} from '@astryxdesign/core/Toolbar';
import {useResizable, ResizeHandle} from '@astryxdesign/core/Resizable';

import {
  ClipboardDocumentCheckIcon,
  XMarkIcon,
  ChevronRightIcon,
  ComputerDesktopIcon,
  CloudIcon,
  BookmarkIcon,
  DocumentTextIcon,
  ChatBubbleLeftRightIcon,
} from '@heroicons/react/24/outline';

import {MODEL, TASK_STATUS, type Task} from '../../data';
import {TaskPanel} from '../../TaskPanel';
import {ModeMenu} from '../../ModeMenu';
import {CLOUD, useStore, type Message} from '../../store';

// Below this width the split-pane collapses to a single chat column. Shared by
// the CSS container query and the JS check in onOpenTask so they can't drift.
const MOBILE_MAX_WIDTH = 767;

// The template filled the viewport (100dvh); inside the app shell it fills the shell's content area instead, so the
// shell's phone header does not push the composer off the screen.
const root: CSSProperties = {
  height: '100%',
  width: '100%',
  containerType: 'inline-size',
  containerName: 'artifact',
};
const chatColumn: CSSProperties = {
  flex: 1,
  width: '100%',
  minWidth: 0,
  height: '100%',
};
const chatLayout: CSSProperties = {
  flex: 1,
  minHeight: 0,
};
const artifactScroll: CSSProperties = {
  flex: 1,
  overflowY: 'auto',
};

const artifactPanelWidthVar = (size: number | string): CSSProperties =>
  ({
    '--artifact-panel-width': typeof size === 'number' ? `${size}px` : size,
  }) as CSSProperties;

const AI_CHAT_CSS = `
.ai-chat-resize-handle {
  display: flex;
}
.ai-chat-artifact-panel {
  overflow: hidden;
  display: flex;
  flex-direction: column;
  width: var(--artifact-panel-width);
  flex-shrink: 0;
}
@container artifact (max-width: ${MOBILE_MAX_WIDTH}px) {
  .ai-chat-resize-handle {
    display: none;
  }
  .ai-chat-artifact-panel {
    display: none;
    width: 100%;
    flex-shrink: 1;
  }
}
`;

const STATUS: Record<string, string | undefined> = {
  cloud: `Cloud: only this message goes to ${CLOUD.name}, after you approve it. No memories, notes or to-dos are sent.`,
  backup: 'Backup: only this message goes to the backup model, after you approve it. Then it is Local again.',
};

type Assistant = Extract<Message, {kind: 'assistant'}>;

// How a reply was made, under each answer: the route, the model, the time. A change of model is never silent.
function Chips({m}: {m: Assistant}) {
  const byCode = m.route === 'Handled by code';
  const icon = byCode ? BookmarkIcon : m.remote ? CloudIcon : ComputerDesktopIcon;
  return (
    <HStack gap={1} wrap="wrap">
      <Token size="sm" color={m.remote ? 'orange' : 'default'} label={m.route} icon={<Icon icon={icon} size="xsm" />} />
      {m.model != null && <Token size="sm" color="gray" label={m.model} />}
      {m.seconds != null && <Token size="sm" color="gray" label={m.seconds} />}
      {byCode && <Token size="sm" color="gray" label="no model call" />}
    </HStack>
  );
}

// In-message card that opens the task panel.
function TaskCard({task, onOpen, isOpen}: {task: Task; onOpen: () => void; isOpen: boolean}) {
  const status = TASK_STATUS[task.status];
  const done = task.steps.filter(s => s.status === 'succeeded').length;
  return (
    <ClickableCard
      label={`Open the task: ${task.objective}`}
      onClick={onOpen}
      variant={isOpen ? 'default' : 'muted'}
      padding={3}
      maxWidth={420}>
      <HStack gap={3} vAlign="center" width="100%">
        <Icon icon={ClipboardDocumentCheckIcon} size="md" color="secondary" />
        <StackItem size="fill">
          <VStack gap={0}>
            <Text type="label" weight="semibold" maxLines={1}>
              {task.objective}
            </Text>
            <Text type="supporting" color="secondary">
              {done} of {task.steps.length} steps · {status.label}
            </Text>
          </VStack>
        </StackItem>
        <Icon icon={ChevronRightIcon} size="sm" color="secondary" />
      </HStack>
    </ClickableCard>
  );
}

function PanelTitle({task}: {task: Task}) {
  const preview = task.status === 'awaiting_confirmation';
  return (
    <HStack gap={3} vAlign="center">
      <Icon icon={ClipboardDocumentCheckIcon} size="sm" color="secondary" />
      <VStack gap={0}>
        <Text type="label" weight="semibold">
          {preview ? 'Task preview' : 'Task'}
        </Text>
        <Text type="supporting" color="secondary">
          {preview ? 'What it would do, before anything runs' : 'Each step as it runs, then checked'}
        </Text>
      </VStack>
    </HStack>
  );
}

function AssistantMessage({m, onOpenTask, openId}: {m: Assistant; onOpenTask: (id: string) => void; openId: string | null}) {
  const {tasks} = useStore();
  const task = m.taskId != null ? tasks.find(t => t.id === m.taskId) : undefined;
  return (
    <ChatMessage sender="assistant" avatar={<Avatar name="Personal Agent" size="md" />}>
      {m.calls != null && <ChatToolCalls calls={m.calls} defaultIsExpanded={m.isThinking} />}
      {m.isThinking ? (
        <HStack gap={2} vAlign="center">
          <Spinner size="sm" aria-label="Answering" />
          <Text type="supporting">
            {m.remote ? `Waiting for ${m.model}…` : `Thinking with the local model (${MODEL.name})…`}
          </Text>
        </HStack>
      ) : (
        <ChatMessageBubble variant="ghost">
          <Markdown density="compact">{m.text}</Markdown>
        </ChatMessageBubble>
      )}
      {m.source != null && (
        <ChatMessageBubble variant="ghost" width="100%">
          <Card variant="muted" padding={3} maxWidth={420}>
            <HStack gap={3} vAlign="center">
              <Icon icon={DocumentTextIcon} size="md" color="secondary" />
              <VStack gap={0}>
                <Text type="label" weight="semibold">
                  {m.source.title}
                </Text>
                <Text type="supporting">{m.source.detail}</Text>
              </VStack>
            </HStack>
          </Card>
        </ChatMessageBubble>
      )}
      {task != null && (
        <ChatMessageBubble variant="ghost" width="100%">
          <TaskCard task={task} onOpen={() => onOpenTask(task.id)} isOpen={openId === task.id} />
        </ChatMessageBubble>
      )}
      {!m.isThinking && <ChatMessageMetadata timestamp={<Timestamp value={m.at} format="time" />} footer={<Chips m={m} />} />}
    </ChatMessage>
  );
}

export default function ChatPage() {
  const {messages, tasks, mode, busy, activeTaskId, openTask, send, stop, approve, reject, cancel, answerStep} = useStore();
  const [isTaskDialogOpen, setIsTaskDialogOpen] = useState(false);
  const rootRef = useRef<HTMLElement>(null);
  const panelResize = useResizable({
    defaultSize: 520,
    minSize: 420,
    maxSize: 760,
    autoSaveId: 'pa-task-panel',
  });
  const task = activeTaskId != null ? tasks.find(t => t.id === activeTaskId) : undefined;
  const firstUser = messages.find(m => m.kind === 'user');

  const onOpenTask = (id: string) => {
    openTask(id);
    const width = rootRef.current?.offsetWidth ?? Infinity;
    if (width <= MOBILE_MAX_WIDTH) {
      setIsTaskDialogOpen(true);
    }
  };

  const panel = task != null && (
    <TaskPanel
      task={task}
      onApprove={() => approve(task.id)}
      onReject={() => reject(task.id)}
      onCancel={() => cancel(task.id)}
      onAnswerStep={yes => answerStep(task.id, yes)}
      style={artifactScroll}
    />
  );

  return (
    <VStack ref={rootRef} style={root}>
      <style>{AI_CHAT_CSS}</style>
      <Layout
        height="fill"
        content={
          <LayoutContent padding={0}>
            <HStack height="100%">
              {/* Chat column: flexes to fill the space the task panel leaves */}
              <VStack style={chatColumn}>
                <Toolbar
                  label="Chat"
                  dividers={['bottom']}
                  startContent={
                    <Text type="label" weight="semibold" maxLines={1}>
                      {messages[0]?.id === 'm1' ? 'Plan my afternoon' : firstUser?.kind === 'user' ? firstUser.text : 'New chat'}
                    </Text>
                  }
                  endContent={
                    <Token
                      label={mode === 'local' ? `Local · ${MODEL.name}` : `Next message: ${mode === 'cloud' ? CLOUD.name : 'Backup'}`}
                      color={mode === 'local' ? 'green' : 'orange'}
                      icon={<Icon icon={mode === 'local' ? ComputerDesktopIcon : CloudIcon} size="xsm" />}
                    />
                  }
                />
                <ChatLayout
                  density="spacious"
                  style={chatLayout}
                  composer={
                    <ChatComposer
                      onSubmit={value => send(value)}
                      isDisabled={busy}
                      isStopShown={busy}
                      onStop={stop}
                      placeholder={mode === 'local' ? 'Message Personal Agent' : 'One message for the cloud model'}
                      input={<ChatComposerInput />}
                      status={STATUS[mode] != null ? {type: 'warning', message: STATUS[mode]} : undefined}
                      statusPosition="top"
                      headerContext={
                        <Text type="supporting">
                          {mode === 'local' ? `Stays on this computer · ${MODEL.where}` : 'Asks you before sending'}
                        </Text>
                      }
                      footerActions={<ModeMenu />}
                    />
                  }>
                  {messages.length === 0 ? (
                    <EmptyState
                      icon={<Icon icon={ChatBubbleLeftRightIcon} size="lg" color="secondary" />}
                      title="A new chat"
                      description="Ask, plan, research or remember. Your memories, notes and to-dos are still here."
                    />
                  ) : (
                    <ChatMessageList>
                      <ChatSystemMessage variant="divider">Today</ChatSystemMessage>
                      {messages.map(m =>
                        m.kind === 'system' ? (
                          <ChatSystemMessage key={m.id}>{m.text}</ChatSystemMessage>
                        ) : m.kind === 'user' ? (
                          <ChatMessage key={m.id} sender="user">
                            <ChatMessageBubble
                              metadata={
                                <ChatMessageMetadata
                                  timestamp={<Timestamp value={m.at} format="time" />}
                                  footer={
                                    m.via != null ? (
                                      <Token
                                        size="sm"
                                        color="orange"
                                        label={`Sent to ${m.via === 'cloud' ? CLOUD.name : 'the backup model'} with your approval`}
                                      />
                                    ) : undefined
                                  }
                                />
                              }>
                              {m.text}
                            </ChatMessageBubble>
                          </ChatMessage>
                        ) : (
                          <AssistantMessage key={m.id} m={m} onOpenTask={onOpenTask} openId={activeTaskId} />
                        ),
                      )}
                    </ChatMessageList>
                  )}
                </ChatLayout>
              </VStack>

              {/* Desktop split-pane: resize handle + task panel */}
              {task != null && (
                <>
                  <ResizeHandle
                    direction="horizontal"
                    resizable={panelResize.props}
                    isReversed
                    pillPlacement="start"
                    hasDivider
                    label="Resize task panel"
                    className="ai-chat-resize-handle"
                  />
                  <Card
                    variant="transparent"
                    height="100%"
                    className="ai-chat-artifact-panel"
                    style={artifactPanelWidthVar(panelResize.size)}>
                    <Toolbar
                      label="Task actions"
                      dividers={['bottom']}
                      startContent={<PanelTitle task={task} />}
                      endContent={
                        <Button
                          label="Close task panel"
                          variant="ghost"
                          size="sm"
                          icon={<Icon icon={XMarkIcon} size="sm" />}
                          isIconOnly
                          onClick={() => openTask(null)}
                        />
                      }
                    />
                    {panel}
                  </Card>
                </>
              )}
            </HStack>
          </LayoutContent>
        }
      />
      {/* Mobile task view: full-screen Dialog */}
      <Dialog isOpen={isTaskDialogOpen && task != null} onOpenChange={setIsTaskDialogOpen} purpose="info" variant="fullscreen">
        <Layout
          header={
            <DialogHeader
              title={task?.status === 'awaiting_confirmation' ? 'Task preview' : 'Task'}
              subtitle={task?.objective}
              hasDivider
              onOpenChange={setIsTaskDialogOpen}
            />
          }
          content={<LayoutContent padding={0}>{panel}</LayoutContent>}
        />
      </Dialog>
    </VStack>
  );
}
