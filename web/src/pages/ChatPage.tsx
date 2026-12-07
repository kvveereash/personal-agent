// Scaffolded from the Astryx `ai-chat` page template (by way of the ui-astryx prototype): its toolbar, message list and
// composer frame kept; the artifact panel left out (tasks have their own page). Content is the W4 chat: the reply
// streams in as SSE deltas, the engine's status shows while it works, a question it asks gets Yes and No, and the
// final "done" text replaces whatever was streamed. Earlier chats (from the sidebar) open read-only.

import {useRef, useState} from 'react';
import {HStack, VStack, Layout, LayoutContent} from '@astryxdesign/core/Layout';
import {Text} from '@astryxdesign/core/Text';
import {
  ChatComposer,
  ChatComposerInput,
  type ChatComposerInputHandle,
  ChatLayout,
  ChatMessage,
  ChatMessageBubble,
  ChatMessageList,
  ChatMessageMetadata,
  ChatSystemMessage,
} from '@astryxdesign/core/Chat';
import {Avatar} from '@astryxdesign/core/Avatar';
import {Banner} from '@astryxdesign/core/Banner';
import {Button} from '@astryxdesign/core/Button';
import {EmptyState} from '@astryxdesign/core/EmptyState';
import {Icon} from '@astryxdesign/core/Icon';
import {Link} from '@astryxdesign/core/Link';
import {Markdown} from '@astryxdesign/core/Markdown';
import {Spinner} from '@astryxdesign/core/Spinner';
import {Token} from '@astryxdesign/core/Token';
import {Toolbar} from '@astryxdesign/core/Toolbar';
import {ChatBubbleLeftRightIcon, CloudIcon, CodeBracketIcon, ComputerDesktopIcon} from '@heroicons/react/24/outline';

import type {HistoryMessage, Reply} from '../api/types';
import {useMe} from '../auth';
import {chatTitle, useChat, type Turn} from '../chat/ChatProvider';
import {Examples, Shortcuts, Waiting} from '../chat/guest';
import {useRouter} from '../router';

const root = {height: '100%', width: '100%'} as const;
const chatLayout = {flex: 1, minHeight: 0} as const;

/** How a reply was made: a code route needs no model call; a model reply names the model. Never hidden. */
function ReplyChips({reply}: {reply: Reply}) {
  const byCode = !reply.model;
  const modelIcon = useMe().local_model ? ComputerDesktopIcon : CloudIcon;
  return (
    <HStack gap={1} wrap="wrap">
      <Token size="sm" color={byCode ? 'default' : 'blue'} label={byCode ? 'Handled by code' : reply.route}
        icon={<Icon icon={byCode ? CodeBracketIcon : modelIcon} size="xsm" />} />
      {reply.model && <Token size="sm" color="gray" label={reply.model} />}
      <Token size="sm" color="gray" label={`${reply.seconds.toFixed(1)} s`} />
    </HStack>
  );
}

function AssistantTurn({turn, question, onAnswer, onAgain}: {
  turn: Extract<Turn, {role: 'assistant'}>;
  question: string | null;
  onAnswer: (yes: boolean) => void;
  onAgain?: () => void; // a demo account: put the refused message back in the box, to send when the person likes
}) {
  const working = turn.status === 'streaming' || turn.status === 'recovering';
  const reply = turn.reply;
  const guest = useMe().guest === true;
  const stage = turn.status === 'recovering'
    ? 'The connection dropped. The reply is still being finished and saved; waiting for it…'
    : turn.stage ?? 'Sending…';
  const again = onAgain && <Button label="Edit and send again" variant="secondary" size="sm" onClick={onAgain} />;
  return (
    <ChatMessage sender="assistant" avatar={<Avatar name="Personal Agent" size="md" />}>
      {turn.text ? (
        <ChatMessageBubble variant="ghost">
          <Markdown density="compact" isStreaming={working}>{turn.text}</Markdown>
        </ChatMessageBubble>
      ) : null}
      {working && (
        <ChatMessageBubble variant="ghost">
          {guest && !question ? (
            <Waiting stage={stage} since={turn.since} />
          ) : (
            <HStack gap={2} vAlign="center">
              <Spinner size="sm" aria-label="Answering" />
              <Text type="supporting" color="secondary">{stage}</Text>
            </HStack>
          )}
        </ChatMessageBubble>
      )}
      {working && question && (
        <ChatMessageBubble variant="ghost" width="100%">
          <Banner
            status="warning"
            title="Personal Agent is asking you first"
            description={question}
            endContent={
              <HStack gap={2}>
                <Button label="No" variant="secondary" size="sm" onClick={() => onAnswer(false)} />
                <Button label="Yes, go ahead" variant="primary" size="sm" onClick={() => onAnswer(true)} />
              </HStack>
            }
          />
        </ChatMessageBubble>
      )}
      {turn.status === 'error' && turn.error && (
        <ChatMessageBubble variant="ghost" width="100%">
          <Banner status="error" title={turn.error} endContent={again} />
        </ChatMessageBubble>
      )}
      {reply && reply.kind === 'error' && (
        <ChatMessageBubble variant="ghost" width="100%">
          <Banner status="warning" title={guest ? "This message wasn't answered" :
            "This message wasn't answered by the model"} description={guest ? 'The reply above explains why.' :
            'The reply above explains why. Nothing was sent twice, and no other model was used.'} endContent={again} />
        </ChatMessageBubble>
      )}
      {reply && reply.sources.length > 0 && (
        <ChatMessageBubble variant="ghost" width="100%">
          <VStack gap={1}>
            <Text type="label" weight="semibold">Sources read</Text>
            {reply.sources.map(source => (
              <Link key={source.url} href={source.url} isExternalLink isStandalone>
                {source.title || source.url}
              </Link>
            ))}
          </VStack>
        </ChatMessageBubble>
      )}
      {reply && reply.notes.length > 0 && (
        <ChatMessageBubble variant="ghost" width="100%">
          <VStack gap={0.5}>
            {reply.notes.map(note => (
              <Text key={note} type="supporting" color="secondary">{note}</Text>
            ))}
          </VStack>
        </ChatMessageBubble>
      )}
      {reply && <ChatMessageMetadata footer={<ReplyChips reply={reply} />} />}
    </ChatMessage>
  );
}

function Transcript({turns, question, onAnswer, onAgain}: {
  turns: Turn[];
  question: string | null;
  onAnswer: (yes: boolean) => void;
  onAgain?: (text: string) => void;
}) {
  return (
    <ChatMessageList>
      {turns.map((turn, i) => {
        if (turn.role === 'user') {
          return (
            <ChatMessage key={turn.id} sender="user">
              <ChatMessageBubble>{turn.text}</ChatMessageBubble>
            </ChatMessage>
          );
        }
        const asked = turns[i - 1];
        return (
          <AssistantTurn key={turn.id} turn={turn} question={question} onAnswer={onAnswer}
            onAgain={onAgain && asked?.role === 'user' ? () => onAgain(asked.text) : undefined} />
        );
      })}
    </ChatMessageList>
  );
}

function SavedChat({chat}: {chat: HistoryMessage[]}) {
  return (
    <ChatMessageList>
      <ChatSystemMessage variant="divider">Saved chat · read only</ChatSystemMessage>
      {chat.map((message, i) =>
        message.role === 'user' ? (
          <ChatMessage key={i} sender="user">
            <ChatMessageBubble>{message.text}</ChatMessageBubble>
          </ChatMessage>
        ) : (
          <ChatMessage key={i} sender="assistant" avatar={<Avatar name="Personal Agent" size="md" />}>
            <ChatMessageBubble variant="ghost">
              <Markdown density="compact">{message.text}</Markdown>
            </ChatMessageBubble>
          </ChatMessage>
        ),
      )}
    </ChatMessageList>
  );
}

export default function ChatPage({historyIndex}: {historyIndex: number | null}) {
  const {turns, busy, question, messagesLeft, messagesLimit, history, notice, send, answer} = useChat();
  const me = useMe();
  const where = me.local_model ? "Ollama on the demo's own computer" : 'Groq in the cloud';
  const guest = me.guest === true;
  const [draft, setDraft] = useState('');
  const input = useRef<ChatComposerInputHandle>(null);
  const {navigate} = useRouter();
  const put = (text: string) => {
    setDraft(text);
    input.current?.focus();
  };
  const saved = historyIndex != null ? history[historyIndex] : undefined;
  const viewingSaved = historyIndex != null;
  const title = viewingSaved ? (saved ? chatTitle(saved) : 'Saved chat') : 'Chat';
  const quota = messagesLeft != null && messagesLimit != null ? `${messagesLeft} of ${messagesLimit} messages left` : null;

  return (
    <VStack style={root}>
      <Layout
        height="fill"
        content={
          <LayoutContent padding={0}>
            <VStack height="100%">
              <Toolbar
                label="Chat"
                dividers={['bottom']}
                startContent={<Text type="label" weight="semibold" maxLines={1}>{title}</Text>}
                endContent={
                  viewingSaved ? (
                    <Button label="Back to the current chat" variant="secondary" size="sm"
                      onClick={() => navigate({page: 'chat'})} />
                  ) : quota ? (
                    <Text type="supporting" color="secondary">{quota}</Text>
                  ) : undefined
                }
              />
              <ChatLayout
                density="spacious"
                style={chatLayout}
                composer={
                  viewingSaved ? undefined : (
                    <ChatComposer
                      onSubmit={value => void send(value)}
                      isDisabled={busy}
                      placeholder="Message Personal Agent"
                      headerContext={<Text type="supporting">{where} · one model, no fallback</Text>}
                      status={notice ? {type: 'warning', message: notice} : undefined}
                      {...(guest ? {value: draft, onChange: setDraft,
                        input: <ChatComposerInput handleRef={input} />,
                        // inside the composer's own frame, so they never lie over the messages
                        footerActions: turns.length > 0
                          ? <Shortcuts onSend={text => void send(text)} onDraft={put} isDisabled={busy} />
                          : undefined} : {})}
                    />
                  )
                }>
                {viewingSaved ? (
                  saved ? (
                    <SavedChat chat={saved} />
                  ) : (
                    <EmptyState icon={<Icon icon={ChatBubbleLeftRightIcon} size="lg" color="secondary" />}
                      title="That chat isn't here" description="It may have been deleted. Pick another from the list." />
                  )
                ) : turns.length === 0 ? (
                  guest ? (
                    <EmptyState
                      icon={<Icon icon={ChatBubbleLeftRightIcon} size="lg" color="secondary" />}
                      title="Try the demo"
                      description="You have your own made-up to-dos and notes. Pick an example, or type your own message."
                      actions={<Examples onSend={text => void send(text)} isDisabled={busy} />}
                    />
                  ) : (
                    <EmptyState
                      icon={<Icon icon={ChatBubbleLeftRightIcon} size="lg" color="secondary" />}
                      title="A new chat"
                      description={'Ask, plan or remember. Try "help", "add a to-do called water the plants" or '
                        + '"remember that I like green tea". Your earlier chats are in the sidebar.'}
                    />
                  )
                ) : (
                  <Transcript turns={turns} question={question} onAnswer={yes => void answer(yes)}
                    onAgain={guest && !busy ? put : undefined} />
                )}
              </ChatLayout>
            </VStack>
          </LayoutContent>
        }
      />
    </VStack>
  );
}
