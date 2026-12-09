// What a visitor to the public demo can try, shown to guest accounts only: example messages in the empty chat, a row of
// shortcuts above the message box, and what to expect while the model is answering (and where it runs). Every example and
// shortcut is an ordinary message: it goes through the same limits as typing it. The to-do, note and memory ones are
// carried out by the app itself (everyday_commands.py), with no model.

import {useEffect, useState} from 'react';
import {Button} from '@astryxdesign/core/Button';
import {HStack, VStack} from '@astryxdesign/core/Layout';
import {Spinner} from '@astryxdesign/core/Spinner';
import {Text} from '@astryxdesign/core/Text';
import {useMe} from '../auth';

const EXAMPLES = [
  'Add buy stamps to my to-do list',
  "What's on my list?",
  'Tick off water the office plants',
  'Make a note that bins go out on Friday',
  'Remember that I like window seats',
  'Give me one tip for staying focused',
];

/** A shortcut either sends its message or puts its opening words in the box for the visitor to finish. */
const SHORTCUTS: {label: string; send?: string; draft?: string}[] = [
  {label: 'My to-dos', send: 'Show my to-dos'},
  {label: 'My notes', send: 'List my notes'},
  {label: 'My memories', send: 'Show my memories'},
  {label: 'Add to-do', draft: 'Add to my list: '},
  {label: 'Add note', draft: 'Make a note that '},
  {label: 'Remember', draft: 'Remember that '},
];

export function Examples({onSend, isDisabled}: {onSend: (text: string) => void; isDisabled: boolean}) {
  const local = useMe().local_model; // the words must say where a message really goes
  return (
    <VStack gap={2} hAlign="center" width="100%">
      {EXAMPLES.map(text => (
        <Button key={text} label={text} variant="secondary" size="sm" isDisabled={isDisabled}
          onClick={() => onSend(text)} />
      ))}
      <Text type="supporting" color="secondary">
        To-do, note and memory requests are carried out at once.{' '}
        {local
          ? "Other questions go to a small model on the demo's own computer and can take a minute or more."
          : 'Other questions are sent to a model on Groq in the cloud.'}
      </Text>
    </VStack>
  );
}

export function Shortcuts({onSend, onDraft, isDisabled}: {
  onSend: (text: string) => void;
  onDraft: (text: string) => void;
  isDisabled: boolean;
}) {
  return (
    <HStack gap={1} wrap="wrap" role="group" aria-label="Shortcuts">
      {SHORTCUTS.map(({label, send, draft}) => (
        <Button key={label} label={label} variant="ghost" size="sm" isDisabled={isDisabled}
          onClick={() => (send ? onSend(send) : onDraft(draft ?? ''))} />
      ))}
    </HStack>
  );
}

const SLOW_AFTER_S = 5;
const STARTING_AFTER_S = 15;

/** The working line of a reply being written: the engine's own stage, how long so far and, once it is clearly the
 * model that is working, what to expect. */
export function Waiting({stage, since}: {stage: string; since: number}) {
  const local = useMe().local_model;
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, []);
  const seconds = Math.max(0, Math.floor((now - since) / 1000));
  return (
    <VStack gap={0.5}>
      <HStack gap={2} vAlign="center">
        <Spinner size="sm" aria-label="Answering" />
        <Text type="supporting" color="secondary">{stage}</Text>
        {seconds > 0 && <Text type="supporting" color="secondary" aria-hidden="true">{seconds} s</Text>}
      </HStack>
      {seconds >= SLOW_AFTER_S && (
        <Text type="supporting" color="secondary">
          {local
            ? "The small model on the demo's own computer is working on it, often for 20 to 60 seconds."
            : 'The model on Groq is still working on it.'}{' '}
          Nothing is shown until the reply has been checked.
        </Text>
      )}
      {!local && seconds >= STARTING_AFTER_S && (
        <Text type="supporting" color="secondary">
          This demo runs on a free server that sleeps when nobody is using it. If it was asleep it is still starting up,
          and the first reply can take a minute or two. Later replies are quick.
        </Text>
      )}
    </VStack>
  );
}
