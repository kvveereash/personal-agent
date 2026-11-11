// The privacy gateway's question, before one message leaves this computer: exactly what is sent, to whom, and what
// is never sent. Nothing goes until the person says yes; "Answer on this computer" keeps it local.

import {VStack, HStack} from '@astryxdesign/core/Layout';
import {Text} from '@astryxdesign/core/Text';
import {Button} from '@astryxdesign/core/Button';
import {Card} from '@astryxdesign/core/Card';
import {Dialog, DialogHeader} from '@astryxdesign/core/Dialog';
import {Icon} from '@astryxdesign/core/Icon';
import {List, ListItem} from '@astryxdesign/core/List';
import {CheckIcon, NoSymbolIcon} from '@heroicons/react/24/outline';

import {BACKUP, CLOUD, useStore} from './store';

export function CloudApproval() {
  const {pendingCloud, confirmCloud} = useStore();
  const target = pendingCloud?.mode === 'backup' ? BACKUP : CLOUD;
  return (
    <Dialog isOpen={pendingCloud != null} onOpenChange={open => !open && confirmCloud(false)} purpose="form" width={520} padding={5}>
      <VStack gap={4}>
        <DialogHeader
          title={`Send this one message to ${target.name}?`}
          subtitle={`${target.model} · answered off this computer`}
          onOpenChange={open => !open && confirmCloud(false)}
        />
        <Card variant="muted" padding={3}>
          <VStack gap={1}>
            <Text type="supporting">Exactly what is sent</Text>
            <Text type="body">{pendingCloud?.text}</Text>
          </VStack>
        </Card>
        <List edge="flush" density="compact">
          <ListItem startContent={<Icon icon={CheckIcon} size="sm" color="success" />} label="Only the text above" />
          <ListItem
            startContent={<Icon icon={NoSymbolIcon} size="sm" color="secondary" />}
            label="Never sent: your memories, notes, to-dos, tasks or earlier messages"
          />
          <ListItem
            startContent={<Icon icon={NoSymbolIcon} size="sm" color="secondary" />}
            label="No tools: it can't add, save or delete anything"
          />
        </List>
        <HStack gap={2} hAlign="end">
          <Button label="Answer on this computer" variant="secondary" onClick={() => confirmCloud(false)} />
          <Button label={`Send to ${target.name}`} variant="primary" onClick={() => confirmCloud(true)} />
        </HStack>
      </VStack>
    </Dialog>
  );
}
