// Where the next message is answered: on this computer (always the default), or, for one message the person then
// approves, the cloud or the backup model. After that one message it is Local again.

import {DropdownMenu} from '@astryxdesign/core/DropdownMenu';
import {Icon} from '@astryxdesign/core/Icon';
import {CloudIcon, ComputerDesktopIcon, LifebuoyIcon} from '@heroicons/react/24/outline';

import {BACKUP, CLOUD, useStore, type Mode} from './store';

export const MODE_LABEL: Record<Mode, string> = {
  local: 'Local (private)',
  cloud: `Cloud · ${CLOUD.name}`,
  backup: 'Backup',
};

const MODE_ICON = {local: ComputerDesktopIcon, cloud: CloudIcon, backup: LifebuoyIcon};

export function ModeMenu() {
  const {mode, setMode} = useStore();
  return (
    <DropdownMenu
      button={{
        label: MODE_LABEL[mode],
        variant: 'ghost',
        size: 'sm',
        icon: <Icon icon={MODE_ICON[mode]} size="sm" />,
      }}
      menuWidth={300}
      items={[
        {label: 'Local (private)', description: 'On this computer; nothing leaves it', icon: ComputerDesktopIcon,
          onClick: () => setMode('local')},
        {type: 'divider'},
        {label: `Cloud, one message · ${CLOUD.name}`, description: `${CLOUD.model}; asks you before sending`,
          icon: CloudIcon, onClick: () => setMode('cloud')},
        {label: 'Backup, one message', description: `${BACKUP.model}; asks you before sending`, icon: LifebuoyIcon,
          onClick: () => setMode('backup')},
      ]}
    />
  );
}
