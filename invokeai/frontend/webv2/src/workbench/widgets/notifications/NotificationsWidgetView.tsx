import type { WidgetViewProps } from '@workbench/widgetContracts';

import { Box, Flex, HStack, Spinner, Switch } from '@chakra-ui/react';
import { captureAccountScope, isAccountScopeCurrent } from '@platform/state/accountLifecycle';
import { ListSectionHeader } from '@platform/ui/list/ListSectionHeader';
import { patchWorkbenchPreferences, useWorkbenchPreferenceSelector } from '@workbench/settings/store';
import { StatusWidgetChip } from '@workbench/widget-frame';
import { useWorkbenchSelector } from '@workbench/WorkbenchContext';
import { BellIcon, TriangleAlertIcon } from 'lucide-react';
import { lazy, Suspense, useCallback, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { NotificationsHeaderActions } from './NotificationsHeaderActions';

/** The list loads when it is first shown: the editor boots with the status-bar chip alone. */
const NotificationsList = lazy(() =>
  import('./NotificationsList').then((module) => ({ default: module.NotificationsList }))
);

const NotificationOverlapSwitch = () => {
  const { t } = useTranslation();
  const [accountScope] = useState(captureAccountScope);
  const overlap = useWorkbenchPreferenceSelector((preferences) => preferences.overlapNotifications);

  const onCheckedChange = useCallback(
    ({ checked }: { checked: boolean }) => {
      if (isAccountScopeCurrent(accountScope)) {
        void patchWorkbenchPreferences({ overlapNotifications: checked });
      }
    },
    [accountScope]
  );

  return (
    <Box borderBottomWidth="1px" borderColor="border.subtle" flexShrink={0} px="3" py="2">
      <Switch.Root
        checked={overlap}
        justifyContent="space-between"
        size="sm"
        w="full"
        onCheckedChange={onCheckedChange}
      >
        <Switch.Label>{t('notifications.overlapNotifications')}</Switch.Label>
        <Switch.HiddenInput />
        <Switch.Control>
          <Switch.Thumb />
        </Switch.Control>
      </Switch.Root>
    </Box>
  );
};

export const NotificationsWidgetView = ({ presentation, region }: WidgetViewProps) => {
  const { t } = useTranslation();
  const { errorCount, totalCount, unreadCount } = useWorkbenchSelector((snapshot) => ({
    errorCount: snapshot.notifications.filter((notification) => notification.kind === 'error').length,
    totalCount: snapshot.notifications.length,
    unreadCount: snapshot.notifications.filter((notification) => !notification.isRead).length,
  }));
  const label =
    unreadCount > 0
      ? t('notifications.newCount', { count: unreadCount })
      : t('notifications.totalCount', { count: totalCount });
  const icon = errorCount > 0 ? TriangleAlertIcon : BellIcon;

  if (region === 'bottom' && presentation !== 'expanded') {
    return <StatusWidgetChip icon={icon}>{t('notifications.labelWithCount', { label })}</StatusWidgetChip>;
  }

  const list = (
    <>
      <NotificationOverlapSwitch />
      <Suspense fallback={LIST_PENDING}>
        <NotificationsList />
      </Suspense>
    </>
  );

  // The popover renders the view bare (no widget-frame header), so the header actions that frame would have mounted
  // live here instead, styled as the list's section header and lined up with its rows.
  if (region === 'popover') {
    return (
      <Box display="flex" flex="1" flexDirection="column" minH="0">
        <HStack
          borderBottomWidth="1px"
          borderColor="border.subtle"
          flexShrink={0}
          justify="space-between"
          pe="2.5"
          ps="1.5"
        >
          <ListSectionHeader count={totalCount} label={t('widgets.labels.notifications')} placement="bar" />
          <NotificationsHeaderActions />
        </HStack>
        {list}
      </Box>
    );
  }

  return list;
};

const NotificationsListPending = () => {
  const { t } = useTranslation();

  return (
    <Flex align="center" aria-label={t('common.loading')} flex="1" justify="center" py="6" role="status">
      <Spinner color="fg.subtle" size="md" />
    </Flex>
  );
};

const LIST_PENDING = <NotificationsListPending />;
