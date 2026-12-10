import type { InvocationSourceId, ResultDestination } from '@workbench/invocationContracts';

import { HStack, Icon, Kbd, Popover, SegmentGroup, Separator, Stack, Text } from '@chakra-ui/react';
import { Button, IconButton } from '@platform/ui/Button';
import { WidgetIcon } from '@workbench/iconResolver';
import { isRoutingLocked, ROUTE_LABEL_KEYS } from '@workbench/invocation';
import { getWidgetById } from '@workbench/widgetRegistry';
import { useWorkbenchCommands } from '@workbench/WorkbenchContext';
import { CircleAlertIcon, LockKeyholeIcon, UnlockKeyholeIcon, WifiOffIcon } from 'lucide-react';
import { useCallback } from 'react';
import { useTranslation } from 'react-i18next';

import type { InvocationIssue, InvocationState } from './useInvocationState';

import { useInvokeIssueActions } from './invokeIssueActions';
import { RoutingDestinationSegments } from './RoutingDestinationSegments';
import { TopbarShortcutKeys } from './TopbarShortcutKeys';

/** The Invoke card: what runs, where it goes, and each issue in the way with its fixes. Loads on first hover or focus. */
export const InvokePopoverBody = ({
  frontShortcut,
  isRouteFixed,
  onJump,
  shortcutParts,
  state,
}: {
  frontShortcut: string | null;
  /** The host fixes the route: it reads as text, with nothing to switch or lock. */
  isRouteFixed: boolean;
  /** An action that leads elsewhere closes the list, leaving focus where the action put it. */
  onJump: () => void;
  shortcutParts: string[] | null;
  state: InvocationState;
}) => {
  const { t } = useTranslation();
  const { batchCount, invocation, isPreparing, isValid, issues, promptExpansion, workflowBatchSize } = state;
  const source = t(ROUTE_LABEL_KEYS[invocation.sourceId]);
  const promptCount = promptExpansion.count;
  const runs = t('topbar.invoke.summary.runs', { count: batchCount });
  const summary =
    invocation.sourceId === 'generate' || invocation.sourceId === 'upscale' || invocation.sourceId === 'video'
      ? promptExpansion.isLoading
        ? t('topbar.invoke.expandingPrompts')
        : t('topbar.invoke.summary.prompts', {
            generations: t('topbar.invoke.summary.generations', { count: promptCount * batchCount }),
            iterations: t('topbar.invoke.summary.iterations', { count: batchCount }),
            prompts: t('topbar.invoke.summary.promptCount', { count: promptCount }),
          })
      : workflowBatchSize === undefined
        ? t('topbar.invoke.summary.runsOnly', {
            generations: t('topbar.invoke.summary.generations', { count: batchCount }),
            runs,
            source,
          })
        : workflowBatchSize === null
          ? t('topbar.invoke.summary.batchPending', { runs, source })
          : t('topbar.invoke.summary.batch', {
              generations: t('topbar.invoke.summary.generations', { count: batchCount * workflowBatchSize }),
              items: t('topbar.invoke.summary.batchItems', { count: workflowBatchSize }),
              runs,
              source,
            });

  return (
    <Stack gap="2" maxW="22rem" minW="17rem">
      <HStack justify="space-between">
        <Popover.Title fontSize="md" fontWeight="800" lineHeight="1rem">
          {isPreparing
            ? t('topbar.invoke.preparing')
            : isValid
              ? t('topbar.invoke.addToQueue')
              : t('topbar.invoke.unableToQueue')}
        </Popover.Title>
        {shortcutParts ? (
          <Kbd variant="subtle">
            <TopbarShortcutKeys parts={shortcutParts} />
          </Kbd>
        ) : null}
      </HStack>
      {isRouteFixed ? <FixedRoute state={state} /> : <InvokeRoute state={state} />}
      <Text color="fg.muted" fontSize="xs">
        {summary}
      </Text>
      <Separator borderColor="border.subtle" />
      {state.externalServices ? (
        <Stack gap="1">
          <Text fontSize="sm" fontWeight="700">
            {t('topbar.invoke.externalServices.title')}
          </Text>
          {state.externalServices.providers.map(({ executions, title }) => (
            <HStack key={title} align="baseline" justify="space-between">
              <Text fontSize="sm">{title}</Text>
              {executions !== null ? (
                <Text color="fg.muted" fontSize="xs">
                  {t('topbar.invoke.externalServices.executions', { count: executions })}
                </Text>
              ) : null}
            </HStack>
          ))}
          {state.externalServices.providers.some(({ executions }) => executions === null) ? (
            <Text color="fg.muted" fontSize="xs">
              {t('topbar.invoke.externalServices.countsUnknown')}
            </Text>
          ) : null}
          {state.externalServices.providers.length > 0 ? (
            <Text color="fg.muted" fontSize="xs">
              {t('topbar.invoke.externalServices.billing')}
            </Text>
          ) : null}
          {state.externalServices.includesSavedWorkflows ? (
            <Text color="fg.muted" fontSize="xs">
              {t('topbar.invoke.externalServices.nested')}
            </Text>
          ) : null}
          <Separator borderColor="border.subtle" />
        </Stack>
      ) : null}
      {isPreparing ? (
        <Text color="fg.muted" fontSize="sm">
          {t('topbar.invoke.preparing')}
        </Text>
      ) : issues.length > 0 ? (
        <InvokeIssueList issues={issues} onJump={onJump} />
      ) : null}
      <Text color="fg.muted" fontSize="xs">
        {frontShortcut === null
          ? t('topbar.invoke.invokeFrontHintNoShortcut')
          : t('topbar.invoke.invokeFrontHint', { shortcut: frontShortcut })}
      </Text>
    </Stack>
  );
};

const ROUTE_LABEL_PROPS = {
  color: 'fg.muted',
  fontSize: 'xs',
  fontWeight: '700',
  textTransform: 'uppercase',
} as const;
/** A one-option row reads as text at the segments' height, so a switch between the two never moves the card. */
const ROUTE_VALUE_PROPS = {
  alignItems: 'center',
  display: 'flex',
  fontSize: 'sm',
  fontWeight: '600',
  minH: '5',
} as const;

/** Where Invoke runs from and where results go, each switchable in place, plus the route lock. */
const InvokeRoute = ({ state }: { state: InvocationState }) => {
  const { t } = useTranslation();
  const { generation } = useWorkbenchCommands();
  const { invocation, placedTypeIds, sources } = state;
  const options = sources.filter(
    (candidate) => placedTypeIds.has(candidate.typeId) || candidate.sourceId === invocation.sourceId
  );
  const isLocked = isRoutingLocked(invocation);
  const handleSourceChange = useCallback(
    ({ value }: { value: string | null }) => {
      if (value) {
        generation.setSource(value as InvocationSourceId);
      }
    },
    [generation]
  );
  const handleToggleLock = useCallback(() => generation.toggleRoutingLock(), [generation]);
  const handleDestinationChange = useCallback(
    (destination: ResultDestination) => generation.setDestination(destination),
    [generation]
  );

  return (
    <Stack data-invoke-route="" gap="2.5">
      <Stack align="start" gap="1">
        <HStack alignSelf="stretch" justify="space-between" minH="5">
          <Text {...ROUTE_LABEL_PROPS}>{t('topbar.routing.source')}</Text>
          <IconButton
            // A fixed name with the state in aria-pressed, so it never reads as "Unlock routing, pressed".
            aria-label={t('topbar.routing.lockRouting')}
            aria-pressed={isLocked}
            color={isLocked ? 'accent.fg' : 'fg.muted'}
            data-routing-lock=""
            size="xs"
            tooltip={t('topbar.routing.lockRouting')}
            variant="ghost"
            onClick={handleToggleLock}
          >
            <Icon as={isLocked ? LockKeyholeIcon : UnlockKeyholeIcon} boxSize="3" />
          </IconButton>
        </HStack>
        {options.length > 1 ? (
          <SegmentGroup.Root
            aria-label={t('topbar.routing.source')}
            size="xs"
            value={invocation.sourceId}
            onValueChange={handleSourceChange}
          >
            <SegmentGroup.Indicator />
            {options.map((option) => (
              <SegmentGroup.Item key={option.sourceId} value={option.sourceId}>
                <SegmentGroup.ItemHiddenInput />
                <SegmentGroup.ItemText alignItems="center" display="flex" fontSize="xs" gap="1">
                  <WidgetIcon boxSize="3" icon={getWidgetById(option.typeId)?.manifest.icon} />
                  {t(ROUTE_LABEL_KEYS[option.sourceId])}
                </SegmentGroup.ItemText>
              </SegmentGroup.Item>
            ))}
          </SegmentGroup.Root>
        ) : (
          <Text {...ROUTE_VALUE_PROPS}>{t(ROUTE_LABEL_KEYS[invocation.sourceId])}</Text>
        )}
      </Stack>
      <Stack align="start" gap="1">
        <HStack minH="5">
          <Text {...ROUTE_LABEL_PROPS}>{t('topbar.routing.destination')}</Text>
        </HStack>
        {invocation.sourceId === 'video' ? (
          <Text {...ROUTE_VALUE_PROPS}>{t(ROUTE_LABEL_KEYS.gallery)}</Text>
        ) : (
          <RoutingDestinationSegments
            ariaLabel={t('topbar.routing.destination')}
            size="xs"
            value={invocation.destination}
            onChange={handleDestinationChange}
          />
        )}
      </Stack>
    </Stack>
  );
};

/** The route as text: where Invoke runs from and where its results go, set by the host rather than here. */
const FixedRoute = ({ state }: { state: InvocationState }) => {
  const { t } = useTranslation();
  const { invocation } = state;

  return (
    <Stack data-invoke-route="" data-invoke-route-fixed="" gap="2.5">
      <Stack align="start" gap="1">
        <Text {...ROUTE_LABEL_PROPS}>{t('topbar.routing.source')}</Text>
        <Text {...ROUTE_VALUE_PROPS}>{t(ROUTE_LABEL_KEYS[invocation.sourceId])}</Text>
      </Stack>
      <Stack align="start" gap="1">
        <Text {...ROUTE_LABEL_PROPS}>{t('topbar.routing.destination')}</Text>
        <Text {...ROUTE_VALUE_PROPS}>
          {t(ROUTE_LABEL_KEYS[invocation.sourceId === 'video' ? 'gallery' : invocation.destination])}
        </Text>
      </Stack>
    </Stack>
  );
};

const InvokeIssueList = ({ issues, onJump }: { issues: readonly InvocationIssue[]; onJump: () => void }) => {
  const getActions = useInvokeIssueActions();

  return (
    <Stack as="ul" gap="2" listStyleType="none" m="0" p="0">
      {issues.map((issue, index) => {
        const actions = getActions(issue);
        const buttons = actions.map((action) => (
          <Button
            key={action.id}
            flexShrink={0}
            size="xs"
            data-issue-action=""
            variant="outline"
            // oxlint-disable-next-line react-perf/jsx-no-new-function-as-prop -- a few buttons per shown issue.
            onClick={() => {
              action.run();
              if (!action.stays) {
                onJump();
              }
            }}
          >
            {action.label}
          </Button>
        ));
        // A lone action sits at the end of the message's row; several get a row of their own under it.
        const isInline = actions.length === 1;

        return (
          // Two issues can read the same (two nodes missing the same input), so the position keeps keys apart.
          // oxlint-disable-next-line react/no-array-index-key -- the list is rebuilt whole on every change.
          <Stack key={`${index}:${issue.message}`} as="li" gap="1">
            <HStack align="start" gap="1.5">
              <Icon
                aria-hidden
                as={issue.target.kind === 'connection' ? WifiOffIcon : CircleAlertIcon}
                boxSize="3"
                color={issue.target.kind === 'connection' ? 'fg.muted' : 'fg.error'}
                flexShrink={0}
                mt="0.5"
              />
              <Text color="fg" flex="1" fontSize="sm" lineHeight="1.4" minW="0" textWrap="pretty">
                {issue.message}
              </Text>
              {isInline ? buttons : null}
            </HStack>
            {actions.length > 1 ? (
              <HStack gap="1" ps="4.5" wrap="wrap">
                {buttons}
              </HStack>
            ) : null}
          </Stack>
        );
      })}
    </Stack>
  );
};
