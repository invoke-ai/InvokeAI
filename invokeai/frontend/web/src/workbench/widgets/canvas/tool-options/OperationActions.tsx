/* oxlint-disable react-perf/jsx-no-jsx-as-prop */
import { Flex, Icon, Menu, Portal, Text } from '@chakra-ui/react';
import { Button, IconButton } from '@platform/ui/Button';
import { MenuActionItem, MenuContent } from '@platform/ui/Menu';
import { Tooltip, useTooltipTriggerIds } from '@platform/ui/Tooltip';
import { ChevronDownIcon } from 'lucide-react';
import { useCallback, useRef } from 'react';
import { useTranslation } from 'react-i18next';

const APPLY_MENU_POSITIONING = { placement: 'bottom-end' } as const;

export interface OperationSaveTarget {
  disabled: boolean;
  label: string;
  value: string;
  onSelect(): void;
}

export interface OperationRunAction {
  disabled: boolean;
  label: string;
  /** Work is in flight: the button stays its own width and label beside a spinner. */
  loading: boolean;
  onRun(): void;
}

/** A running operation's verbs; a vanishing focused run button hands focus to Apply, or Cancel. */
export const OperationActions = ({
  applyLabel,
  applying,
  canApply,
  canCancel,
  canReset,
  canSave,
  run,
  saveAsLabel,
  saveTargets,
  onApply,
  onCancel,
  onReset,
}: {
  /** What Apply does, where "Apply" would not say it. */
  applyLabel?: string;
  /** The result is being applied: Apply keeps its label beside a spinner. */
  applying: boolean;
  canApply: boolean;
  canCancel: boolean;
  canReset: boolean;
  canSave: boolean;
  /** The manual run, offered while the preview does not update by itself or to retry a run that failed. */
  run: OperationRunAction | null;
  /** Names the save-as menu trigger. */
  saveAsLabel: string;
  saveTargets: readonly OperationSaveTarget[];
  onApply(): void;
  onCancel(): void;
  onReset(): void;
}) => {
  const { t } = useTranslation();
  const saveAsIds = useTooltipTriggerIds();
  const applyText = applyLabel ?? t('common.apply');
  const applyRef = useRef<HTMLButtonElement>(null);
  const cancelRef = useRef<HTMLButtonElement>(null);
  const runStartedFocused = useRef(false);
  const runLoading = run?.loading ?? false;
  // Re-attached when loading changes. Cleanup runs before the commit removes or disables the button, so it reads
  // whether the button still has focus: an idle attachment's cleanup records it for the run now starting (focus falls
  // to the body once the busy button is disabled) or, finding the button gone, judges a run that settled before it
  // rendered as busy. A run that never shows as busy, refused or settled in one render, leaves nothing recorded. The
  // hand-off waits a microtask, after the same commit may have enabled Apply.
  const runButtonRef = useCallback(
    (node: HTMLButtonElement | null) => {
      if (!node) {
        return undefined;
      }
      if (!runLoading) {
        runStartedFocused.current = false;
      }
      return () => {
        const focused = node.ownerDocument.activeElement === node;
        if (!runLoading) {
          runStartedFocused.current = focused;
        }
        queueMicrotask(() => {
          if (node.isConnected) {
            return;
          }
          const handOff = runLoading ? runStartedFocused.current : focused;
          runStartedFocused.current = false;
          const { activeElement, body } = node.ownerDocument;
          if (!handOff || (activeElement !== null && activeElement !== body)) {
            return;
          }
          const target = applyRef.current && !applyRef.current.disabled ? applyRef.current : cancelRef.current;
          if (target?.isConnected && !target.disabled) {
            target.focus();
          }
        });
      };
    },
    [runLoading]
  );
  return (
    <Flex align="center" flexWrap="wrap" gap="1" justifyContent="flex-end" minW="0" w="full">
      {/* Tighter padding keeps the row on one line down to a 280 px floating pane where the labels allow; longer ones
          wrap, so every verb stays readable. */}
      <Button disabled={!canReset} flexShrink={0} me="auto" px="2" variant="ghost" onClick={onReset}>
        {t('common.reset')}
      </Button>
      <Button
        ref={cancelRef}
        data-pane-action="cancel"
        disabled={!canCancel}
        flexShrink={0}
        px="2"
        variant="ghost"
        onClick={onCancel}
      >
        {t('common.cancel')}
      </Button>
      {run ? (
        <Button
          ref={runButtonRef}
          disabled={run.disabled}
          flexShrink={1}
          maxW="full"
          loading={run.loading}
          loadingText={
            <Text as="span" truncate>
              {run.label}
            </Text>
          }
          minW="0"
          px="2"
          spinnerPlacement="start"
          onClick={run.onRun}
        >
          <Text as="span" truncate>
            {run.label}
          </Text>
        </Button>
      ) : null}
      <Flex flexShrink={0}>
        <Button
          ref={applyRef}
          data-pane-action="apply"
          disabled={!canApply}
          loading={applying}
          loadingText={applyText}
          px="2"
          roundedRight="none"
          spinnerPlacement="start"
          variant="solid"
          onClick={onApply}
        >
          {applyText}
        </Button>
        <Menu.Root ids={saveAsIds} positioning={APPLY_MENU_POSITIONING}>
          <Tooltip content={saveAsLabel} ids={saveAsIds}>
            <Menu.Trigger asChild>
              <IconButton aria-label={saveAsLabel} disabled={!canSave} minW="6" roundedLeft="none" variant="solid">
                <Icon as={ChevronDownIcon} boxSize="3.5" />
              </IconButton>
            </Menu.Trigger>
          </Tooltip>
          <Portal>
            <Menu.Positioner>
              <MenuContent minW="12rem" py="1">
                {saveTargets.map((target) => (
                  <MenuActionItem
                    key={target.value}
                    disabled={target.disabled}
                    label={target.label}
                    value={target.value}
                    onSelect={target.onSelect}
                  />
                ))}
              </MenuContent>
            </Menu.Positioner>
          </Portal>
        </Menu.Root>
      </Flex>
    </Flex>
  );
};
