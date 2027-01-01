/* oxlint-disable react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-array-as-prop */
import type { AutoInpaintRule, GenerateSettings } from '@features/generation/core/types';
import type { ObjectDetectorModel } from '@features/models/objectDetectors';

import { Box, Collapsible, Icon, Stack, Text } from '@chakra-ui/react';
import { createAutoInpaintRule, MAX_AUTO_INPAINT_RULES } from '@features/generation/core/autoInpaint';
import { useExternalStoreSelector } from '@platform/state/selectors';
import { Button } from '@platform/ui/Button';
import { ChevronRightIcon, PlusIcon } from 'lucide-react';
import { useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { AutoInpaintRuleCard, type AutoInpaintRuleAction } from './AutoInpaintRuleCard';
import { type GenerateDraft, pickGenerateSettings } from './generateDebounce';
import { useGenerationUi } from './GenerationUiContext';
import { GenerateToggleSwitch } from './shared/GenerateToggleSwitch';

const KEY = 'widgets.generate.autoInpaint';
const HOW_STEPS = ['howStep1', 'howStep2', 'howStep3', 'howStep4', 'howStep5'] as const;
const OPEN_INDICATOR = { transform: 'rotate(90deg)' };

export const selectAutoInpaintSettings = pickGenerateSettings([
  'autoInpaintEnabled',
  'autoInpaintRules',
  'autoInpaintSaveOriginal',
]);

const HowItWorks = () => {
  const { t } = useTranslation();

  return (
    <Collapsible.Root>
      <Collapsible.Trigger asChild>
        <Button alignSelf="flex-start" px="1" size="xs" variant="ghost">
          <Collapsible.Indicator _open={OPEN_INDICATOR}>
            <Icon as={ChevronRightIcon} boxSize="3" />
          </Collapsible.Indicator>
          {t(`${KEY}.howItWorks`)}
        </Button>
      </Collapsible.Trigger>
      <Collapsible.Content>
        <Stack as="ol" color="fg.muted" fontSize="xs" gap="1" listStyleType="decimal" ps="5" pt="1">
          {HOW_STEPS.map((step) => (
            <Box as="li" key={step} textWrap="pretty">
              {t(`${KEY}.${step}`)}
            </Box>
          ))}
        </Stack>
      </Collapsible.Content>
    </Collapsible.Root>
  );
};

/** The Refiner section's Auto inpaint: its switch, its rules and what it keeps. */
export const GenerateAutoInpaint = ({
  draft,
  onCommit,
  onCommitImmediate,
}: {
  draft: GenerateDraft;
  onCommit: (patch: Partial<GenerateSettings>) => void;
  onCommitImmediate: (patch: Partial<GenerateSettings>) => void;
}) => {
  const { t } = useTranslation();
  const ui = useGenerationUi();
  const settings = useExternalStoreSelector(draft.subscribe, draft.getSnapshot, selectAutoInpaintSettings);
  const rootRef = useRef<HTMLDivElement | null>(null);
  // A rule without an entry is open only while it is the only one.
  const [openRules, setOpenRules] = useState<Readonly<Record<string, boolean>>>({});
  const rules = settings.autoInpaintRules;
  const isOpen = (id: string) => openRules[id] ?? rules.length === 1;
  const newRule = () => createAutoInpaintRule(ui.models.catalog as unknown as readonly ObjectDetectorModel[]);

  const focusWhenRendered = (...selectors: string[]) =>
    requestAnimationFrame(() => {
      for (const selector of selectors) {
        const element = rootRef.current?.querySelector<HTMLButtonElement>(selector);

        if (element && !element.disabled) {
          element.focus();
          return;
        }
      }
    });
  const ruleControl = (id: string, action: AutoInpaintRuleAction | 'toggle') =>
    `[data-rule-id="${CSS.escape(id)}"] [data-rule-action="${action}"]`;

  const updateRule = (id: string, patch: Partial<AutoInpaintRule>, debounced = false) => {
    const next = draft.getSnapshot().autoInpaintRules.map((rule) => (rule.id === id ? { ...rule, ...patch } : rule));

    (debounced ? onCommit : onCommitImmediate)({ autoInpaintRules: next });
  };

  const addRule = () => {
    const rule = newRule();
    const current = draft.getSnapshot().autoInpaintRules;

    setOpenRules({ ...Object.fromEntries(current.map(({ id }) => [id, isOpen(id)])), [rule.id]: true });
    onCommitImmediate({ autoInpaintRules: [...current, rule] });
    focusWhenRendered(ruleControl(rule.id, 'toggle'));
  };

  const runAction = (id: string, action: AutoInpaintRuleAction) => {
    const next = [...draft.getSnapshot().autoInpaintRules];
    const index = next.findIndex((rule) => rule.id === id);
    const [rule] = next.splice(index, 1);

    if (action !== 'delete') {
      next.splice(action === 'up' ? index - 1 : index + 1, 0, rule!);
    }

    // Open rules stay open and folded ones folded, although the only rule left would default to open.
    setOpenRules(Object.fromEntries(next.map((entry) => [entry.id, isOpen(entry.id)])));
    onCommitImmediate({ autoInpaintRules: next });

    if (action === 'delete') {
      const neighbor = next[index] ?? next[index - 1];

      focusWhenRendered(neighbor ? ruleControl(neighbor.id, 'toggle') : '[data-add-rule]');
    } else {
      focusWhenRendered(ruleControl(id, action), ruleControl(id, action === 'up' ? 'down' : 'up'));
    }
  };

  const setEnabled = (autoInpaintEnabled: boolean) =>
    onCommitImmediate({
      autoInpaintEnabled,
      ...(autoInpaintEnabled && draft.getSnapshot().autoInpaintRules.length === 0
        ? { autoInpaintRules: [newRule()] }
        : {}),
    });

  const description = (
    <Text color="fg.muted" fontSize="xs" textWrap="pretty">
      {t(`${KEY}.description`)}
    </Text>
  );

  if (ui.project.invocationSourceId === 'canvas') {
    return (
      <Stack gap="1">
        <Text fontSize="md" fontWeight="medium">
          {t(`${KEY}.title`)}
        </Text>
        <Text color="fg.muted" fontSize="xs" textWrap="pretty">
          {t(`${KEY}.canvasNotice`)}
        </Text>
      </Stack>
    );
  }

  return (
    <Stack ref={rootRef} gap="2">
      <GenerateToggleSwitch
        checked={settings.autoInpaintEnabled}
        hint="autoInpaint"
        label={t(`${KEY}.title`)}
        onCheckedChange={setEnabled}
      />
      {description}
      <HowItWorks />
      {settings.autoInpaintEnabled ? (
        <>
          {rules.length > 0 ? (
            <Stack gap="1.5" role="list">
              {rules.map((rule, index) => (
                <AutoInpaintRuleCard
                  key={rule.id}
                  isFirst={index === 0}
                  isLast={index === rules.length - 1}
                  isOpen={isOpen(rule.id)}
                  number={index + 1}
                  rule={rule}
                  onAction={(action) => runAction(rule.id, action)}
                  onChange={(patch, debounced) => updateRule(rule.id, patch, debounced)}
                  onOpenChange={(open) => setOpenRules((current) => ({ ...current, [rule.id]: open }))}
                />
              ))}
            </Stack>
          ) : null}
          <Button
            alignSelf="flex-start"
            data-add-rule=""
            size="xs"
            unavailableReason={
              rules.length >= MAX_AUTO_INPAINT_RULES
                ? t(`${KEY}.ruleLimit`, { count: MAX_AUTO_INPAINT_RULES })
                : undefined
            }
            variant="outline"
            onClick={addRule}
          >
            <Icon as={PlusIcon} boxSize="3" />
            {t(`${KEY}.addRule`)}
          </Button>
          <GenerateToggleSwitch
            checked={settings.autoInpaintSaveOriginal}
            hint="autoInpaintSaveOriginal"
            label={t(`${KEY}.saveOriginal`)}
            onCheckedChange={(autoInpaintSaveOriginal) => onCommitImmediate({ autoInpaintSaveOriginal })}
          />
        </>
      ) : null}
    </Stack>
  );
};
