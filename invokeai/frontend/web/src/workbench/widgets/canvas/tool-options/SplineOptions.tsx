import type { SplineEditAction } from '@workbench/canvas-engine/api';
import type { ToolFormProps } from '@workbench/widgets/canvas/tool-presentation/toolFormContracts';

import { Box, Grid, Stack, Text } from '@chakra-ui/react';
import { Button } from '@platform/ui/Button';
import { SegmentedControl } from '@platform/ui/SegmentedControl';
import { Tooltip } from '@platform/ui/Tooltip';
import { firstPartyHotkeyCatalog, SPLINE_EDIT_HOTKEYS } from '@workbench/hotkeys/catalog';
import { formatHotkeyLabel } from '@workbench/hotkeys/keys';
import { applyCustomHotkeys } from '@workbench/hotkeys/resolve';
import { useWorkbenchPreferenceSelector } from '@workbench/settings/store';
import { useVectorEditSession } from '@workbench/widgets/canvas/engineStoreHooks';
import { PropertyControlRow } from '@workbench/widgets/canvas/tool-presentation/PropertyPrimitives';
import { useCallback, useMemo, type ReactNode } from 'react';
import { useTranslation } from 'react-i18next';

const ACTION_ROW_CSS = {
  '& > *': { position: 'relative', minWidth: 0, fontSize: 'xs' },
  '& > * + *::before': {
    content: '""',
    position: 'absolute',
    insetInlineStart: '-1.5px',
    top: '50%',
    transform: 'translateY(-50%)',
    height: '3.5',
    width: '1px',
    bg: 'border.emphasized',
    pointerEvents: 'none',
  },
} as const;

/** Action rows share the Shapes segmented frame without giving commands radio-button semantics. */
const SplineActionRow = ({
  children,
  label,
  columns = 2,
}: {
  children: ReactNode;
  label: string;
  columns?: number;
}) => (
  <Grid
    aria-label={label}
    role="group"
    borderColor="border.subtle"
    borderRadius="control"
    borderWidth="1px"
    gap="0.5"
    p="0.5"
    templateColumns={`repeat(${columns}, minmax(0, 1fr))`}
    css={ACTION_ROW_CSS}
  >
    {children}
  </Grid>
);

const deleteBinding = firstPartyHotkeyCatalog.find(({ id }) => id === 'canvas.deleteSelected')!;
const tooltipBindings = [
  ...SPLINE_EDIT_HOTKEYS.map(([id, , keys, , action]) => [action, { id, defaultKeys: keys }] as const),
  ['deletePath', deleteBinding] as const,
];

export const SplineSettings = ({ engine }: ToolFormProps) => {
  const { t } = useTranslation();
  const editing = useVectorEditSession(engine);
  const api = engine.layers.vectorEdit;
  const label = (key: string) => t(`widgets.layers.vector.${key}`);
  const customHotkeys = useWorkbenchPreferenceSelector((preferences) => preferences.customHotkeys);
  const shortcutLabels = useMemo(
    () =>
      new Map(
        tooltipBindings.map(([action, binding]) => [
          action,
          applyCustomHotkeys(binding, customHotkeys)
            .keys.map((key) => formatHotkeyLabel(key))
            .join(' / '),
        ])
      ),
    [customHotkeys]
  );
  const hint = useCallback(
    (key: string, action?: SplineEditAction | 'deletePath') => {
      const description = t(`widgets.layers.vector.${key}`);
      const hotkey = action && shortcutLabels.get(action);
      return hotkey ? t('widgets.canvas.tools.withHotkey', { label: description, hotkey }) : description;
    },
    [shortcutLabels, t]
  );
  const pointTypeOptions = useMemo(
    () =>
      (['corner', 'smooth', 'symmetric'] as const).map((type) => ({
        value: type,
        label: t(`widgets.layers.vector.${type}`),
        tooltip: hint(`${type}HandlesHint`, type),
      })),
    [hint, t]
  );
  const setPointType = useCallback(
    (type: string) => api.setPointType(type as 'corner' | 'smooth' | 'symmetric'),
    [api]
  );
  const smoothPath = useCallback(() => api.smooth(false), [api]);
  const smoothPoints = useCallback(() => api.smooth(true), [api]);
  const { active, selectedNodes } = useMemo(() => {
    const paths = editing?.paths ?? [];
    const selectedPoints = editing?.selectedPoints ?? [];
    const pathsById =
      selectedPoints.length > 1 && paths.length > 1 ? new Map(paths.map((path) => [path.id, path])) : null;
    const findPath = (pathId: string) => (pathsById ? pathsById.get(pathId) : paths.find(({ id }) => id === pathId));
    const activePathId = editing?.activePathId;
    return {
      active: typeof activePathId === 'string' ? findPath(activePathId) : undefined,
      selectedNodes: selectedPoints.flatMap(({ pathId, pointIndex }) => {
        const point = findPath(pathId)?.points[pointIndex];
        return point ? [point] : [];
      }),
    };
  }, [editing]);
  const selected = !!editing && editing.selectedPoints.length > 0;
  const hasHandles = selectedNodes.some((point) => point.inHandle || point.outHandle);
  const allMarked = selectedNodes.length > 0 && selectedNodes.every((point) => point.taperMarked);
  const toggleTaper = useCallback(() => api.setPointTaperMarked(!allMarked), [api, allMarked]);
  const pointTypes = new Set(selectedNodes.map(({ type }) => type));
  return (
    <Stack gap="3">
      {!editing ? (
        <Text color="fg.muted" fontSize="sm">
          {label('selectVectorLayerHint')}
        </Text>
      ) : null}
      <Stack direction="row" align="center" gap="2">
        <Box flex="1" minW="0">
          <SegmentedControl
            ariaLabel={label('pointsTitle')}
            disabled={!selected}
            options={pointTypeOptions}
            value={pointTypes.size === 1 ? ([...pointTypes][0] ?? null) : null}
            onChange={setPointType}
          />
        </Box>
        <Tooltip content={hint('toggleTaperHint', 'taper')}>
          <Button
            aria-pressed={allMarked}
            disabled={selectedNodes.length === 0}
            size="sm"
            variant={allMarked ? 'subtle' : 'outline'}
            onClick={toggleTaper}
          >
            {label('taper')}
          </Button>
        </Tooltip>
      </Stack>
      <SplineActionRow columns={3} label={label('pointsTitle')}>
        <Tooltip content={hint('resetHandlesHint', 'resetHandles')}>
          <Button colorPalette="gray" disabled={!hasHandles} size="sm" variant="ghost" onClick={api.resetPointHandles}>
            {label('resetHandles')}
          </Button>
        </Tooltip>
        <Tooltip content={hint('splitHint', 'split')}>
          <Button colorPalette="gray" disabled={!editing?.canSplit} size="sm" variant="ghost" onClick={api.split}>
            {label('split')}
          </Button>
        </Tooltip>
        <Tooltip content={hint('joinHint', 'join')}>
          <Button colorPalette="gray" disabled={!editing?.canJoin} size="sm" variant="ghost" onClick={api.join}>
            {label('join')}
          </Button>
        </Tooltip>
      </SplineActionRow>
      <Stack
        borderColor="border.subtle"
        borderTopWidth="1px"
        gap="3"
        mt="2"
        pt="4"
        role="group"
        aria-label={label('pathPropertiesTitle')}
      >
        <Text color="fg.muted" fontWeight="600">
          {label('pathPropertiesTitle')}
        </Text>
        <PropertyControlRow label={label('smooth')}>
          <Box gridColumn="2 / -1" minW="0">
            <SplineActionRow label={label('smooth')}>
              <Tooltip content={hint('smoothPathHint', 'smoothPath')}>
                <Button colorPalette="gray" disabled={!active} size="sm" variant="ghost" onClick={smoothPath}>
                  {label('pathPropertiesTitle')}
                </Button>
              </Tooltip>
              <Tooltip content={hint('smoothPointsHint', 'smoothPoints')}>
                <Button colorPalette="gray" disabled={!selected} size="sm" variant="ghost" onClick={smoothPoints}>
                  {label('pointsTitle')}
                </Button>
              </Tooltip>
            </SplineActionRow>
          </Box>
        </PropertyControlRow>
        <SplineActionRow columns={3} label={label('pathPropertiesTitle')}>
          <Tooltip content={hint('duplicatePathHint', 'duplicate')}>
            <Button colorPalette="gray" disabled={!active} size="sm" variant="ghost" onClick={api.copyPath}>
              {label('copyPathButton')}
            </Button>
          </Tooltip>
          <Tooltip content={hint('extractPathHint', 'extract')}>
            <Button colorPalette="gray" disabled={!active} size="sm" variant="ghost" onClick={api.extractPath}>
              {label('extract')}
            </Button>
          </Tooltip>
          <Tooltip content={hint('deletePathHint', selected ? undefined : 'deletePath')}>
            <Button colorPalette="gray" disabled={!active} size="sm" variant="ghost" onClick={api.deletePath}>
              {label('deletePathButton')}
            </Button>
          </Tooltip>
        </SplineActionRow>
      </Stack>
    </Stack>
  );
};
