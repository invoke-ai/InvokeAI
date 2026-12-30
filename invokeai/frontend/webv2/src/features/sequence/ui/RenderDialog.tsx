import type { RenderMode, RenderRange } from '@features/sequence/core/render';

import { Alert, Grid, Portal, Stack, Text } from '@chakra-ui/react';
import {
  buildRenderGraph,
  formatFps,
  MAX_RENDER_CLIPS,
  MAX_RENDER_TICKS,
  renderSummary,
} from '@features/sequence/core/render';
import { TICKS_PER_SECOND } from '@features/sequence/core/ticks';
// The barrel, not subpaths: both routes load its chunk already, and a subpath import splits these out of it.
import { Field, SegmentedControl } from '@platform/ui';
import { Button, CloseButton } from '@platform/ui/Button';
import { Dialog } from '@platform/ui/Dialog';
import { Fragment, useCallback, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { useSequenceRender } from './SequenceProjectContext';
import { useTimeline, useTimelineStore } from './TimelineContext';

/** Range, quality and what the render makes; Render queues the sequence as it is at the click. */
/** `opening` counts opens: a reopen during the exit animation still gets a fresh form. */
export const RenderDialog = ({ onClose, open, opening }: { onClose: () => void; open: boolean; opening: number }) => {
  const { t } = useTranslation();
  const handleOpenChange = useCallback(
    (event: { open: boolean }) => {
      if (!event.open) {
        onClose();
      }
    },
    [onClose]
  );

  return (
    <Dialog.Root lazyMount open={open} size="sm" unmountOnExit onOpenChange={handleOpenChange}>
      <Portal>
        <Dialog.Backdrop />
        <Dialog.Positioner>
          <Dialog.Content>
            <Dialog.Header>
              <Dialog.Title>{t('widgets.timeline.render.title')}</Dialog.Title>
            </Dialog.Header>
            <RenderForm key={opening} onClose={onClose} />
            <Dialog.CloseTrigger asChild>
              <CloseButton />
            </Dialog.CloseTrigger>
          </Dialog.Content>
        </Dialog.Positioner>
      </Portal>
    </Dialog.Root>
  );
};

const RenderForm = ({ onClose }: { onClose: () => void }) => {
  const { t } = useTranslation();
  const port = useSequenceRender();
  const store = useTimelineStore();
  const document = useTimeline((state) => state.document, Object.is);
  const mediaTicks = useTimeline((state) => state.mediaTicks, Object.is);
  const [useInOut, setUseInOut] = useState(false);
  const [mode, setMode] = useState<RenderMode>('preview');
  // A guess read as the dialog opens; the port resolves the board again when it queues the render.
  const [board] = useState(() => port.renderBoard());
  // A fast double click queues once; the form is keyed per open.
  const submitted = useRef(false);
  const inOut = document.inOut;
  const range = useMemo<RenderRange>(
    () => (useInOut && inOut ? { end: inOut.end, start: inOut.start } : null),
    [inOut, useInOut]
  );
  const summary = renderSummary(document, range, mode, mediaTicks);

  const rangeOptions = useMemo(
    () => [
      { label: t('widgets.timeline.render.whole'), value: 'whole' },
      { label: t('widgets.timeline.render.inOut'), value: 'inOut' },
    ],
    [t]
  );
  const modeOptions = useMemo(
    () => [
      { label: t('widgets.timeline.render.preview'), value: 'preview' },
      { label: t('widgets.timeline.render.highQuality'), value: 'high_quality' },
    ],
    [t]
  );
  const selectRange = useCallback((value: string) => setUseInOut(value === 'inOut'), []);
  const selectMode = useCallback((value: string) => setMode(value as RenderMode), []);

  const render = useCallback(() => {
    const { document: frozen, mediaTicks: known } = store.getSnapshot();
    const output = renderSummary(frozen, range, mode, known);
    if (!output || submitted.current) {
      return;
    }
    submitted.current = true;
    port.submitRender({
      buildGraph: (boardId) => buildRenderGraph(frozen, output.range, mode, boardId),
      height: output.height,
      label: t('widgets.timeline.render.queueLabel'),
      width: output.width,
    });
    onClose();
  }, [mode, onClose, port, range, store, t]);

  const rows = summary
    ? [
        [t('widgets.timeline.render.size'), `${summary.width}×${summary.height}`],
        [t('widgets.timeline.render.frameRate'), `${formatFps(summary.fps)} fps`],
        [
          t('widgets.timeline.render.duration'),
          t('widgets.timeline.render.seconds', {
            seconds: (summary.durationTicks / TICKS_PER_SECOND).toFixed(1),
          }),
        ],
        [
          t('widgets.timeline.render.board'),
          board.id === null
            ? t('widgets.gallery.uncategorized')
            : (board.name ?? t('widgets.timeline.render.currentBoard')),
        ],
      ]
    : [];
  const warnings = summary
    ? [
        ...(summary.hiddenTracks.length > 0
          ? [t('widgets.timeline.render.hiddenTracks', { tracks: summary.hiddenTracks.join(', ') })]
          : []),
        ...(summary.mutedTracks.length > 0
          ? [t('widgets.timeline.render.mutedTracks', { tracks: summary.mutedTracks.join(', ') })]
          : []),
        ...(summary.unsoloedTracks.length > 0
          ? [t('widgets.timeline.render.unsoloedTracks', { tracks: summary.unsoloedTracks.join(', ') })]
          : []),
        ...(summary.gapRegions > 0 ? [t('widgets.timeline.render.gapRegions', { count: summary.gapRegions })] : []),
      ]
    : [];

  return (
    <>
      <Dialog.Body>
        <Stack gap="3">
          {/* Nothing sets in/out yet; the range choice appears once a sequence has them. */}
          {inOut ? (
            <Field label={t('widgets.timeline.render.range')}>
              <SegmentedControl
                ariaLabel={t('widgets.timeline.render.range')}
                options={rangeOptions}
                value={useInOut ? 'inOut' : 'whole'}
                onChange={selectRange}
              />
            </Field>
          ) : null}
          <Field label={t('widgets.timeline.render.quality')}>
            <SegmentedControl
              ariaLabel={t('widgets.timeline.render.quality')}
              options={modeOptions}
              value={mode}
              onChange={selectMode}
            />
          </Field>
          <Grid
            aria-label={t('widgets.timeline.render.output')}
            as="dl"
            columnGap="3"
            rowGap="1"
            templateColumns="auto 1fr"
          >
            {rows.map(([label, value]) => (
              <Fragment key={label}>
                <Text as="dt" color="fg.muted" fontSize="md">
                  {label}
                </Text>
                <Text as="dd" fontSize="md" fontVariantNumeric="tabular-nums">
                  {value}
                </Text>
              </Fragment>
            ))}
          </Grid>
          {warnings.map((warning) => (
            <Alert.Root key={warning} status="warning" variant="surface">
              <Alert.Indicator />
              <Alert.Content>
                <Alert.Description>{warning}</Alert.Description>
              </Alert.Content>
            </Alert.Root>
          ))}
        </Stack>
      </Dialog.Body>
      <Dialog.Footer>
        <Button variant="ghost" onClick={onClose}>
          {t('common.cancel')}
        </Button>
        <Button
          disabled={!summary}
          unavailableReason={
            summary?.blocker
              ? t(`widgets.timeline.render.blockers.${summary.blocker}`, {
                  clips: MAX_RENDER_CLIPS,
                  hours: MAX_RENDER_TICKS / TICKS_PER_SECOND / 3600,
                })
              : undefined
          }
          variant="solid"
          onClick={render}
        >
          {t('widgets.timeline.render.submit')}
        </Button>
      </Dialog.Footer>
    </>
  );
};
