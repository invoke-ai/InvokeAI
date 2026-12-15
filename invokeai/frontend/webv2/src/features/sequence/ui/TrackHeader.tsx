import type { Track } from '@features/sequence/core/document';

import { HStack, Icon, Menu, Portal, Text } from '@chakra-ui/react';
import { moveTrack, removeTrack, removeTrackBlocker, updateTrack } from '@features/sequence/core/edits';
import { IconButton, ToggleIconButton } from '@platform/ui/Button';
import { MenuActionItem, MenuContent } from '@platform/ui/Menu';
import { Tooltip, useTooltipTriggerIds } from '@platform/ui/Tooltip';
import {
  ArrowDownIcon,
  ArrowUpIcon,
  ChevronDownIcon,
  EllipsisVerticalIcon,
  EyeIcon,
  HeadphonesIcon,
  LockIcon,
  SparklesIcon,
  Trash2Icon,
  VolumeXIcon,
} from 'lucide-react';
import { useCallback } from 'react';
import { useTranslation } from 'react-i18next';

import { useNewRegion } from './regionActions';
import { useTimeline, useTimelineEdit, useTimelineStore } from './TimelineContext';
import { TRACK_HEADER_WIDTH } from './TimelineToolbar';

const CHEVRON_COLLAPSED = { transform: 'rotate(-90deg)' } as const;

export const TrackHeader = ({ collapsed, track }: { collapsed: boolean; track: Track }) => {
  const { t } = useTranslation();
  const store = useTimelineStore();
  const edit = useTimelineEdit();
  const triggerIds = useTooltipTriggerIds();
  const canMoveUp = useTimeline((state) => isSameKindAt(state.document.tracks, track, -1));
  const canMoveDown = useTimeline((state) => isSameKindAt(state.document.tracks, track, 1));
  const removeBlocker = useTimeline((state) => removeTrackBlocker(state.document, track));
  const name = { name: track.name };

  const toggleCollapsed = useCallback(() => store.toggleCollapsed(track.id), [store, track.id]);
  const setOff = useCallback((off: boolean) => edit((doc) => updateTrack(doc, track.id, { off })), [edit, track.id]);
  const setSolo = useCallback((solo: boolean) => edit((doc) => updateTrack(doc, track.id, { solo })), [edit, track.id]);
  const setLocked = useCallback(
    (locked: boolean) => edit((doc) => updateTrack(doc, track.id, { locked })),
    [edit, track.id]
  );
  const moveUp = useCallback(() => edit((doc) => moveTrack(doc, track.id, -1)), [edit, track.id]);
  const moveDown = useCallback(() => edit((doc) => moveTrack(doc, track.id, 1)), [edit, track.id]);
  const remove = useCallback(() => edit((doc) => removeTrack(doc, track.id)), [edit, track.id]);
  const newRegion = useNewRegion();
  const addRegion = useCallback(() => newRegion(track.id, store.getSnapshot().playhead), [newRegion, store, track.id]);

  return (
    <HStack
      bg="bg.subtle"
      borderColor="border.subtle"
      borderRightWidth="1px"
      flex="none"
      gap="0.5"
      left="0"
      position="sticky"
      px="1"
      w={`${TRACK_HEADER_WIDTH}px`}
      zIndex="1"
    >
      <Menu.Root ids={triggerIds} lazyMount unmountOnExit>
        <Tooltip content={t('widgets.timeline.trackMenu', name)} ids={triggerIds}>
          <Menu.Trigger asChild>
            <IconButton aria-label={t('widgets.timeline.trackMenu', name)} size="xs" variant="ghost">
              <Icon as={EllipsisVerticalIcon} boxSize="3" />
            </IconButton>
          </Menu.Trigger>
        </Tooltip>
        <Portal>
          <Menu.Positioner>
            <MenuContent minW="10rem">
              {track.kind === 'video' ? (
                <MenuActionItem
                  icon={SparklesIcon}
                  label={t('widgets.timeline.region.newAtPlayhead')}
                  value="newRegion"
                  onSelect={addRegion}
                />
              ) : null}
              <MenuActionItem
                disabled={!canMoveUp}
                icon={ArrowUpIcon}
                label={t('widgets.timeline.moveUp')}
                value="up"
                onSelect={moveUp}
              />
              <MenuActionItem
                disabled={!canMoveDown}
                icon={ArrowDownIcon}
                label={t('widgets.timeline.moveDown')}
                value="down"
                onSelect={moveDown}
              />
              <MenuActionItem
                icon={Trash2Icon}
                label={t('widgets.timeline.deleteTrack')}
                unavailableReason={
                  removeBlocker ? t(`widgets.timeline.deleteTrackBlocked.${removeBlocker}`) : undefined
                }
                value="delete"
                onSelect={remove}
              />
            </MenuContent>
          </Menu.Positioner>
        </Portal>
      </Menu.Root>
      <IconButton
        aria-expanded={!collapsed}
        aria-label={t('widgets.timeline.collapse', name)}
        size="xs"
        tooltip={t('widgets.timeline.collapse', name)}
        variant="ghost"
        onClick={toggleCollapsed}
      >
        <Icon as={ChevronDownIcon} boxSize="3" style={collapsed ? CHEVRON_COLLAPSED : undefined} />
      </IconButton>
      <Text flex="1" fontSize="sm" fontWeight="semibold" minW="0" opacity={track.off ? 0.7 : 1} truncate>
        {track.name}
        {track.off ? (
          <Text as="span" color="fg.warning" fontSize="xs" fontWeight="normal" ms="1">
            {t(track.kind === 'video' ? 'widgets.timeline.hidden' : 'widgets.timeline.muted')}
          </Text>
        ) : null}
      </Text>
      {track.kind === 'video' ? (
        <ToggleIconButton
          checked={track.off}
          icon={EyeIcon}
          label={t('widgets.timeline.hide', name)}
          size="xs"
          onCheckedChange={setOff}
        />
      ) : (
        <>
          <ToggleIconButton
            checked={track.off}
            icon={VolumeXIcon}
            label={t('widgets.timeline.mute', name)}
            size="xs"
            onCheckedChange={setOff}
          />
          <ToggleIconButton
            checked={track.solo}
            icon={HeadphonesIcon}
            label={t('widgets.timeline.solo', name)}
            size="xs"
            onCheckedChange={setSolo}
          />
        </>
      )}
      <ToggleIconButton
        checked={track.locked}
        icon={LockIcon}
        label={t('widgets.timeline.lock', name)}
        size="xs"
        onCheckedChange={setLocked}
      />
    </HStack>
  );
};

const isSameKindAt = (tracks: readonly Track[], track: Track, direction: -1 | 1) => {
  const index = tracks.findIndex((candidate) => candidate.id === track.id);
  return tracks[index + direction]?.kind === track.kind;
};
