import type {
  VideoAspectRatioId,
  VideoConditioningClip,
  VideoReferenceItem,
  VideoSourceClip,
  VideoWidgetValues,
} from '@features/video/core/types';

import { createListCollection, HStack, Stack, Switch, Text } from '@chakra-ui/react';
import {
  AspectRatioPicker,
  GenerationSectionIssuesProvider,
  GenerationSectionPanel,
  GenerationSettingsSection,
  SeedField,
  useIdenticalIterationsStatus,
} from '@features/generation/components';
import {
  getDynamicPromptsConfig,
  getLockedAspectRatioSettings,
  isMainModelConfig,
} from '@features/generation/settings';
import { ensureModelsLoaded, useModelsSelector } from '@features/models';
import {
  getVideoAspectRatioParts,
  getVideoDurationSeconds,
  invertVideoAspectRatioId,
  LTX2_EXTEND_CONTEXT_FRAMES,
  LTX2_NUM_FRAMES_STEP,
  snapLtx2FramesDown,
} from '@features/video/core/dimensions';
import {
  applyReferenceExtendNumFrames,
  canPlaceReferenceExtendAnchor,
  createFrameImageSetter,
  getConditioningClipPatch,
  getInitialVideoPatch,
  getReferencesPatch,
  isConditioningClipExcludingFrames,
  isVideoAspectRatioId,
  isVideoTargetResolution,
  resolveVideoMode,
} from '@features/video/core/settings';
import {
  getAcceleratorLoraChangeResult,
  getAcceleratorToggleResult,
  getH3ModeSwitchSettings,
  getEffectiveVideoModel,
  getEffectiveVideoTiming,
  getVideoDimensions,
  getAutoDurationBounds,
  getVideoExpandPromptSuggestion,
  getVideoModelPolicy,
  getVideoPanelFields,
  isAutoDurationActive,
  isAutoDurationSupportedForMode,
} from '@features/video/core/videoPolicies';
import { getVideoPanelIssueSections, resolveVideoWidgetValues } from '@features/video/core/widgetValues';
import { flushWorkbenchDrafts } from '@platform/react/draftRegistry';
import { useMountEffect } from '@platform/react/useMountEffect';
import { Field, IconButton, Select } from '@platform/ui';
import { Button } from '@platform/ui/Button';
import { ScrubberField } from '@platform/ui/ScrubberField';
import { toaster } from '@platform/ui/toaster';
import { ArrowLeftRightIcon } from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef } from 'react';
import { useTranslation } from 'react-i18next';

import { useRegionBoundVideoUi } from './regionBoundVideoUi';
import { VideoComponentsSection } from './VideoComponentsSection';
import { VideoConceptsSection } from './VideoConceptsSection';
import { VideoConditioningClipField } from './VideoConditioningClipField';
import { VideoPromptFields } from './VideoFormFields';
import { VideoFrameImageField } from './VideoFrameImageField';
import { VideoLengthControls } from './VideoLengthControls';
import { VideoModelField } from './VideoModelField';
import { VideoReferenceListField } from './VideoReferenceListField';
import { VideoSourceClipField } from './VideoSourceClipField';
import {
  type VideoUiAdapter,
  type VideoUiTarget,
  useVideoUi,
  VIDEO_SECTION_IDS,
  VideoUiProvider,
} from './VideoUiContext';

/** Keep section props stable: project patches rerender this widget on every keystroke. */

const SWITCH_CHECKED_PROPS = { bg: 'accent.solid' };

const getAspectRatio = (id: VideoAspectRatioId): number => {
  const { width, height } = getVideoAspectRatioParts(id);
  return width / height;
};

const toTargetResolution = (value: string | undefined): VideoWidgetValues['targetResolution'] | null =>
  isVideoTargetResolution(value) ? value : null;

const DURATION_FORMATTER = new Intl.NumberFormat(undefined, {
  maximumFractionDigits: 2,
  minimumFractionDigits: 1,
});

/** Expose clearing for unsupported media that would otherwise block invocation from a hidden section. */
const StaleMediaStub = ({ label, onClear }: { label: string; onClear: () => void }) => {
  const { t } = useTranslation();

  return (
    <HStack bg="bg.muted" gap="2" justify="space-between" p="2" rounded="md">
      <Text color="fg.muted" fontSize="xs" textWrap="pretty">
        {label}
      </Text>
      <Button flexShrink="0" size="sm" variant="outline" onClick={onClear}>
        {t('widgets.video.clearStaleMedia')}
      </Button>
    </HStack>
  );
};

/** Says which timeline region the panel edits, with the way back to the panel's own values. */
const RegionNotice = ({ region }: { region: NonNullable<VideoUiAdapter['region']> }) => {
  const { i18n, t } = useTranslation();

  return (
    <Stack bg="bg.muted" gap="1" mx="2" mt="2" p="2" rounded="md">
      <HStack gap="2" justify="space-between">
        <Text fontSize="sm" lineClamp={2} minW="0" textWrap="pretty">
          {t('widgets.video.regionEditing', { name: region.name || t('widgets.timeline.region.label') })}
        </Text>
        <Button flexShrink="0" size="sm" variant="outline" onClick={region.release}>
          {t('widgets.video.regionStopEditing')}
        </Button>
      </HStack>
      {region.lost.length > 0 ? (
        <Text color="fg.warning" fontSize="xs" textWrap="pretty">
          {t('widgets.video.regionModelLosses', {
            labels: new Intl.ListFormat(i18n.language, { type: 'conjunction' }).format(
              region.lost.map(({ count, key }) => t(`widgets.video.switchModelLosses.${key}`, { count }))
            ),
          })}
        </Text>
      ) : region.modelMissing ? (
        <Text color="fg.warning" fontSize="xs" textWrap="pretty">
          {t('widgets.video.regionModelMissing')}
        </Text>
      ) : null}
      {region.locked ? (
        <Text color="fg.muted" fontSize="xs" textWrap="pretty">
          {t('widgets.video.regionLocked')}
        </Text>
      ) : null}
      {region.ownChanged ? (
        <Text color="fg.muted" fontSize="xs" textWrap="pretty">
          {t('widgets.video.regionOwnChanged')}
        </Text>
      ) : null}
    </Stack>
  );
};

const VideoPanel = ({ instance }: { instance?: { id: string } }) => {
  const { t } = useTranslation();
  const selection = useVideoUi();
  const models = useModelsSelector((snapshot) => snapshot.models);
  const modelsStatus = useModelsSelector((snapshot) => snapshot.status);
  const { patchValues, pinTarget, projectId, rawValues, readValues } = selection;
  const loadedModels = modelsStatus === 'loaded' ? models : undefined;
  // Resolve only when inputs change; it is expensive and fresh values rerender every section.
  const values = useMemo(() => resolveVideoWidgetValues(rawValues, loadedModels), [loadedModels, rawValues]);
  const policy = useMemo(() => getVideoModelPolicy(values.model ?? undefined, values), [values]);
  const seedStatus = useIdenticalIterationsStatus(values.batchCount, values.seedMode);
  const panelFields = useMemo(() => getVideoPanelFields(values.model ?? undefined, values, policy), [policy, values]);
  // The values Invoke checks, so each section counts what Invoke lists.
  const issueSections = useMemo(
    () => getVideoPanelIssueSections(values, panelFields, loadedModels).map((section) => VIDEO_SECTION_IDS[section]),
    [loadedModels, panelFields, values]
  );
  const dimensions = useMemo(() => getVideoDimensions(values.model ?? undefined, values), [values]);
  // A conditioning clip decides the length (and the rate in the video role); stored values stay underneath.
  const timing = useMemo(() => getEffectiveVideoTiming(values.model ?? undefined, values), [values]);
  // A timeline region's runs set their own length and expand no dynamic prompts.
  const isBound = Boolean(selection.region);
  const autoDurationActive = useMemo(() => !isBound && isAutoDurationActive(values), [isBound, values]);
  const autoDurationBounds = useMemo(() => getAutoDurationBounds(values.model ?? undefined, values), [values]);
  const autoDurationCeiling = useMemo(
    () =>
      autoDurationBounds
        ? {
            frames: autoDurationBounds.maxFrames,
            seconds: autoDurationBounds.maxFrames / autoDurationBounds.fps,
          }
        : null,
    [autoDurationBounds]
  );
  const autoDurationSupported = useMemo(() => !isBound && isAutoDurationSupportedForMode(values), [isBound, values]);
  const extendNewFrames = autoDurationBounds?.maxNewFrames ?? policy.ui.extendContext?.newFrames ?? 0;
  const durationSeconds = getVideoDurationSeconds(
    timing.numFrames,
    // In extend mode the extension inherits the SOURCE clip's frame rate.
    policy.fps.editable ? (values.sourceVideo?.fps ?? timing.fps) : policy.fps.defaultValue
  );

  const patch = useCallback((next: Partial<VideoWidgetValues>) => patchValues(next), [patchValues]);
  const region = Boolean(selection.region);

  const toggleH3Mode = useCallback(
    ({ checked }: { checked: boolean }) => {
      flushWorkbenchDrafts();
      let blocked = false;
      let keyframes = false;
      let removedTurbo = false;
      patchValues((current) => {
        if (
          current.references.length ||
          current.firstFrameImage ||
          current.lastFrameImage ||
          current.sourceVideo ||
          current.h3HybridBaseModel
        ) {
          blocked = true;
          // A region's first and last frames are its keyframes, which only the timeline removes.
          keyframes = region && Boolean(current.firstFrameImage || current.lastFrameImage);
          return {};
        }
        const latest = resolveVideoWidgetValues(current, loadedModels);
        if (latest.model?.base !== 'minimax-h3' || latest.model.format !== 'checkpoint') {
          return {};
        }
        const registered = models.find((item) => item.key === latest.model?.key && item.type === 'main');
        const detected = registered && isMainModelConfig(registered) ? registered : latest.model;
        removedTurbo = latest.acceleratorEnabled;
        const next = getH3ModeSwitchSettings(latest, detected, models, checked);
        return next;
      });
      if (blocked) {
        toaster.create({
          title: t('widgets.video.h3ClearModeInputs'),
          description: t(
            keyframes ? 'widgets.video.h3ClearRegionKeyframes' : 'widgets.video.h3ClearModeInputsDescription'
          ),
          type: 'warning',
        });
      } else if (removedTurbo) {
        toaster.create({
          title: t('widgets.video.settingsAdjusted'),
          description: t('widgets.video.h3TurboRemoved'),
          type: 'info',
        });
      }
    },
    [loadedModels, models, patchValues, region, t]
  );

  // Hidden Activity panels stop syncing and old callbacks target their project; drop writes then to avoid stale lists.
  const referencesRef = useRef({ live: true, projectId, references: values.references });

  useEffect(() => {
    referencesRef.current = { live: true, projectId, references: values.references };

    return () => {
      referencesRef.current = { ...referencesRef.current, live: false };
    };
  }, [projectId, values.references]);

  useMountEffect(() => {
    void ensureModelsLoaded();
  });

  const toggleAccelerator = useCallback(
    (details: { checked: boolean }) => {
      if (!values.model) {
        return;
      }

      const result = getAcceleratorToggleResult(values, values.model, models, details.checked);

      if (result.missingLoras) {
        toaster.create({
          description: t('widgets.video.acceleratorMissingDescription', {
            label: policy.ui.accelerator?.label ?? '',
          }),
          title: t('widgets.video.acceleratorMissing'),
          type: 'warning',
        });
        return;
      }

      patch({ ...result.settings });
    },
    [models, patch, policy.ui.accelerator?.label, t, values]
  );

  const set = useMemo(
    () => ({
      // Matched to a built-in the way the picker matches its tiles.
      aspectRatio: (ratio: number) => {
        const { aspectRatioId } = getLockedAspectRatioSettings(ratio);

        if (isVideoAspectRatioId(aspectRatioId)) {
          patch({ aspectRatioId });
        }
      },
      cfgScale: (cfgScale: number) => patch({ cfgScale }),
      cfgScaleLowNoise: (cfgScaleLowNoise: number) => patch({ cfgScaleLowNoise }),
      audioCfgScale: (audioCfgScale: number) => patch({ audioCfgScale }),
      modalityScale: (modalityScale: number) => patch({ modalityScale }),
      stgScale: (stgScale: number) => patch({ stgScale }),
      fps: (fps: number) => patch({ fps }),
      autoDuration: ({ checked }: { checked: boolean }) => patch({ autoDuration: checked }),
      steps: (steps: number) => patch({ steps }),
      // Snapped to 8k + 1, or the node snaps silently and the panel shows a number the run did not use.
      ltx2ExtendContextFrames: (frames: number) =>
        patch({ ltx2ExtendContextFrames: Math.max(1 + LTX2_NUM_FRAMES_STEP, snapLtx2FramesDown(frames)) }),
      targetResolution: ({ value }: { value: string[] }) => {
        const targetResolution = toTargetResolution(value[0]);

        if (targetResolution) {
          patch({ targetResolution });
        }
      },
    }),
    [patch]
  );

  const swapAspectRatio = useCallback(
    () => patch({ aspectRatioId: invertVideoAspectRatioId(values.aspectRatioId) }),
    [patch, values.aspectRatioId]
  );

  // First frame and initial video share one slot; last frame can accompany either.
  const referenceExtend = Boolean(policy.references?.extend);
  const maxVideoReferences = policy.references?.maxVideos ?? 3;
  const conditioningClip = values.conditioningClip;
  // A drop commits through the setter captured when it began, so it lands in the values shown then (the panel's own or
  // a region's) even if the panel shows others by the time it resolves; what it displaces is read at commit time.
  const dropTarget = useMemo(
    () =>
      pinTarget?.() ?? {
        patchValues: (next: Partial<VideoWidgetValues>) => {
          patch(next);
          return true;
        },
        readValues,
      },
    [patch, pinTarget, readValues]
  );
  const dropPatch = useCallback((next: Partial<VideoWidgetValues>) => void dropTarget.patchValues(next), [dropTarget]);
  const setFirstFrame = useMemo(
    () => createFrameImageSetter('firstFrameImage', dropTarget.readValues, dropPatch),
    [dropPatch, dropTarget]
  );
  const setLastFrame = useMemo(
    () => createFrameImageSetter('lastFrameImage', dropTarget.readValues, dropPatch),
    [dropPatch, dropTarget]
  );
  // Setting a frame is what clears a clip held for its picture, so the frame fields say so beforehand.
  const frameClearsClipText = isConditioningClipExcludingFrames(conditioningClip)
    ? t('widgets.video.frameClearsConditioningClip')
    : undefined;
  // A clip claims a whole modality, and each of those media clears it in turn; the gallery record sets its role.
  const setConditioningClip = useCallback(
    (conditioningClip: VideoConditioningClip | null) => dropPatch(getConditioningClipPatch(conditioningClip)),
    [dropPatch]
  );
  // Rebudget the linked tail with frame count so backend truncation cannot discard its seam end.
  const setNumFrames = useCallback(
    (numFrames: number) =>
      patch(
        referenceExtend && referencesRef.current.live && referencesRef.current.projectId === projectId
          ? { numFrames, references: applyReferenceExtendNumFrames(referencesRef.current.references, numFrames) }
          : { numFrames }
      ),
    // Read committed references through the guarded ref to keep the Frames callback stable; rebudgeting is idempotent.
    [patch, projectId, referenceExtend]
  );
  const setSourceVideo = useCallback(
    (sourceVideo: VideoSourceClip | null) => {
      if (referenceExtend && (!referencesRef.current.live || referencesRef.current.projectId !== projectId)) {
        return;
      }
      const held = dropTarget.readValues();
      const landing = held && resolveVideoWidgetValues(held, loadedModels);
      if (!landing) {
        return;
      }
      const placement = getInitialVideoPatch({
        maxVideos: maxVideoReferences,
        numFrames: landing.numFrames,
        referenceExtend,
        references: landing.references,
        sourceVideo,
      });

      // No tail-reference slot: refuse the drop so the clip is never set without its continuity anchor.
      if (!placement) {
        toaster.create({
          description: t('widgets.video.referenceExtendCapFullDescription'),
          title: t('widgets.video.referenceExtendCapFull'),
          type: 'warning',
        });

        return;
      }
      dropPatch(placement);
    },
    [dropPatch, dropTarget, loadedModels, maxVideoReferences, projectId, referenceExtend, t]
  );
  const setReferences = useCallback(
    (update: (current: VideoReferenceItem[]) => VideoReferenceItem[], target?: VideoUiTarget) => {
      // An add that finishes later lands where it started: false once that region is gone.
      if (target) {
        const current = target.readValues();
        const references = current && resolveVideoWidgetValues(current, loadedModels).references;
        const updated = references && update(references);
        return (
          updated !== null &&
          (updated === references || target.patchValues(getReferencesPatch({ referenceExtend, references: updated })))
        );
      }
      if (!referencesRef.current.live || referencesRef.current.projectId !== projectId) {
        return;
      }
      const updated = update(referencesRef.current.references);

      // A declined/no-op updater must not reach the patch that clears frame slots and dirties the project.
      if (updated === referencesRef.current.references) {
        return;
      }
      patch(getReferencesPatch({ referenceExtend, references: updated }));
    },
    [loadedModels, patch, projectId, referenceExtend]
  );
  const clearReferences = useCallback(() => patch({ references: [] }), [patch]);
  const setLoras = useCallback(
    (update: (current: VideoWidgetValues['loras']) => VideoWidgetValues['loras']) => {
      let notice: Parameters<typeof toaster.create>[0] | undefined;
      patchValues((current) => {
        const loras = update(current.loras);

        if (loras === current.loras) {
          return {};
        }
        // Never enable acceleration from a list edit; only follow a replacement set or restore defaults.
        if (!current.model) {
          return { loras };
        }

        const result = getAcceleratorLoraChangeResult(current, current.model, models, loras);

        if (result.outcome === 'switched') {
          notice = {
            description: t('widgets.video.acceleratorSwitchedDescription', {
              name: result.acceleratorLoras?.map((lora) => lora.name).join(', ') ?? '',
              steps: result.settings.steps,
            }),
            title: t('widgets.video.acceleratorSwitched', {
              label: getVideoModelPolicy(current.model, current).ui.accelerator?.label ?? '',
            }),
            type: 'info',
          };
        } else if (result.outcome === 'disabled') {
          notice = {
            description: t('widgets.video.acceleratorBrokenDescription'),
            title: t('widgets.video.acceleratorBroken'),
            type: 'info',
          };
        }

        return { ...result.settings };
      });

      if (notice) {
        toaster.create(notice);
      }
    },
    [models, patchValues, t]
  );
  const clearFirstFrame = useCallback(() => patch({ firstFrameImage: null }), [patch]);
  const clearLastFrame = useCallback(() => patch({ lastFrameImage: null }), [patch]);
  const clearSourceVideo = useCallback(() => patch({ sourceVideo: null }), [patch]);
  const clearConditioningClip = useCallback(() => patch({ conditioningClip: null }), [patch]);

  const targetResolutionCollection = useMemo(
    () => createListCollection({ items: policy.targetResolutions.map((option) => ({ ...option, value: option.id })) }),
    [policy.targetResolutions]
  );
  // The size line shows the final output, so this says a two-stage preset costs two passes.
  const twoStageHelpText = useMemo(() => {
    const option = policy.targetResolutions.find((entry) => entry.id === values.targetResolution);

    if (option?.stages !== 2 || !dimensions) {
      return undefined;
    }

    return t('widgets.video.twoStageHelp', {
      baseHeight: dimensions.height / 2,
      baseWidth: dimensions.width / 2,
      height: dimensions.height,
      width: dimensions.width,
    });
  }, [dimensions, policy.targetResolutions, t, values.targetResolution]);
  const targetResolutionValue = useMemo(() => [values.targetResolution], [values.targetResolution]);

  const framesSlider = useMemo(
    () =>
      policy.frames.kind === 'grid'
        ? {
            inputMax: policy.frames.max,
            max: policy.frames.max,
            min: policy.frames.min,
            step: policy.frames.step,
          }
        : {
            inputMax: policy.frames.choices[policy.frames.choices.length - 1] ?? 0,
            max: policy.frames.choices[policy.frames.choices.length - 1] ?? 0,
            min: policy.frames.choices[0] ?? 0,
            step:
              policy.frames.choices.length > 1 ? (policy.frames.choices[1] ?? 0) - (policy.frames.choices[0] ?? 0) : 1,
          },
    [policy.frames]
  );

  const hasAdvancedGuidance = policy.ui.audioCfgVisible || policy.ui.stgVisible || policy.ui.modalityVisible;
  const mode = resolveVideoMode(values);
  const supportsFirstFrame = panelFields.has('firstFrame');
  const supportsLastFrame = panelFields.has('lastFrame');
  const promptEnhancer = policy.prompt.enhancer;
  const firstFrameImage = values.firstFrameImage;
  // Memoized for VideoPromptFields' equality check; both inputs keep their identity between patches.
  const expandPromptSuggestion = useMemo(
    () => getVideoExpandPromptSuggestion(promptEnhancer, firstFrameImage),
    [promptEnhancer, firstFrameImage]
  );
  const {
    dynamicPromptsCombinatorial,
    dynamicPromptsEnabled,
    dynamicPromptsMaxPrompts,
    dynamicPromptsResample,
    dynamicPromptsSampleSeed,
    dynamicPromptsSeedBehaviour,
  } = values;
  // Memoized on its fields for the same check: patches recreate `values`.
  const regionOffText = isBound ? t('widgets.video.regionRunsWithout') : undefined;
  const dynamicPrompts = useMemo(
    () => ({
      ...getDynamicPromptsConfig({
        dynamicPromptsCombinatorial,
        dynamicPromptsEnabled,
        dynamicPromptsMaxPrompts,
        dynamicPromptsResample,
        dynamicPromptsSampleSeed,
        dynamicPromptsSeedBehaviour,
      }),
      ...(regionOffText ? { disabledReason: regionOffText, enabled: false } : {}),
    }),
    [
      regionOffText,
      dynamicPromptsCombinatorial,
      dynamicPromptsEnabled,
      dynamicPromptsMaxPrompts,
      dynamicPromptsResample,
      dynamicPromptsSampleSeed,
      dynamicPromptsSeedBehaviour,
    ]
  );
  const supportsReferences = panelFields.has('references');
  const supportsConditioningClip = panelFields.has('conditioningClip');
  const supportsInitialVideo = panelFields.has('initialVideo');
  // The setter's capacity predicate: recalled unflagged references can be adopted without a slot.
  const initialVideoCapBlocked =
    referenceExtend &&
    !canPlaceReferenceExtendAnchor(values.references, values.sourceVideo?.video_name, maxVideoReferences);
  // A clip in the `audio` role does not lock the ratio: its picture is generated.
  const hasConditioningMedia = Boolean(
    values.firstFrameImage || values.lastFrameImage || values.sourceVideo || values.conditioningClip?.role === 'video'
  );
  const otherMediaSet = Boolean(values.sourceVideo || values.references.length > 0);
  // A timeline region's frames are its keyframes, edited on the timeline; its runs take no other media but references.
  const bound = region;
  // A locked region, or one whose missing model would lose what it holds, is shown and not edited.
  const regionReadOnly = Boolean(selection.region?.locked || selection.region?.lost.length);
  const boundFramesText = bound ? t('widgets.video.regionFramesOnTimeline') : undefined;
  const framesSet = Boolean(values.firstFrameImage || values.lastFrameImage);
  const conditioningTrim = values.conditioningClip?.role === 'video' ? values.conditioningClip.trim : undefined;
  const conditioningDerivedText = values.conditioningClip
    ? [
        t(
          values.conditioningClip.role === 'audio'
            ? 'widgets.video.conditioningDerivedAudio'
            : 'widgets.video.conditioningDerivedVideo',
          { fps: timing.fps, frames: timing.numFrames }
        ),
        conditioningTrim &&
          t('widgets.preview.metadataFrameRange', {
            end: conditioningTrim.endFrame,
            start: conditioningTrim.startFrame,
          }),
      ]
        .filter(Boolean)
        .join(' ')
    : undefined;
  const derivedSourceText = dimensions ? t(`widgets.video.dimensionSource.${dimensions.source}`) : undefined;
  // Media determines proportions; the saved preset returns when the media is removed.
  const dimensionSource = dimensions?.source;
  const derivedSourceValueText = useMemo(
    () =>
      dimensionSource && dimensionSource !== 'aspect-ratio' ? (
        <Text as="span" fontSize="md" truncate>
          {t(`widgets.video.dimensionSourceValue.${dimensionSource}`)}
        </Text>
      ) : undefined,
    [dimensionSource, t]
  );
  const derivedSizeText = dimensions
    ? `${t('widgets.video.derivedSize', { height: dimensions.height, width: dimensions.width })}${
        derivedSourceText ? ` — ${derivedSourceText}` : ''
      }`
    : t('widgets.video.derivedSizeUnavailable');
  const fpsLockedForExtend = policy.ui.fpsVisible && mode === 'extend';
  const fpsLocked = !panelFields.has('fps');
  const durationText =
    durationSeconds === null
      ? undefined
      : t('widgets.video.framesDuration', { seconds: DURATION_FORMATTER.format(durationSeconds) });

  return (
    <GenerationSectionPanel id={instance?.id}>
      <GenerationSectionIssuesProvider issueSections={issueSections}>
        <Stack gap="0" minW="0">
          {selection.region ? <RegionNotice region={selection.region} /> : null}
          <Stack gap="0" inert={regionReadOnly} minW="0">
            <Stack gap="1" px="2" pt="3" pb="1">
              <VideoModelField
                keyframesKept={isBound}
                models={models}
                modelsLoaded={modelsStatus === 'loaded'}
                projectId={projectId}
                values={values}
              />
            </Stack>

            {values.model?.base === 'minimax-h3' && values.model.format === 'checkpoint' ? (
              <HStack px="2" py="1" justify="space-between">
                <Text fontSize="sm">
                  {t('widgets.video.h3Mode', {
                    mode: getEffectiveVideoModel(values.model, values).variant === 'ref2va' ? 'Ref2VA' : 'FL2VA',
                    source: values.h3TaskOverride
                      ? t('widgets.video.h3ModeOverride')
                      : t('widgets.video.h3ModeDetected'),
                  })}
                </Text>
                <Switch.Root
                  checked={values.h3TaskOverride !== undefined}
                  disabled={modelsStatus !== 'loaded'}
                  onCheckedChange={toggleH3Mode}
                >
                  <Switch.HiddenInput />
                  <Switch.Control _checked={SWITCH_CHECKED_PROPS}>
                    <Switch.Thumb />
                  </Switch.Control>
                  <Switch.Label>{t('widgets.video.h3SwitchMode')}</Switch.Label>
                </Switch.Root>
              </HStack>
            ) : null}

            <VideoPromptFields
              batchCount={values.batchCount}
              dynamicPrompts={dynamicPrompts}
              expandPromptSuggestion={expandPromptSuggestion}
              isSeedFixed={values.seedMode === 'fixed'}
              loras={values.loras}
              model={values.model}
              negativeHelpText={policy.prompt.negativeHelpTextKey ? t(policy.prompt.negativeHelpTextKey) : undefined}
              negativePrompt={values.negativePrompt}
              negativePromptEnabled={values.negativePromptEnabled}
              negativePromptHeightPx={values.negativePromptHeightPx}
              negativeVisible={policy.prompt.negativeVisible}
              positivePrompt={values.positivePrompt}
              positivePromptHeightPx={values.positivePromptHeightPx}
              projectId={projectId}
              showSyntaxHighlighting={selection.showPromptSyntaxHighlighting}
              onPatchValues={patch}
            />

            {supportsFirstFrame || supportsLastFrame ? (
              <GenerationSettingsSection
                label={t('widgets.video.initialFrames')}
                sectionId={VIDEO_SECTION_IDS.frames}
                defaultOpen
              >
                <Stack gap="2.5">
                  {supportsFirstFrame ? (
                    <Field
                      helpText={
                        bound || values.sourceVideo
                          ? undefined
                          : [t('widgets.video.firstFrameHelp'), frameClearsClipText].filter(Boolean).join(' ')
                      }
                      label={t('widgets.video.firstFrame')}
                    >
                      <VideoFrameImageField
                        disabled={Boolean(values.sourceVideo)}
                        disabledReason={
                          boundFramesText ?? (values.sourceVideo ? t('widgets.video.firstFrameBlocked') : undefined)
                        }
                        dropId="video-first-frame"
                        dropLabel={t('widgets.video.dropFirstFrame')}
                        image={values.firstFrameImage}
                        readOnly={bound}
                        onChange={setFirstFrame}
                      />
                    </Field>
                  ) : null}
                  {supportsLastFrame ? (
                    <Field
                      helpText={
                        bound
                          ? undefined
                          : [
                              values.sourceVideo
                                ? t('widgets.video.lastFrameExtendHelp')
                                : t('widgets.video.lastFrameHelp'),
                              frameClearsClipText,
                            ]
                              .filter(Boolean)
                              .join(' ')
                      }
                      label={t('widgets.video.lastFrame')}
                    >
                      <VideoFrameImageField
                        disabledReason={boundFramesText}
                        dropId="video-last-frame"
                        dropLabel={t('widgets.video.dropLastFrame')}
                        image={values.lastFrameImage}
                        readOnly={bound}
                        onChange={setLastFrame}
                      />
                    </Field>
                  ) : null}
                </Stack>
              </GenerationSettingsSection>
            ) : null}

            {!bound && !supportsFirstFrame && values.firstFrameImage ? (
              <StaleMediaStub label={t('widgets.video.staleFirstFrame')} onClear={clearFirstFrame} />
            ) : null}
            {!bound && !supportsLastFrame && values.lastFrameImage ? (
              <StaleMediaStub label={t('widgets.video.staleLastFrame')} onClear={clearLastFrame} />
            ) : null}
            {!supportsInitialVideo && values.sourceVideo ? (
              <StaleMediaStub label={t('widgets.video.staleSourceVideo')} onClear={clearSourceVideo} />
            ) : null}
            {!supportsReferences && values.references.length > 0 ? (
              <StaleMediaStub label={t('widgets.video.staleReferences')} onClear={clearReferences} />
            ) : null}
            {!supportsConditioningClip && values.conditioningClip ? (
              <StaleMediaStub label={t('widgets.video.staleConditioningClip')} onClear={clearConditioningClip} />
            ) : null}

            {supportsReferences ? (
              <GenerationSettingsSection
                label={t('widgets.video.references')}
                sectionId={VIDEO_SECTION_IDS.references}
                defaultOpen
              >
                <Stack gap="2.5">
                  <VideoReferenceListField
                    maxImages={policy.references?.maxImages ?? 9}
                    maxVideos={policy.references?.maxVideos ?? 3}
                    references={values.references}
                    targetArea={dimensions ? dimensions.width * dimensions.height : null}
                    onChange={setReferences}
                  />
                </Stack>
              </GenerationSettingsSection>
            ) : null}

            {supportsInitialVideo ? (
              <GenerationSettingsSection
                label={t('widgets.video.initialVideo')}
                sectionId={VIDEO_SECTION_IDS.source}
                defaultOpen
              >
                <Stack gap="2.5">
                  {referenceExtend ? (
                    <Text color="fg.muted" fontSize="xs" textWrap="pretty">
                      {t('widgets.video.referenceExtendHelp')}
                    </Text>
                  ) : null}
                  <VideoSourceClipField
                    disabled={bound || Boolean(values.firstFrameImage) || initialVideoCapBlocked}
                    disabledReason={
                      bound
                        ? t('widgets.video.regionSourceVideoBlocked')
                        : values.firstFrameImage
                          ? t('widgets.video.initialVideoBlocked')
                          : initialVideoCapBlocked
                            ? t('widgets.video.initialVideoCapBlocked')
                            : undefined
                    }
                    sourceVideo={values.sourceVideo}
                    onChange={setSourceVideo}
                  />
                  {policy.ui.extendContext ? (
                    <ScrubberField
                      defaultValue={LTX2_EXTEND_CONTEXT_FRAMES}
                      // The join consumes the context from both halves; under auto duration Frames is only a ceiling.
                      helpText={t(
                        autoDurationBounds ? 'widgets.video.extendContextHelpAuto' : 'widgets.video.extendContextHelp',
                        {
                          frames: extendNewFrames,
                          // The continuation plays at the source's rate, not the panel's.
                          seconds: (extendNewFrames / Math.max(1, values.sourceVideo?.fps ?? values.fps)).toFixed(1),
                        }
                      )}
                      inputMax={policy.ui.extendContext.max}
                      label={t('widgets.video.extendContext')}
                      max={policy.ui.extendContext.max}
                      min={policy.ui.extendContext.min}
                      step={policy.ui.extendContext.step}
                      value={policy.ui.extendContext.value}
                      onChange={set.ltx2ExtendContextFrames}
                    />
                  ) : null}
                </Stack>
              </GenerationSettingsSection>
            ) : null}

            {supportsConditioningClip ? (
              <GenerationSettingsSection
                label={t('widgets.video.conditioningClip')}
                sectionId={VIDEO_SECTION_IDS.conditioningClip}
                defaultOpen={Boolean(values.conditioningClip)}
              >
                <Stack gap="2.5">
                  <VideoConditioningClipField
                    conditioningClip={values.conditioningClip}
                    derivedText={conditioningDerivedText}
                    disabled={bound || otherMediaSet}
                    disabledReason={
                      bound
                        ? t('widgets.video.regionConditioningClipBlocked')
                        : otherMediaSet
                          ? t('widgets.video.conditioningClipBlocked')
                          : undefined
                    }
                    pictureRoleDisabledReason={framesSet ? t('widgets.video.conditioningRoleVideoBlocked') : undefined}
                    onChange={setConditioningClip}
                  />
                </Stack>
              </GenerationSettingsSection>
            ) : null}

            <GenerationSettingsSection
              label={t('widgets.video.dimensions')}
              sectionId={VIDEO_SECTION_IDS.dimensions}
              defaultOpen
            >
              <Stack gap="2.5">
                <Field helpText={derivedSizeText} label={t('widgets.video.aspectRatio')}>
                  <HStack gap="1">
                    <AspectRatioPicker
                      disabled={hasConditioningMedia}
                      lockedRatio={getAspectRatio(values.aspectRatioId)}
                      valueText={derivedSourceValueText}
                      onChange={set.aspectRatio}
                    />
                    <IconButton
                      aria-label={t('widgets.video.swapAspectRatio')}
                      disabled={hasConditioningMedia}
                      variant="ghost"
                      onClick={swapAspectRatio}
                    >
                      <ArrowLeftRightIcon />
                    </IconButton>
                  </HStack>
                </Field>
                <Field helpText={twoStageHelpText} label={t('widgets.video.targetResolution')}>
                  <Select
                    collection={targetResolutionCollection}
                    value={targetResolutionValue}
                    onValueChange={set.targetResolution}
                  />
                </Field>
                <VideoLengthControls
                  autoDuration={values.autoDuration}
                  autoDurationActive={autoDurationActive}
                  autoDurationCeiling={autoDurationCeiling}
                  autoDurationDisabledReason={regionOffText}
                  autoDurationSupported={autoDurationSupported}
                  durationText={durationText}
                  framesSlider={framesSlider}
                  hasDurationHead={Boolean(values.ltx2DurationHeadModel)}
                  numFrames={timing.numFrames}
                  numFramesFromClip={timing.numFramesFromClip}
                  onAutoDurationChange={set.autoDuration}
                  onNumFramesChange={setNumFrames}
                />
                {policy.ui.fpsVisible ? (
                  <ScrubberField
                    disabled={fpsLocked}
                    helpText={
                      timing.fpsFromClip
                        ? t('widgets.video.fpsFromClip')
                        : fpsLockedForExtend
                          ? t('widgets.video.fpsExtendLocked')
                          : undefined
                    }
                    inputMax={policy.fps.max}
                    label={t('widgets.video.fps')}
                    max={60}
                    min={policy.fps.min}
                    step={1}
                    value={timing.fps}
                    onChange={set.fps}
                  />
                ) : (
                  <Text color="fg.muted" fontSize="xs">
                    {t('widgets.video.fixedFps', { fps: policy.fps.defaultValue })}
                  </Text>
                )}
              </Stack>
            </GenerationSettingsSection>

            {/* Sampling and variation — how the model renders, not which model it is. */}
            <GenerationSettingsSection
              label={t('widgets.video.render')}
              sectionId={VIDEO_SECTION_IDS.render}
              defaultOpen
              status={seedStatus}
            >
              <Stack gap="2.5">
                {policy.ui.accelerator && values.model ? (
                  <Field
                    helpText={t('widgets.video.acceleratorHelp', {
                      label: policy.ui.accelerator.label,
                      steps: policy.ui.acceleratorSteps ?? policy.ui.accelerator.steps,
                    })}
                    label={t('widgets.video.accelerator', { label: policy.ui.accelerator.label })}
                  >
                    <Switch.Root checked={values.acceleratorEnabled} onCheckedChange={toggleAccelerator}>
                      <Switch.HiddenInput />
                      <Switch.Control _checked={SWITCH_CHECKED_PROPS}>
                        <Switch.Thumb />
                      </Switch.Control>
                    </Switch.Root>
                  </Field>
                ) : null}
                {policy.ui.stepsEditable ? (
                  <ScrubberField
                    defaultValue={policy.defaults.steps}
                    hint="steps"
                    inputMax={500}
                    label={t('widgets.video.steps')}
                    max={100}
                    min={policy.minSteps}
                    step={1}
                    value={values.steps}
                    onChange={set.steps}
                  />
                ) : (
                  <Text color="fg.muted" fontSize="xs">
                    {t('widgets.video.stepsFixed', { steps: policy.defaults.steps })}
                  </Text>
                )}
                {policy.ui.cfgVisible ? (
                  <ScrubberField
                    hint="cfgScale"
                    inputMax={100}
                    label={t('widgets.video.cfg')}
                    max={15}
                    min={1}
                    step={0.1}
                    value={values.cfgScale}
                    onChange={set.cfgScale}
                  />
                ) : null}
                {policy.ui.cfgLowNoiseVisible ? (
                  <ScrubberField
                    helpText={t('widgets.video.cfgLowNoiseHelp')}
                    inputMax={100}
                    label={t('widgets.video.cfgLowNoise')}
                    max={15}
                    min={1}
                    step={0.1}
                    value={values.cfgScaleLowNoise ?? values.cfgScale}
                    onChange={set.cfgScaleLowNoise}
                  />
                ) : null}
                <SeedField
                  batchCount={values.batchCount}
                  label={t('widgets.video.seed')}
                  seed={values.seed}
                  seedMode={values.seedMode}
                  onCommit={patch}
                />
              </Stack>
            </GenerationSettingsSection>

            {hasAdvancedGuidance ? (
              <GenerationSettingsSection
                label={t('widgets.video.advancedGuidance')}
                sectionId={VIDEO_SECTION_IDS.guidance}
              >
                <Stack gap="2.5">
                  {policy.ui.audioCfgVisible ? (
                    <ScrubberField
                      defaultValue={policy.defaults.audioCfgScale ?? undefined}
                      helpText={t('widgets.video.audioCfgHelp')}
                      inputMax={100}
                      label={t('widgets.video.audioCfg')}
                      max={15}
                      min={1}
                      step={0.1}
                      value={values.audioCfgScale ?? policy.defaults.audioCfgScale ?? 1}
                      onChange={set.audioCfgScale}
                    />
                  ) : null}
                  {policy.ui.stgVisible ? (
                    <ScrubberField
                      defaultValue={policy.defaults.stgScale ?? undefined}
                      helpText={t('widgets.video.stgHelp')}
                      inputMax={10}
                      label={t('widgets.video.stg')}
                      max={3}
                      min={0}
                      step={0.1}
                      value={values.stgScale ?? policy.defaults.stgScale ?? 0}
                      onChange={set.stgScale}
                    />
                  ) : null}
                  {policy.ui.modalityVisible ? (
                    <ScrubberField
                      defaultValue={policy.defaults.modalityScale ?? undefined}
                      helpText={t('widgets.video.modalityHelp')}
                      inputMax={10}
                      label={t('widgets.video.modality')}
                      max={5}
                      min={1}
                      step={0.1}
                      value={values.modalityScale ?? policy.defaults.modalityScale ?? 1}
                      onChange={set.modalityScale}
                    />
                  ) : null}
                </Stack>
              </GenerationSettingsSection>
            ) : null}

            <VideoConceptsSection
              projectId={projectId}
              loras={values.loras}
              model={values.model}
              onChangeLoras={setLoras}
            />
            <VideoComponentsSection values={values} onPatch={patch} />
          </Stack>
        </Stack>
      </GenerationSectionIssuesProvider>
    </GenerationSectionPanel>
  );
};

/** `instance` ties the sections to the header's jump menu; a view rendered outside a widget frame has none. */
export const VideoWidgetView = ({ instance }: { instance?: { id: string } }) => {
  // Shows and edits the timeline region handed to the panel, if any, in place of its own values.
  const adapter = useRegionBoundVideoUi(useVideoUi());
  return (
    <VideoUiProvider adapter={adapter}>
      <VideoPanel instance={instance} />
    </VideoUiProvider>
  );
};
