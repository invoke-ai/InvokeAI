import type { GenerateModelConfig } from '@features/generation/contracts';
import type { ModelConfig } from '@features/models';
import type { QueueBatchSummary } from '@features/queue/contracts';
import type { PromptHistoryItem } from '@workbench/projectContracts';
import type { TFunction } from 'i18next';

import { getGalleryBoardLabel, type GalleryBoard, type GalleryImage } from '@features/gallery/contracts';
import { ALL_READABLE_BOARDS_ID, listPaletteImages, listPaletteSemanticImages } from '@features/gallery/paletteSearch';
import { galleryBoardsOptions, imageIndexAvailabilityOptions } from '@features/gallery/queries';
import { focusPositivePrompt } from '@features/generation/react';
import { isGenerateModelSelectable } from '@features/generation/settings';
import { ensureModelsLoaded, getModelBaseLabel, getModelsSnapshot } from '@features/models';
import { describeQueueBatch, extractGenerationMeta } from '@features/queue/contracts';
import { listLibraryWorkflows } from '@features/workflow/paletteSearch';
import { requestLibraryWorkflowLoad } from '@features/workflow/react';
import { queryClient } from '@platform/query/client';
import { isTimestampInRange } from '@platform/search/dateTokens';
import { normalizeServerTimestamp } from '@platform/time/serverTimestamp';
import { absolutizeApiUrl, ApiError } from '@platform/transport/http';

import type { PaletteEntry, PaletteSearchProvider } from './entries';

import { getPaletteContributionKey } from './contributionKey';
import { createTermsMatcher, PaletteSearchUnavailableError } from './entries';
import { getObjectIdentity } from './objectIdentity';

/** Factories receive host-owned workbench callbacks; extension searches adapt to the same provider contract. */

const PROVIDER_PAGE_SIZE = 8;

/** Boards back two providers per keystroke; read through the query cache instead of refetching. */
const loadActiveBoards = (): Promise<GalleryBoard[]> =>
  queryClient.fetchQuery(galleryBoardsOptions({ includeArchived: false }));

export const createWorkflowsProvider = ({
  openWorkflowWidget,
  t,
}: {
  openWorkflowWidget: () => void;
  t: TFunction;
}): PaletteSearchProvider => ({
  contextKey: 'global',
  label: t('commandPalette.providers.workflows'),
  providerKey: getPaletteContributionKey('provider', 'workflows'),
  search: async (query, { signal }) => {
    const [user, defaults] = await Promise.all([
      listLibraryWorkflows({ category: 'user', page: 0, perPage: PROVIDER_PAGE_SIZE, query: query.text, signal }),
      listLibraryWorkflows({ category: 'default', page: 0, perPage: PROVIDER_PAGE_SIZE, query: query.text, signal }),
    ]);

    return [...user.items, ...defaults.items].map<PaletteEntry>((item) => ({
      group: 'Workflows',
      groupLabel: t('commandPalette.groups.workflows'),
      id: `workflow:${item.workflowId}`,
      isPersistentRecent: false,
      keywords: item.tags,
      run: () => {
        openWorkflowWidget();
        requestLibraryWorkflowLoad(item.workflowId, item.name);
      },
      subtitle:
        item.category === 'default'
          ? t('commandPalette.providers.defaultWorkflow')
          : t('commandPalette.providers.workflow'),
      title: item.name,
    }));
  },
});

export const createBoardsProvider = ({
  openGalleryWidget,
  selectBoard,
  t,
}: {
  openGalleryWidget: () => void;
  selectBoard: (boardId: string) => void;
  t: TFunction;
}): PaletteSearchProvider => ({
  contextKey: 'global',
  label: t('commandPalette.groups.boards'),
  providerKey: getPaletteContributionKey('provider', 'boards'),
  supportsCreatedAtRange: true,
  search: async (query, { signal }) => {
    const boards = await loadActiveBoards();
    const matchesQuery = createTermsMatcher(query.text);

    signal.throwIfAborted();

    return boards
      .filter(
        (board: GalleryBoard) =>
          matchesQuery(getGalleryBoardLabel(board, t)) &&
          // Boards without a creation date (uncategorized, date virtual boards) are excluded only while a date range is
          // active.
          (query.range === undefined || isTimestampInRange(board.createdAt ?? '', query.range))
      )
      .map<PaletteEntry>((board) => ({
        group: 'Boards',
        groupLabel: t('commandPalette.groups.boards'),
        id: `board:${board.id}`,
        isPersistentRecent: false,
        run: () => {
          openGalleryWidget();
          selectBoard(board.id);
        },
        subtitle: t('commandPalette.providers.boardSubtitle', { count: board.imageCount }),
        title: getGalleryBoardLabel(board, t),
      }));
  },
});

export const createPromptHistoryProvider = ({
  openGenerateWidget,
  projectId,
  promptHistory,
  recallPrompt,
  t,
}: {
  openGenerateWidget: () => void;
  projectId: string;
  promptHistory: readonly PromptHistoryItem[];
  recallPrompt: (item: PromptHistoryItem) => void;
  t: TFunction;
}): PaletteSearchProvider => ({
  contextKey: `${projectId}:${getObjectIdentity(promptHistory, 'history')}`,
  label: t('commandPalette.providers.promptHistory'),
  providerKey: getPaletteContributionKey('provider', 'prompt-history'),
  search: (query, { signal }) => {
    signal.throwIfAborted();
    const seen = new Set<string>();
    const entries: PaletteEntry[] = [];
    const matchesQuery = createTermsMatcher(query.text);

    for (const [index, item] of promptHistory.entries()) {
      const dedupeKey = `${item.positivePrompt}\n${item.negativePrompt ?? ''}`;

      // Prompt history items carry no timestamp, so this provider is text-only (not range-capable); it never sees
      // pure-date queries.
      if (seen.has(dedupeKey) || !matchesQuery(`${item.positivePrompt} ${item.negativePrompt ?? ''}`)) {
        continue;
      }

      seen.add(dedupeKey);
      entries.push({
        group: 'Prompt history',
        groupLabel: t('commandPalette.groups.promptHistory'),
        id: `prompt:${index}`,
        isPersistentRecent: false,
        run: () => {
          openGenerateWidget();
          recallPrompt(item);
          window.requestAnimationFrame(() => focusPositivePrompt());
        },
        subtitle: item.negativePrompt ? `− ${item.negativePrompt}` : undefined,
        title: item.positivePrompt,
      });
    }

    signal.throwIfAborted();
    return entries;
  },
});

/** Picking a model switches Generate to it the way the model picker does, then opens the widget. */
export const createModelsProvider = ({
  openGenerateWidget,
  openModelManager,
  selectModel,
  t,
}: {
  openGenerateWidget: () => void;
  openModelManager: () => void;
  selectModel: (model: GenerateModelConfig, models: readonly ModelConfig[]) => void;
  t: TFunction;
}): PaletteSearchProvider => ({
  contextKey: 'global',
  label: t('commandPalette.providers.models'),
  providerKey: getPaletteContributionKey('provider', 'models'),
  search: async (query, { signal }) => {
    signal.throwIfAborted();
    await ensureModelsLoaded();
    signal.throwIfAborted();
    const snapshot = getModelsSnapshot();
    const models = snapshot.status === 'loaded' ? snapshot.models : [];
    const matchesQuery = createTermsMatcher(query.text);

    return models
      .filter(isGenerateModelSelectable)
      .filter((model) => matchesQuery(`${model.name} ${model.base}`))
      .map<PaletteEntry>((model) => ({
        group: 'Models',
        groupLabel: t('commandPalette.groups.models'),
        id: `model:${model.key}`,
        isPersistentRecent: false,
        keywords: model.base,
        run: () => {
          selectModel(model, models);
          openGenerateWidget();
        },
        secondary: { label: t('commandPalette.actions.openModelManager'), run: openModelManager },
        subtitle: getModelBaseLabel(model.base),
        title: model.name,
      }));
  },
});

/** The lane section a batch was found in, as a status word. */
export type QueueBatchSearchSection = 'history' | 'next' | 'now';

const getBatchStatus = (
  { counts }: QueueBatchSummary,
  section: QueueBatchSearchSection
): 'canceled' | 'completed' | 'failed' | 'in_progress' | 'pending' =>
  section === 'now'
    ? 'in_progress'
    : section === 'next'
      ? 'pending'
      : counts.failed > 0
        ? 'failed'
        : counts.completed === 0 && counts.canceled > 0
          ? 'canceled'
          : 'completed';

export const createQueueBatchesProvider = ({
  contextKey,
  loadBatches,
  openQueueWidget,
  revealBatch,
  t,
}: {
  contextKey: string;
  loadBatches: () => Promise<{ batch: QueueBatchSummary; section: QueueBatchSearchSection }[]>;
  openQueueWidget: () => void;
  revealBatch: (batchId: string) => void;
  t: TFunction;
}): PaletteSearchProvider => ({
  contextKey,
  label: t('commandPalette.providers.queueBatches'),
  providerKey: getPaletteContributionKey('provider', 'queue-items'),
  supportsCreatedAtRange: true,
  search: async (query, { signal }) => {
    // The batches already loaded, or a first page of each section, with no server-side text search: filtered here.
    signal.throwIfAborted();
    const batches = await loadBatches();
    const matchesQuery = createTermsMatcher(query.text);
    signal.throwIfAborted();

    return batches
      .map(({ batch, section }) => {
        const { title } = describeQueueBatch(batch);
        const meta = extractGenerationMeta({ fieldValues: batch.sampleFieldValues });
        const status = t(`commandPalette.queueStatuses.${getBatchStatus(batch, section)}`);

        return { batch, meta, status, title: title.kind === 'none' ? null : title.text };
      })
      .filter(
        ({ batch, meta, status, title }) =>
          matchesQuery(
            `${title ?? ''} ${meta.positivePrompt ?? ''} ${meta.negativePrompt ?? ''} ${status} ${batch.userDisplayName ?? ''}`
          ) &&
          (query.range === undefined || isTimestampInRange(batch.createdAt, query.range))
      )
      .map<PaletteEntry>(({ batch, status, title }) => {
        const image = batch.resultPreview.refs.find((ref) => ref.kind === 'image');

        return {
          group: 'Queue batches',
          groupLabel: t('commandPalette.groups.queueBatches'),
          id: `queue-batch:${batch.batchId}`,
          isPersistentRecent: false,
          run: () => {
            openQueueWidget();
            revealBatch(batch.batchId);
          },
          subtitle: status,
          thumbnailUrl: image
            ? absolutizeApiUrl(`/api/v1/images/i/${encodeURIComponent(image.name)}/thumbnail`)
            : undefined,
          title: title ?? t('commandPalette.providers.noTitle'),
        };
      });
  },
});

interface ImageEntryDeps {
  openPreviewWidget: () => void;
  /** Shows the image in its own board with the gallery's filters cleared. */
  revealImage: (image: GalleryImage) => void;
  selectImage: (image: GalleryImage) => void;
  locale?: string;
  t: TFunction;
}

/** Opening previews the image; the secondary action reveals it in its board. */
const createImageEntryMapper = ({ locale, openPreviewWidget, revealImage, selectImage, t }: ImageEntryDeps) => {
  const titleFormatter = new Intl.DateTimeFormat(locale, {
    day: 'numeric',
    hour: 'numeric',
    minute: 'numeric',
    month: 'short',
  });

  return (images: readonly GalleryImage[], boards: readonly GalleryBoard[], idPrefix: string): PaletteEntry[] => {
    const boardNames = new Map(boards.map((board) => [board.id, getGalleryBoardLabel(board, t)] as const));

    // Use date and time to distinguish promptless images generated on the same day.
    return images.map<PaletteEntry>((image) => {
      const createdAt = new Date(normalizeServerTimestamp(image.createdAt ?? image.queuedAt));

      return {
        group: 'Images',
        groupLabel: t('commandPalette.groups.images'),
        id: `${idPrefix}:${image.imageName}`,
        isPersistentRecent: false,
        run: () => {
          openPreviewWidget();
          selectImage(image);
        },
        secondary: {
          label: t('commandPalette.actions.revealInGallery'),
          run: () => revealImage(image),
        },
        subtitle: `${boardNames.get(image.boardId) ?? t('commandPalette.providers.uncategorized')} · ${image.width}×${image.height}`,
        thumbnailUrl: image.thumbnailUrl,
        title: Number.isNaN(createdAt.getTime()) ? image.imageName : titleFormatter.format(createdAt),
      };
    });
  };
};

export const createImagesProvider = (deps: ImageEntryDeps): PaletteSearchProvider => {
  const toEntries = createImageEntryMapper(deps);

  return {
    contextKey: 'global',
    label: deps.t('commandPalette.providers.images'),
    providerKey: getPaletteContributionKey('provider', 'images'),
    supportsCreatedAtRange: true,
    search: async (query, { signal }) => {
      // Search the explicit all-readable scope.
      const [page, boards] = await Promise.all([
        listPaletteImages({
          boardId: ALL_READABLE_BOARDS_ID,
          createdFrom: query.range?.from,
          createdTo: query.range?.to,
          galleryView: 'images',
          limit: 20,
          searchTerm: query.text,
          signal,
        }),
        loadActiveBoards(),
      ]);

      return toEntries(page.images, boards, 'image');
    },
  };
};

/** Ranks images by meaning; scoped-only, since each search runs the server's text encoder. */
export const createSemanticImagesProvider = (deps: ImageEntryDeps): PaletteSearchProvider => {
  const toEntries = createImageEntryMapper(deps);

  return {
    contextKey: 'global',
    label: deps.t('commandPalette.providers.semanticImages'),
    providerKey: getPaletteContributionKey('provider', 'semantic-images'),
    scopedOnly: true,
    search: async (query, { signal }) => {
      const text = query.text.trim();

      if (!text || (await queryClient.fetchQuery(imageIndexAvailabilityOptions())).state !== 'ready') {
        return [];
      }

      const searched = listPaletteSemanticImages({ limit: 20, query: text, signal }).catch((error: unknown) => {
        // 409: the index can't embed text, typically a model without a usable text encoder.
        if (error instanceof ApiError && error.status === 409) {
          throw new PaletteSearchUnavailableError(deps.t('commandPalette.states.semanticTextUnavailable'));
        }

        throw error;
      });
      const [images, boards] = await Promise.all([searched, loadActiveBoards()]);

      return toEntries(images, boards, 'semantic-image');
    },
  };
};
