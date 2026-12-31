import type { ModelInstallJob } from '@features/models/core/types';

import { formatBytes } from '@platform/i18n/languages';
import { ManagerQueueProgressBar } from '@platform/ui/ManagerQueue';
import { useTranslation } from 'react-i18next';

import type { InstallByteProgress, InstallRowStatus } from './queueModel';

import { describeEta, isQuantizedCopyJob, STATUS_PRESENTATION } from './queueModel';

const BAR_STATUSES: ReadonlySet<InstallRowStatus> = new Set(['downloading', 'installing', 'queued', 'paused']);

const formatEta = (t: (key: string, options?: Record<string, unknown>) => string, etaSeconds: number) => {
  const eta = describeEta(etaSeconds);

  return t(`models.eta.${eta.unit}`, { count: eta.count });
};

/** Installing has no byte budget: sweep until the backend reports completion. */
export const getInstallProgressValue = (
  progress: InstallByteProgress,
  status: InstallRowStatus,
  job: ModelInstallJob
): number | null =>
  isQuantizedCopyJob(job)
    ? (job.progress ?? (status === 'queued' ? 0 : null))
    : status === 'installing'
      ? null
      : status === 'queued'
        ? 0
        : (progress.ratio ?? 0);

export const InstallProgressBar = ({
  label,
  progress,
  job,
  status,
}: {
  label: string;
  progress: InstallByteProgress;
  job: ModelInstallJob;
  status: InstallRowStatus;
}) => (
  <ManagerQueueProgressBar
    label={label}
    muted={status === 'paused'}
    value={getInstallProgressValue(progress, status, job)}
  />
);

/** One caption per row status, joined with middle dots so the column reads as a single line. */
export const useInstallProgressCaption = ({
  compact = false,
  job,
  progress,
  queuePosition,
  status,
  typeLabel,
}: {
  /** Drop the transfer rate so the caption fits a one-line summary bar. */
  compact?: boolean;
  job: ModelInstallJob;
  progress: InstallByteProgress;
  queuePosition: number | null;
  status: InstallRowStatus;
  typeLabel: string | null;
}): string => {
  const { t } = useTranslation();

  if (isQuantizedCopyJob(job)) {
    const copyStage = job.stage
      ? t(`models.quantizedCopyStage.${job.stage}`, { defaultValue: job.stage })
      : t(STATUS_PRESENTATION[status].labelKey);
    const copyPercent = job.progress === null || job.progress === undefined ? null : Math.round(job.progress * 100);
    const copyParts: (string | null)[] = [];

    if (status === 'queued' && queuePosition !== null) {
      copyParts.push(t('models.queuePosition', { position: queuePosition }));
    }

    if (copyPercent !== null) {
      copyParts.push(t('models.quantizedCopyProgress', { percent: copyPercent, stage: copyStage }));
    } else {
      copyParts.push(copyStage);
    }

    if (copyParts.length > 0) {
      return copyParts.join(' · ');
    }
  }

  const hasTotal = progress.totalBytes > 0;
  const doneOfTotal = `${formatBytes(progress.bytes)} / ${formatBytes(progress.totalBytes)}`;
  const parts: (string | null)[] = [];

  switch (status) {
    case 'downloading':
      if (hasTotal) {
        parts.push(`${Math.round((progress.ratio ?? 0) * 100)}%`, doneOfTotal);
      } else {
        parts.push(t('models.statusDownloading'), formatBytes(progress.bytes));
      }

      parts.push(
        progress.bytesPerSecond !== null && !compact
          ? t('models.transferRate', { rate: formatBytes(progress.bytesPerSecond) })
          : null,
        progress.etaSeconds !== null ? formatEta(t, progress.etaSeconds) : null
      );
      break;
    case 'installing':
      parts.push(t('models.installing'), hasTotal ? formatBytes(progress.totalBytes) : null);
      break;
    case 'queued':
      parts.push(
        t('models.statusWaiting'),
        queuePosition !== null ? t('models.queuePosition', { position: queuePosition }) : null,
        hasTotal ? formatBytes(progress.totalBytes) : null
      );
      break;
    case 'paused':
      parts.push(t('models.statusPaused'), hasTotal ? doneOfTotal : null);
      break;
    case 'installed':
      parts.push(t('common.done'), typeLabel, hasTotal ? formatBytes(progress.totalBytes) : null);
      break;
    case 'unauthorized':
      parts.push(t('models.progressNotStarted'), hasTotal ? formatBytes(progress.totalBytes) : null);
      break;
    case 'failed':
      parts.push(t('models.progressStopped'), t('models.bytesCopied', { bytes: formatBytes(progress.bytes) }));
      break;
    case 'cancelled':
      parts.push(t('models.statusCancelled'), t('models.bytesCopied', { bytes: formatBytes(progress.bytes) }));
      break;
  }

  return parts.filter((part): part is string => part !== null && part !== '').join(' · ');
};

/** Live, waiting, and paused rows carry a bar; settled rows only their caption. */
export const hasInstallProgressBar = (status: InstallRowStatus): boolean => BAR_STATUSES.has(status);
