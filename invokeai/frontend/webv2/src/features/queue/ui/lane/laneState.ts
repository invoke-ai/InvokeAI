import type { QueueHistoryFilter, QueueLaneSection } from '@features/queue/core/lane';

export interface QueueLaneState {
  collapsed: readonly QueueLaneSection[];
  historyFilter: QueueHistoryFilter | null;
}

const SECTIONS: readonly QueueLaneSection[] = ['now', 'next', 'history'];

export const readQueueLaneState = (values: Readonly<Record<string, unknown>> | undefined): QueueLaneState => {
  const collapsed = Array.isArray(values?.collapsed) ? values.collapsed : [];
  const filter = values?.historyFilter;

  return {
    collapsed: SECTIONS.filter((section) => collapsed.includes(section)),
    historyFilter: filter === 'failed' || filter === 'canceled' ? filter : null,
  };
};
