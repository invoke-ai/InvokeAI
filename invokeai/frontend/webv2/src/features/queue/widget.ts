/** Queue-owned deferred widget slots; Workbench supplies the manifest adapter. */
export const loadQueueWidgetImplementation = () =>
  import('./ui').then((module) => ({
    headerActions: module.QueueLaneHeaderActions,
    headerLabel: module.QueueLaneHeaderLabel,
    headerMenu: module.QueueLaneHeaderMenu,
    view: module.QueueWidgetView,
  }));

export const loadQueueWidgetHost = () => import('./ui/QueueDataRuntime').then((module) => module.QueueDataRuntime);

/** The lane's collapsed sections and history filter; the lane reads them back with `readQueueLaneState`. */
export const createQueueWidgetState = () => ({ collapsed: [], historyFilter: null });
