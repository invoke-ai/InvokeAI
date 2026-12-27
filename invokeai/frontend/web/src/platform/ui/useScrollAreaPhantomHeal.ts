import type { RefObject } from 'react';

import { useMountEffect } from '@platform/react/useMountEffect';

type ResizeListener = () => void;

// One observer for every scroll area: lists mount many, and each would otherwise hold its own.
let sharedObserver: ResizeObserver | undefined;
let listenersByElement: WeakMap<Element, Set<ResizeListener>> | undefined;

const observeResize = (element: Element, listener: ResizeListener): (() => void) => {
  listenersByElement ??= new WeakMap();
  const listeners = listenersByElement;
  sharedObserver ??= new ResizeObserver((entries) => {
    for (const entry of entries) {
      listeners.get(entry.target)?.forEach((notify) => notify());
    }
  });
  const observer = sharedObserver;
  let elementListeners = listeners.get(element);

  if (!elementListeners) {
    elementListeners = new Set();
    listeners.set(element, elementListeners);
    observer.observe(element);
  }

  elementListeners.add(listener);

  return () => {
    elementListeners.delete(listener);

    if (elementListeners.size === 0) {
      listeners.delete(element);
      observer.unobserve(element);
    }
  };
};

/**
 * Zag can retain phantom overflow after zero-size/remounted content. Check live viewport nodes and dispatch one no-op
 * scroll to remeasure; listeners must tolerate it.
 */
export const useScrollAreaPhantomHeal = (viewportRef: RefObject<HTMLElement | null>): void => {
  useMountEffect(() => {
    let scrollbar: Element | null = null;

    const hasPhantomScrollbar = (viewport: HTMLElement) => {
      const area = viewport.parentElement;

      if (!scrollbar?.isConnected || scrollbar.parentElement !== area) {
        // Use direct children so nested scrollbars cannot report our overflow state.
        scrollbar = area?.querySelector(':scope > [data-part="scrollbar"]') ?? null;
      }

      if (!scrollbar) {
        return false;
      }

      const phantomY = scrollbar.hasAttribute('data-overflow-y') && viewport.scrollHeight <= viewport.clientHeight;
      const phantomX = scrollbar.hasAttribute('data-overflow-x') && viewport.scrollWidth <= viewport.clientWidth;

      return phantomY || phantomX;
    };

    let disposed = false;
    let observed: HTMLElement | null = null;
    let unobserve: (() => void) | null = null;
    const timers: ReturnType<typeof setTimeout>[] = [];

    // Read the ref each time; presence remounts can invalidate captured nodes.
    const check = () => {
      const viewport = viewportRef.current;

      if (!viewport) {
        return;
      }

      if (viewport !== observed) {
        unobserve?.();
        unobserve = observeResize(viewport, check);
        observed = viewport;
      }

      if (hasPhantomScrollbar(viewport)) {
        viewport.dispatchEvent(new Event('scroll'));
      }
    };

    // A microtask leaves React's effect flush, where a scroll listener calling flushSync is an error, and still lands
    // before the next paint after mount.
    queueMicrotask(() => {
      if (disposed) {
        return;
      }

      check();

      // Zag measured a sized viewport, and the observer covers what follows. A missing or zero-size viewport gets
      // timed checks, which recover missed remounts and rebind the observer to the current node.
      const viewport = viewportRef.current;

      if (viewport && viewport.clientWidth > 0 && viewport.clientHeight > 0) {
        return;
      }

      for (const delay of [64, 250, 600]) {
        timers.push(setTimeout(check, delay));
      }
    });

    return () => {
      disposed = true;
      timers.forEach(clearTimeout);
      unobserve?.();
    };
  });
};
