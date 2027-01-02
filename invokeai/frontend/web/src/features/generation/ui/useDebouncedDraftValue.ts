import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';

/**
 * What a refused commit asks for: `retry` keeps the draft pending for the next flush, `revert` shows the source value
 * again. Nothing means the value was taken.
 */
export type DraftCommitResult = 'retry' | 'revert' | void;

interface UseDebouncedDraftValueOptions<Value> {
  value: Value;
  delayMs: number;
  onCommit: (value: Value) => DraftCommitResult;
  isEqual?: (left: Value, right: Value) => boolean;
  flushOnUnmount?: boolean;
  resetKey?: string;
}

interface DebouncedDraftValue<Value> {
  draftValue: Value;
  setDraftValue: (value: Value) => void;
  commitDraftValue: (value: Value) => void;
  replaceDraftValue: (value: Value) => void;
  flushDraftValue: () => void;
  hasPendingDraft: () => boolean;
  /** The draft as of the latest edit, for code that runs after an await and must not act on a stale render. */
  readDraftValue: () => Value;
}

export const useDebouncedDraftValue = <Value>({
  delayMs,
  flushOnUnmount = true,
  isEqual = Object.is,
  onCommit,
  resetKey,
  value,
}: UseDebouncedDraftValueOptions<Value>): DebouncedDraftValue<Value> => {
  const [draftValue, setDraftValueState] = useState(value);
  const draftValueRef = useRef(value);
  const sourceValueRef = useRef(value);
  const resetKeyRef = useRef(resetKey);
  const hasPendingDraftRef = useRef(false);
  const pendingDraftRef = useRef<Value | null>(null);
  const timeoutRef = useRef<number | null>(null);
  const flushOnUnmountRef = useRef(flushOnUnmount);
  const onCommitRef = useRef(onCommit);

  useEffect(() => {
    flushOnUnmountRef.current = flushOnUnmount;
    onCommitRef.current = onCommit;
  });

  // Stable across renders (they act only on refs and state setters), so callers' memos and callbacks hold.
  const actions = useMemo(() => {
    const setDraft = (nextValue: Value) => {
      draftValueRef.current = nextValue;
      setDraftValueState(nextValue);
    };

    const clearPendingCommit = () => {
      if (timeoutRef.current !== null) {
        window.clearTimeout(timeoutRef.current);
        timeoutRef.current = null;
      }
    };

    const clearPendingDraft = () => {
      clearPendingCommit();
      hasPendingDraftRef.current = false;
      pendingDraftRef.current = null;
    };

    const flushDraftValue = () => {
      if (!hasPendingDraftRef.current) {
        return;
      }

      const valueToCommit = pendingDraftRef.current as Value;

      clearPendingDraft();
      const result = onCommitRef.current(valueToCommit);
      if (result === 'retry') {
        hasPendingDraftRef.current = true;
        pendingDraftRef.current = valueToCommit;
      } else if (result === 'revert') {
        setDraft(sourceValueRef.current);
      }
    };

    const setDraftValue = (nextValue: Value) => {
      setDraft(nextValue);
      hasPendingDraftRef.current = true;
      pendingDraftRef.current = nextValue;
      clearPendingCommit();

      timeoutRef.current = window.setTimeout(flushDraftValue, delayMs);
    };

    const commitDraftValue = (nextValue: Value) => {
      clearPendingDraft();
      setDraft(nextValue);
      onCommitRef.current(nextValue);
    };

    const replaceDraftValue = (nextValue: Value) => {
      clearPendingDraft();
      setDraft(nextValue);
    };

    return {
      clearPendingCommit,
      clearPendingDraft,
      commitDraftValue,
      flushDraftValue,
      hasPendingDraft: () => hasPendingDraftRef.current,
      readDraftValue: () => draftValueRef.current,
      replaceDraftValue,
      setDraft,
      setDraftValue,
    };
  }, [delayMs]);
  const { clearPendingCommit, clearPendingDraft, flushDraftValue, setDraft } = actions;

  useLayoutEffect(() => {
    if (resetKeyRef.current !== resetKey) {
      resetKeyRef.current = resetKey;
      clearPendingDraft();
      sourceValueRef.current = value;
      setDraft(value);
      return;
    }

    if (isEqual(sourceValueRef.current, value)) {
      return;
    }

    sourceValueRef.current = value;

    if (!hasPendingDraftRef.current) {
      setDraft(value);
      return;
    }

    if (isEqual(pendingDraftRef.current as Value, value)) {
      clearPendingDraft();
      setDraft(value);
      return;
    }

    clearPendingDraft();
    setDraft(value);
  }, [clearPendingDraft, isEqual, resetKey, setDraft, value]);

  useEffect(
    () => () => {
      clearPendingCommit();

      if (flushOnUnmountRef.current) {
        flushDraftValue();
        return;
      }

      clearPendingDraft();
    },
    [clearPendingCommit, clearPendingDraft, flushDraftValue]
  );

  return {
    commitDraftValue: actions.commitDraftValue,
    draftValue,
    flushDraftValue,
    hasPendingDraft: actions.hasPendingDraft,
    readDraftValue: actions.readDraftValue,
    replaceDraftValue: actions.replaceDraftValue,
    setDraftValue: actions.setDraftValue,
  };
};
