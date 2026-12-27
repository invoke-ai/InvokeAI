import type { ChangeEvent, CSSProperties, FocusEvent, KeyboardEvent, RefCallback } from 'react';

import { useCallback, useRef, useState } from 'react';

const parseDraft = (draft: string): number | null => {
  const text = draft.trim();
  const parsed = Number(text);

  return text !== '' && Number.isFinite(parsed) ? parsed : null;
};

/** The inline number input a scrubber's value turns into; Enter and blur report what was typed, Escape reports null. */
export const ScrubberValueEditor = ({
  end,
  initialDraft,
  inputRef,
  label,
  onFinish,
  selectAll,
  style,
}: {
  /** Which end of a range this edits. */
  end?: 'end' | 'start';
  initialDraft: string;
  inputRef?: RefCallback<HTMLInputElement>;
  label: string;
  /** `restoreFocus` is false when the blur already chose a destination (Tab, a click). */
  onFinish: (typed: number | null, restoreFocus: boolean) => void;
  selectAll: boolean;
  style?: CSSProperties;
}) => {
  const [draft, setDraft] = useState(initialDraft);
  // Guards the blur that fires while focus returns to the slider.
  const isFinishedRef = useRef(false);
  const finish = useCallback(
    (typed: number | null, restoreFocus: boolean) => {
      if (!isFinishedRef.current) {
        isFinishedRef.current = true;
        onFinish(typed, restoreFocus);
      }
    },
    [onFinish]
  );
  // Focus on attach: the editor mounts in response to the user's own click or keypress.
  const attach = useCallback(
    (input: HTMLInputElement | null) => {
      if (input) {
        input.focus();

        if (selectAll) {
          input.select();
        }
      }

      return inputRef?.(input);
    },
    [inputRef, selectAll]
  );
  const handleChange = useCallback((event: ChangeEvent<HTMLInputElement>) => setDraft(event.target.value), []);
  const handleBlur = useCallback(
    (event: FocusEvent<HTMLInputElement>) => finish(parseDraft(draft), event.relatedTarget === null),
    [draft, finish]
  );
  const handleKeyDown = useCallback(
    (event: KeyboardEvent<HTMLInputElement>) => {
      if (event.key === 'Enter') {
        event.preventDefault();
        finish(parseDraft(draft), true);
      } else if (event.key === 'Escape') {
        event.preventDefault();
        finish(null, true);
      }
    },
    [draft, finish]
  );

  return (
    <input
      ref={attach}
      aria-label={label}
      data-end={end}
      data-part="value"
      inputMode="decimal"
      style={style}
      type="text"
      value={draft}
      onBlur={handleBlur}
      onChange={handleChange}
      onKeyDown={handleKeyDown}
    />
  );
};
