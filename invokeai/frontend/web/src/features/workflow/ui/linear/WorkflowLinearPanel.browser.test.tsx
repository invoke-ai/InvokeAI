import type * as DndKitCoreModule from '@dnd-kit/core';
import type { InvocationTemplate, ProjectGraphState, WorkflowInvocationNode } from '@features/workflow/contracts';
import type { WorkflowUiAdapter } from '@features/workflow/react';
import type { ProjectGraphAction } from '@features/workflow/utility';

import { ChakraProvider } from '@chakra-ui/react';
import { useDroppable } from '@dnd-kit/core';
import { WorkflowUiProvider } from '@features/workflow/react';
import {
  buildConnectorNode,
  buildInvocationNode,
  createProjectGraph,
  projectGraphReducer,
} from '@features/workflow/utility';
import { system } from '@theme/system';
import { createInstance } from 'i18next';
import { act, useCallback, useMemo, useState } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider } from 'react-i18next';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { userEvent } from 'vitest/browser';

import { formEdgeDroppableId } from './formBuilderDnd';
import { FormBuilderTab } from './FormBuilderTab';
import { LinearFormView } from './LinearFormView';
import { PanelModeToggle } from './WorkflowLinearPanel';

const TEST_PROJECT_PORT = {
  getSnapshot: () => ({ id: 'project-1', workflowValues: {} }),
  subscribe: () => () => undefined,
};

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

// Probe renders through a passthrough hook spy; compiler memoization can skip pure helper calls apart from renders.
vi.mock('@dnd-kit/core', async (importOriginal) => {
  const actual = await importOriginal<typeof DndKitCoreModule>();

  return { ...actual, useDroppable: vi.fn(actual.useDroppable) };
});

const entryInput = (
  name: string,
  title: string,
  typeName: string,
  required = true
): InvocationTemplate['inputs'][string] => ({
  default: undefined,
  description: '',
  exclusiveMaximum: null,
  exclusiveMinimum: null,
  fieldKind: 'input',
  input: 'any',
  maximum: null,
  minimum: null,
  multipleOf: null,
  name,
  options: null,
  required,
  title,
  type: { batch: false, cardinality: 'SINGLE', name: typeName },
  uiChoiceLabels: null,
  uiComponent: null,
  uiHidden: false,
  uiModelBase: null,
  uiModelFormat: null,
  uiModelType: null,
  uiOrder: null,
});
const entryTemplate: InvocationTemplate = {
  category: 'test',
  classification: 'stable',
  description: '',
  inputs: {
    prompt: entryInput('prompt', 'Prompt', 'StringField'),
    scale: entryInput('scale', 'Scale', 'FloatField', false),
    seed: entryInput('seed', 'Seed', 'IntegerField', false),
    sizes: {
      ...entryInput('sizes', 'Sizes', 'IntegerField'),
      minimum: 1,
      type: { batch: false, cardinality: 'COLLECTION', name: 'IntegerField' },
    },
    steps: entryInput('steps', 'Steps', 'IntegerField'),
    weight: entryInput('weight', 'Weight', 'FloatField'),
  },
  nodePack: 'invokeai',
  outputType: 'test',
  outputs: {},
  tags: [],
  title: 'Entry',
  type: 'entry',
  useCache: true,
  version: '1.0.0',
};

const pictureTemplate: InvocationTemplate = {
  ...entryTemplate,
  inputs: {},
  outputs: {
    image: {
      description: '',
      name: 'image',
      title: 'Image',
      type: { batch: false, cardinality: 'SINGLE', name: 'ImageField' },
    },
  },
  title: 'Picture',
  type: 'picture',
};

const flagTemplate: InvocationTemplate = {
  ...entryTemplate,
  inputs: { value: entryInput('value', 'Value', 'BooleanField') },
  title: 'Flag',
  type: 'flag',
};

vi.mock('@features/workflow/react', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  useInvocationTemplatesSelector: (selector: (snapshot: unknown) => unknown) =>
    selector({
      error: null,
      status: 'loaded',
      templates: { entry: entryTemplate, flag: flagTemplate, picture: pictureTemplate },
    }),
}));

const i18n = createInstance();
await i18n.init({
  interpolation: { escapeValue: false },
  lng: 'en',
  resources: { en: { translation: await fetch('/locales/en.json').then((response) => response.json()) } },
});

describe('Workflow Linear panel mode toggle', () => {
  let host: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    host = document.createElement('div');
    document.body.append(host);
    root = createRoot(host);
  });

  afterEach(async () => {
    await act(() => root.unmount());
    host.remove();
  });

  const renderToggle = async () => {
    const Harness = () => {
      const [mode, setMode] = useState<'view' | 'edit'>('view');
      return <PanelModeToggle mode={mode} onChange={setMode} />;
    };

    await act(() => {
      root.render(
        <ChakraProvider value={system}>
          <Harness />
        </ChakraProvider>
      );
    });

    return [...host.querySelectorAll<HTMLButtonElement>('[role="tab"]')];
  };

  const selection = (tabs: HTMLButtonElement[]) => tabs.map((tab) => tab.getAttribute('aria-selected'));

  it('exposes View and Edit as a labelled tablist and activates them with pointer and arrow keys', async () => {
    const tabs = await renderToggle();

    expect(tabs).toHaveLength(2);
    expect(host.querySelector('[role="tablist"]')?.getAttribute('aria-label')).toBeTruthy();
    expect(selection(tabs)).toEqual(['true', 'false']);
    expect(
      tabs
        .map((tab) => tab.getAttribute('aria-controls'))
        .filter((id): id is string => id !== null)
        .map((id) => document.getElementById(id))
    ).not.toContain(null);

    await act(() => userEvent.click(tabs[1]!));
    expect(selection(tabs)).toEqual(['false', 'true']);

    tabs[1]?.focus();
    await act(() => userEvent.keyboard('{ArrowLeft}'));
    expect(selection(tabs)).toEqual(['true', 'false']);

    await act(() => userEvent.keyboard('{ArrowRight}'));
    expect(selection(tabs)).toEqual(['false', 'true']);
  });
});

describe('Form builder drag and drop (dnd-kit)', () => {
  let host: HTMLDivElement;
  let root: Root;
  const HEADING = i18n.t('widgets.workflow.formBuilder.elements.heading');
  const DIVIDER = i18n.t('widgets.workflow.formBuilder.elements.divider');
  const COLUMN_CONTAINER = i18n.t('widgets.workflow.formBuilder.elements.containerColumn');
  const EMPTY_CONTAINER_HINT = i18n.t('widgets.workflow.formBuilder.containerEmpty');

  beforeEach(() => {
    host = document.createElement('div');
    host.style.width = '480px';
    document.body.append(host);
    root = createRoot(host);
  });

  afterEach(async () => {
    await act(() => root.unmount());
    host.remove();
  });

  const buildInitialGraph = (): ProjectGraphState => {
    let doc = createProjectGraph('form-dnd-test');

    doc = projectGraphReducer(doc, { content: 'Field A', elementType: 'heading', type: 'addFormElement' });
    doc = projectGraphReducer(doc, { elementType: 'divider', type: 'addFormElement' });
    doc = projectGraphReducer(doc, { elementType: 'container', layout: 'column', type: 'addFormElement' });

    return doc;
  };

  const Harness = ({ initialGraph }: { initialGraph: ProjectGraphState }) => {
    const [projectGraph, setProjectGraph] = useState(initialGraph);
    const editGraph = useCallback((action: ProjectGraphAction) => {
      setProjectGraph((current) => projectGraphReducer(current, action));
    }, []);
    const adapter = useMemo(
      () =>
        ({
          commands: { editGraph, redo: () => undefined, undo: () => undefined },
          project: TEST_PROJECT_PORT,
          widgets: { open: () => undefined, patchValues: () => undefined },
        }) as unknown as WorkflowUiAdapter,
      [editGraph]
    );

    return (
      <I18nextProvider i18n={i18n}>
        <WorkflowUiProvider adapter={adapter}>
          <FormBuilderTab projectGraph={projectGraph} />
        </WorkflowUiProvider>
      </I18nextProvider>
    );
  };

  const renderHarness = async (initialGraph: ProjectGraphState = buildInitialGraph()): Promise<void> => {
    await act(() => {
      root.render(
        <ChakraProvider value={system}>
          <Harness initialGraph={initialGraph} />
        </ChakraProvider>
      );
    });
  };

  const titleBarFor = (title: string): HTMLElement => {
    const leaf = [...host.querySelectorAll<HTMLElement>('*')].find(
      (element) => element.children.length === 0 && element.textContent?.trim() === title
    );

    if (!leaf?.parentElement) {
      throw new Error(`title bar not found for "${title}"`);
    }

    return leaf.parentElement;
  };

  const cardContentFor = (title: string): HTMLElement => {
    const chrome = titleBarFor(title).parentElement;
    const content = chrome?.lastElementChild;

    if (!(content instanceof HTMLElement)) {
      throw new TypeError(`card content not found for "${title}"`);
    }

    return content;
  };

  const pointer = (type: string, target: EventTarget, clientX: number, clientY: number): void => {
    target.dispatchEvent(
      new PointerEvent(type, { bubbles: true, button: 0, clientX, clientY, isPrimary: true, pointerId: 1 })
    );
  };

  const key = (target: EventTarget, code: string): void => {
    target.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, cancelable: true, code }));
  };

  // Re-measuring and sensor activation run on rAF, so each step needs a real tick; a bare `act()` leaves `over` stale.
  const interact = (action: () => void): Promise<void> =>
    act(async () => {
      action();
      await new Promise<void>((resolve) => {
        globalThis.setTimeout(resolve, 50);
      });
    });

  /** Drags `sourceTitle`'s title bar to `(x, y)` with a >4px jitter move first to arm the PointerSensor. */
  const dragTo = async (sourceTitle: string, x: number, y: number): Promise<void> => {
    const handle = titleBarFor(sourceTitle);
    const startRect = handle.getBoundingClientRect();
    const startX = startRect.left + startRect.width / 2;
    const startY = startRect.top + startRect.height / 2;

    await interact(() => pointer('pointerdown', handle, startX, startY));
    await interact(() => pointer('pointermove', handle.ownerDocument, startX + 8, startY));
    await interact(() => pointer('pointermove', handle.ownerDocument, x, y));
    // The remeasure lands a tick after its move, so a no-op settle move reruns collision detection on current rects.
    await interact(() => pointer('pointermove', handle.ownerDocument, x, y + 1));
    await interact(() => pointer('pointerup', handle.ownerDocument, x, y + 1));
  };

  /** Keyboard drag uses Space/arrows/Space and a net-zero settle nudge for delayed measurement. */
  const dragToWithKeyboard = async (sourceTitle: string, targetCenterY: number): Promise<void> => {
    const handle = titleBarFor(sourceTitle);
    const startRect = handle.getBoundingClientRect();
    const startCenterY = startRect.top + startRect.height / 2;
    const direction = targetCenterY >= startCenterY ? 'ArrowDown' : 'ArrowUp';
    const opposite = direction === 'ArrowDown' ? 'ArrowUp' : 'ArrowDown';
    const steps = Math.round(Math.abs(targetCenterY - startCenterY) / 25);

    handle.focus();
    expect(handle.ownerDocument.activeElement).toBe(handle);

    await interact(() => key(handle, 'Space'));

    for (let step = 0; step < steps; step++) {
      await interact(() => key(handle, direction));
    }
    await interact(() => key(handle, direction));
    await interact(() => key(handle, opposite));

    await interact(() => key(handle, 'Space'));
  };

  it('keeps dragging alive after a field is dropped into a container', async () => {
    await renderHarness();

    const emptyHint = [...host.querySelectorAll<HTMLElement>('*')].find(
      (element) => element.textContent === EMPTY_CONTAINER_HINT
    );

    expect(emptyHint).toBeDefined();

    const dropZoneRect = emptyHint!.getBoundingClientRect();

    await dragTo(HEADING, dropZoneRect.left + dropZoneRect.width / 2, dropZoneRect.top + dropZoneRect.height / 2);

    const containerContent = cardContentFor(COLUMN_CONTAINER);

    expect(containerContent.textContent).toContain(HEADING);
    expect(containerContent.textContent).not.toContain(EMPTY_CONTAINER_HINT);

    const headingCardRect = titleBarFor(HEADING).parentElement!.getBoundingClientRect();

    await dragTo(DIVIDER, headingCardRect.left + headingCardRect.width / 2, headingCardRect.bottom - 2);

    const containerContentAfter = cardContentFor(COLUMN_CONTAINER);

    expect(containerContentAfter.textContent).toContain(HEADING);
    expect(containerContentAfter.textContent).toContain(DIVIDER);

    const opacities = [...host.querySelectorAll<HTMLElement>('*')].map((element) => getComputedStyle(element).opacity);

    expect(opacities).not.toContain('0.4');
  });

  it('moves a form element into a container with the keyboard', async () => {
    await renderHarness();

    const emptyHint = [...host.querySelectorAll<HTMLElement>('*')].find(
      (element) => element.textContent === EMPTY_CONTAINER_HINT
    );

    expect(emptyHint).toBeDefined();

    const dropZoneRect = emptyHint!.getBoundingClientRect();

    await dragToWithKeyboard(HEADING, dropZoneRect.top + dropZoneRect.height / 2);

    const containerContent = cardContentFor(COLUMN_CONTAINER);

    expect(containerContent.textContent).toContain(HEADING);
    expect(containerContent.textContent).not.toContain(EMPTY_CONTAINER_HINT);
  });

  it('reorders a form element above a sibling with the keyboard', async () => {
    await renderHarness();

    const headingCardRect = titleBarFor(HEADING).parentElement!.getBoundingClientRect();

    await dragToWithKeyboard(DIVIDER, headingCardRect.top + headingCardRect.height * 0.25);

    const leafElements = [...host.querySelectorAll<HTMLElement>('*')].filter(
      (element) => element.children.length === 0
    );
    const dividerIndex = leafElements.findIndex((element) => element.textContent?.trim() === DIVIDER);
    const headingIndex = leafElements.findIndex((element) => element.textContent?.trim() === HEADING);

    expect(dividerIndex).toBeGreaterThanOrEqual(0);
    expect(headingIndex).toBeGreaterThanOrEqual(0);
    expect(dividerIndex).toBeLessThan(headingIndex);
  });

  it('does not re-render an unrelated card on a drag-move that only changes the drop target', async () => {
    const initialGraph = buildInitialGraph();
    const dividerId = Object.values(initialGraph.form.elements).find((element) => element.type === 'divider')!.id;
    const dividerDroppableId = formEdgeDroppableId(dividerId);

    await renderHarness(initialGraph);

    const emptyHint = [...host.querySelectorAll<HTMLElement>('*')].find(
      (element) => element.textContent === EMPTY_CONTAINER_HINT
    );

    expect(emptyHint).toBeDefined();

    const dropZoneRect = emptyHint!.getBoundingClientRect();
    const midX = dropZoneRect.left + dropZoneRect.width / 2;
    const midY = dropZoneRect.top + dropZoneRect.height / 2;

    const handle = titleBarFor(HEADING);
    const startRect = handle.getBoundingClientRect();
    const startX = startRect.left + startRect.width / 2;
    const startY = startRect.top + startRect.height / 2;

    await interact(() => pointer('pointerdown', handle, startX, startY));
    await interact(() => pointer('pointermove', handle.ownerDocument, startX + 8, startY));
    await interact(() => pointer('pointermove', handle.ownerDocument, midX, midY));
    await interact(() => pointer('pointermove', handle.ownerDocument, midX, midY + 1));
    vi.mocked(useDroppable).mockClear();

    await interact(() => pointer('pointermove', handle.ownerDocument, midX, midY + 2));
    await interact(() => pointer('pointermove', handle.ownerDocument, midX, midY + 3));

    const dividerCardRerendered = vi
      .mocked(useDroppable)
      .mock.calls.some(([options]) => options.id === dividerDroppableId);

    expect(dividerCardRerendered).toBe(false);

    await interact(() => pointer('pointerup', handle.ownerDocument, midX, midY + 3));
  });
});

describe('Linear form field entry', () => {
  let host: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    host = document.createElement('div');
    host.style.width = '320px';
    document.body.append(host);
    root = createRoot(host);
  });

  afterEach(async () => {
    await act(() => root.unmount());
    host.remove();
  });

  const entryNode: WorkflowInvocationNode = {
    data: {
      inputs: {
        prompt: { label: '', name: 'prompt', value: 'hello world' },
        scale: { label: '', name: 'scale', value: 1.5 },
        sizes: { label: '', name: 'sizes', value: [4, 8] },
        steps: { label: '', name: 'steps', value: 20 },
        weight: { label: '', name: 'weight', value: 0.5 },
      },
      isIntermediate: true,
      isOpen: true,
      label: '',
      nodePack: 'invokeai',
      notes: '',
      type: 'entry',
      useCache: true,
      version: '1.0.0',
    },
    id: 'entry-node',
    position: { x: 0, y: 0 },
    type: 'invocation',
  };

  const buildGraph = (): ProjectGraphState => {
    let doc = projectGraphReducer(createProjectGraph('linear-entry-test'), { node: entryNode, type: 'addNode' });

    for (const fieldName of Object.keys(entryTemplate.inputs)) {
      doc = projectGraphReducer(doc, { fieldIdentifier: { fieldName, nodeId: entryNode.id }, type: 'exposeField' });
    }

    return doc;
  };

  const renderForm = async () => {
    let latest = buildGraph();
    const Harness = () => {
      const [projectGraph, setProjectGraph] = useState(latest);
      const editGraph = useCallback((action: ProjectGraphAction) => {
        setProjectGraph((current) => {
          latest = projectGraphReducer(current, action);
          return latest;
        });
      }, []);
      const adapter = useMemo(
        () =>
          ({
            commands: { editGraph, redo: vi.fn(), undo: vi.fn() },
            project: TEST_PROJECT_PORT,
            widgets: { open: vi.fn(), patchValues: vi.fn() },
          }) as unknown as WorkflowUiAdapter,
        [editGraph]
      );

      return (
        <WorkflowUiProvider adapter={adapter}>
          <LinearFormView projectGraph={projectGraph} />
        </WorkflowUiProvider>
      );
    };

    await act(() => {
      root.render(
        <ChakraProvider value={system}>
          <Harness />
        </ChakraProvider>
      );
    });

    const field = (label: string) => host.querySelector<HTMLInputElement>(`input[aria-label="${label}"]`)!;
    const value = (name: string) => {
      const node = latest.nodes.find((candidate) => candidate.id === entryNode.id);
      return node?.type === 'invocation' ? node.data.inputs[name]?.value : undefined;
    };
    const error = (input: HTMLInputElement) =>
      input.closest('[data-scope="field"][data-part="root"]')?.querySelector('[data-part="error-text"]')?.textContent ??
      null;

    return { error, field, value };
  };
  // Focused directly, not clicked: field-label and reset-button tooltips can open over the input (one did on CI).
  const focusAtEnd = (input: HTMLInputElement) =>
    act(async () => {
      input.focus();
      await userEvent.keyboard('{End}');
    });
  const keys = (sequence: string) =>
    act(async () => {
      await userEvent.keyboard(sequence);
    });

  it('commits numeric drafts as typed and reports required, invalid, and optional-empty states', async () => {
    const { error, field, value } = await renderForm();
    const weight = field('Weight');

    await focusAtEnd(weight);
    await keys('0');
    expect(weight.value).toBe('0.50');
    expect(value('weight')).toBe(0.5);
    await act(() => weight.blur());
    expect(weight.value).toBe('0.5');

    await focusAtEnd(weight);
    await keys('{Control>}a{/Control}{Backspace}');
    expect(weight.value).toBe('');
    expect(value('weight')).toBeUndefined();
    expect(document.activeElement).toBe(weight);
    expect(error(weight)).toBe('Required value.');

    await keys('-');
    await keys('2');
    expect(weight.value).toBe('-2');
    expect(value('weight')).toBe(-2);
    expect(error(weight)).toBeNull();

    const steps = field('Steps');

    await focusAtEnd(steps);
    await keys('.5');
    expect(steps.value).toBe('20.5');
    expect(value('steps')).toBe(20.5);
    expect(steps.getAttribute('aria-invalid')).toBe('true');
    expect(error(steps)).toBe('Invalid value.');
    await keys('{Backspace}{Backspace}');
    expect(value('steps')).toBe(20);
    expect(error(steps)).toBeNull();

    const scale = field('Scale');

    await focusAtEnd(scale);
    await keys('{Control>}a{/Control}{Delete}');
    expect(scale.value).toBe('');
    expect(value('scale')).toBeUndefined();
    expect(error(scale)).toBeNull();
    await act(() => scale.blur());
    expect(scale.value).toBe('');
    expect(scale.getAttribute('aria-invalid')).toBeNull();
  });

  it('keeps a field input at the same height whether or not its reset button shows', async () => {
    const { field, value } = await renderForm();
    const scale = field('Scale');
    const fieldRoot = scale.closest<HTMLElement>('[data-scope="field"][data-part="root"]')!;
    const resetButton = () => fieldRoot.querySelector('button[aria-label="nodes.resetFieldToDefault"]');
    const inputOffset = () => scale.getBoundingClientRect().top - fieldRoot.getBoundingClientRect().top;

    expect(resetButton()).not.toBeNull();
    const offsetWithReset = inputOffset();

    await act(async () => {
      scale.focus();
      scale.select();
      await userEvent.keyboard('{Backspace}');
    });
    await act(() => scale.blur());
    expect(value('scale')).toBeUndefined();
    expect(resetButton()).toBeNull();
    expect(inputOffset()).toBe(offsetWithReset);
  });

  it('edits an exposed scalar list row by row and reports the first empty entry', async () => {
    const { value } = await renderForm();
    // Raw i18n keys: every list row shares one accessible name, so rows are found by position.
    const listRow = (index: number) =>
      host.querySelectorAll<HTMLInputElement>('input[aria-label="nodes.collectionItemLabel"]')[index - 1]!;
    const listError = (input: HTMLInputElement) =>
      input
        .closest('[data-scope="field"][data-part="root"]')
        ?.parentElement?.closest('[data-scope="field"][data-part="root"]')
        ?.querySelector('[data-part="error-text"]')?.textContent ?? null;

    expect(listRow(2).value).toBe('8');

    const addItem = Array.from(host.querySelectorAll('button')).find(
      (button) => button.textContent === 'nodes.addItem'
    )!;

    await act(async () => {
      await userEvent.click(addItem);
    });
    expect(value('sizes')).toEqual([4, 8, 1]);

    const third = listRow(3);

    await focusAtEnd(third);
    await keys('6');
    expect(third.value).toBe('16');
    expect(value('sizes')).toEqual([4, 8, 16]);
    expect(listError(third)).toBeNull();

    await keys('{Control>}a{/Control}{Backspace}');
    expect(value('sizes')).toEqual([4, 8, null]);
    expect(third.getAttribute('aria-invalid')).toBe('true');
    expect(listError(third)).toBe('Item 3 is empty.');
    expect(listRow(1).getAttribute('aria-invalid')).toBeNull();
    expect(listRow(1).getAttribute('data-invalid')).toBeNull();
    expect(listRow(2).getAttribute('aria-invalid')).toBeNull();
  });
});

const emptyStateOpen = vi.fn();
const EMPTY_STATE_ADAPTER = {
  commands: { editGraph: vi.fn(), redo: vi.fn(), undo: vi.fn() },
  project: TEST_PROJECT_PORT,
  widgets: { open: emptyStateOpen, patchValues: vi.fn() },
} as unknown as WorkflowUiAdapter;
const EMPTY_GRAPH = createProjectGraph('empty-form');

describe('Workflow form empty states', () => {
  let host: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    emptyStateOpen.mockClear();
    host = document.createElement('div');
    // Well under the side panel's 350px minimum: the copy must wrap rather than widen the panel.
    host.style.width = '200px';
    document.body.append(host);
    root = createRoot(host);
  });

  afterEach(async () => {
    await act(() => root.unmount());
    host.remove();
  });

  const renderEmpty = async (View: typeof LinearFormView) => {
    await act(() => {
      root.render(
        <ChakraProvider value={system}>
          <I18nextProvider i18n={i18n}>
            <WorkflowUiProvider adapter={EMPTY_STATE_ADAPTER}>
              <View projectGraph={EMPTY_GRAPH} />
            </WorkflowUiProvider>
          </I18nextProvider>
        </ChakraProvider>
      );
    });
  };

  const overflowingElements = () =>
    [host, ...host.querySelectorAll<HTMLElement>('*')].filter((element) => element.scrollWidth > element.clientWidth);

  it('tells a View-mode user what the form is for and opens the workflow editor to add fields', async () => {
    await renderEmpty(LinearFormView);
    const button = [...host.querySelectorAll('button')].find(
      (candidate) => candidate.textContent === 'Open workflow editor'
    );

    expect(host.textContent).toContain(
      "This form collects the workflow's key fields as simple controls. Pin fields on nodes in the workflow editor to add them here."
    );
    expect(host.textContent).not.toMatch(/legacy|linear/i);
    expect(button).toBeDefined();
    expect(overflowingElements()).toEqual([]);

    await act(() => userEvent.click(button!));

    expect(emptyStateOpen).toHaveBeenCalledExactlyOnceWith({ region: 'center', widgetId: 'workflow' });
  });

  it('tells a form builder how to add and arrange fields', async () => {
    await renderEmpty(FormBuilderTab);

    expect(host.textContent).toContain(
      'The form is empty. Pin fields on nodes in the workflow editor to add them here, then drag cards by their title bars to arrange them.'
    );
    expect([...host.querySelectorAll('button')].map((button) => button.textContent)).toEqual(['Add form element']);
    expect(overflowingElements()).toEqual([]);
  });
});

describe('Form builder field settings', () => {
  let host: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    host = document.createElement('div');
    host.style.width = '480px';
    document.body.append(host);
    root = createRoot(host);
  });

  afterEach(async () => {
    await act(() => root.unmount());
    host.remove();
  });

  const renderBuilder = async (fieldName = 'steps', settings?: Record<string, unknown>) => {
    const node = buildInvocationNode(entryTemplate, { x: 0, y: 0 });
    let latest = projectGraphReducer(createProjectGraph('form-settings-test'), { node, type: 'addNode' });

    latest = projectGraphReducer(latest, {
      fieldIdentifier: { fieldName, nodeId: node.id },
      type: 'exposeField',
    });

    const field = Object.values(latest.form.elements).find((candidate) => candidate.type === 'node-field');

    if (field && settings) {
      latest = projectGraphReducer(latest, { elementId: field.id, settings, type: 'setNodeFieldSettings' });
    }

    const Harness = () => {
      const [projectGraph, setProjectGraph] = useState(latest);
      const editGraph = useCallback((action: ProjectGraphAction) => {
        setProjectGraph((current) => {
          latest = projectGraphReducer(current, action);

          return latest;
        });
      }, []);
      const adapter = useMemo(
        () =>
          ({
            commands: { editGraph, redo: () => undefined, undo: () => undefined },
            project: TEST_PROJECT_PORT,
            widgets: { open: () => undefined, patchValues: () => undefined },
          }) as unknown as WorkflowUiAdapter,
        [editGraph]
      );

      return (
        <I18nextProvider i18n={i18n}>
          <WorkflowUiProvider adapter={adapter}>
            <FormBuilderTab projectGraph={projectGraph} />
          </WorkflowUiProvider>
        </I18nextProvider>
      );
    };

    await act(() => {
      root.render(
        <ChakraProvider value={system}>
          <Harness />
        </ChakraProvider>
      );
    });

    const storedSettings = () => {
      const element = Object.values(latest.form.elements).find((candidate) => candidate.type === 'node-field');

      return element?.type === 'node-field' ? element.data.settings : undefined;
    };

    return { storedSettings };
  };

  it('keeps both authored bounds while they are inverted and warns instead of dropping one', async () => {
    const { storedSettings } = await renderBuilder();

    await userEvent.click(
      host.querySelector(`[aria-label="${i18n.t('widgets.workflow.formBuilder.fieldSettings')}"]`)!
    );

    const maxInput = document.querySelector<HTMLInputElement>(
      `input[aria-label="${i18n.t('widgets.workflow.formBuilder.maximum')}"]`
    )!;
    const minInput = document.querySelector<HTMLInputElement>(
      `input[aria-label="${i18n.t('widgets.workflow.formBuilder.minimum')}"]`
    )!;

    await userEvent.fill(maxInput, '5');
    expect(storedSettings()).toMatchObject({ max: 5, type: 'integer-field-config' });

    await userEvent.fill(minInput, '10');
    expect(storedSettings()).toMatchObject({ max: 5, min: 10 });
    expect(document.body.textContent).toContain(i18n.t('widgets.workflow.formBuilder.invertedBounds'));
    expect(maxInput.value).toBe('5');

    await userEvent.fill(minInput, '1');
    expect(storedSettings()).toMatchObject({ max: 5, min: 1 });
    expect(document.body.textContent).not.toContain(i18n.t('widgets.workflow.formBuilder.invertedBounds'));
  });

  it('warns that a slider has no track until its bounds admit a step multiple', async () => {
    const { storedSettings } = await renderBuilder();

    await userEvent.click(
      host.querySelector(`[aria-label="${i18n.t('widgets.workflow.formBuilder.fieldSettings')}"]`)!
    );

    const sliderOption = Array.from(document.querySelectorAll<HTMLElement>('[data-part="item"]')).find(
      (item) => item.textContent === i18n.t('widgets.workflow.formBuilder.controlSlider')
    )!;
    const boundInput = (key: 'maximum' | 'minimum' | 'step') =>
      document.querySelector<HTMLInputElement>(`input[aria-label="${i18n.t(`widgets.workflow.formBuilder.${key}`)}"]`)!;
    // Typed into the focused element: a locator for "Step" also matches the exposed "Steps" field by label.
    const fillBound = async (key: 'maximum' | 'minimum' | 'step', value: string) => {
      boundInput(key).focus();
      await userEvent.keyboard(`{Control>}a{/Control}${value}`);
    };
    const hint = i18n.t('widgets.workflow.formBuilder.sliderNeedsBounds');

    await userEvent.click(sliderOption);
    expect(storedSettings()).toMatchObject({ component: 'slider' });
    expect(document.body.textContent).toContain(hint);

    await fillBound('minimum', '1');
    await fillBound('maximum', '8');
    await fillBound('step', '8');
    // 1…8 holds the single multiple 8: a value, but nothing for a track to move between.
    expect(document.body.textContent).toContain(hint);

    await fillBound('maximum', '16');
    expect(storedSettings()).toMatchObject({ max: 16, min: 1, step: 8 });
    expect(document.body.textContent).not.toContain(hint);
  });

  it('warns a number input too when its bounds leave no multiple of the step', async () => {
    const { storedSettings } = await renderBuilder();

    await userEvent.click(
      host.querySelector(`[aria-label="${i18n.t('widgets.workflow.formBuilder.fieldSettings')}"]`)!
    );

    const fillBound = async (key: 'maximum' | 'minimum' | 'step', value: string) => {
      document
        .querySelector<HTMLInputElement>(`input[aria-label="${i18n.t(`widgets.workflow.formBuilder.${key}`)}"]`)!
        .focus();
      await userEvent.keyboard(`{Control>}a{/Control}${value}`);
    };
    const warning = i18n.t('widgets.workflow.formBuilder.noValidValue');

    await fillBound('minimum', '1');
    await fillBound('maximum', '7');
    await fillBound('step', '8');
    // 1…7 holds no multiple of 8, so every value fails validation whichever control shows the field.
    expect(storedSettings()).toMatchObject({ component: 'number-input', max: 7, min: 1, step: 8 });
    expect(document.body.textContent).toContain(warning);
    const description = document.getElementById(document.activeElement?.getAttribute('aria-describedby') ?? '');
    expect(description?.textContent).toBe(warning);
    expect(description?.getAttribute('aria-live')).toBe('polite');

    await fillBound('maximum', '8');
    expect(document.body.textContent).not.toContain(warning);
  });

  it('offers Shuffle only while the authored bounds and step leave a value to shuffle to', async () => {
    await renderBuilder();
    const shuffleButton = () =>
      host.querySelector(`button[aria-label="${i18n.t('nodes.shuffleField', { label: 'Steps' })}"]`);
    const fillBound = async (key: 'maximum' | 'minimum' | 'step', value: string) => {
      document
        .querySelector<HTMLInputElement>(`input[aria-label="${i18n.t(`widgets.workflow.formBuilder.${key}`)}"]`)!
        .focus();
      await userEvent.keyboard(`{Control>}a{/Control}${value}`);
    };

    await userEvent.click(host.querySelector(`[aria-label="${i18n.t('widgets.workflow.formBuilder.showShuffle')}"]`)!);
    expect(shuffleButton()).not.toBeNull();

    await userEvent.click(
      host.querySelector(`[aria-label="${i18n.t('widgets.workflow.formBuilder.fieldSettings')}"]`)!
    );
    await fillBound('minimum', '1');
    await fillBound('maximum', '7');
    await fillBound('step', '8');
    // 1…7 holds no multiple of 8: a shuffle could only write a value the node rejects.
    expect(shuffleButton()).toBeNull();

    await fillBound('maximum', '8');
    expect(shuffleButton()).not.toBeNull();
  });

  it('offers the settings and shuffle controls of a seed only when the form limits it', async () => {
    const control = (key: 'fieldSettings' | 'showShuffle') =>
      host.querySelector(`[aria-label="${i18n.t(`widgets.workflow.formBuilder.${key}`)}"]`);

    await renderBuilder('seed');
    expect(control('fieldSettings')).toBeNull();
    expect(control('showShuffle')).toBeNull();

    const { storedSettings } = await renderBuilder('seed', {
      component: 'number-input',
      max: 100,
      min: 0,
      type: 'integer-field-config',
    });

    expect(control('showShuffle')).not.toBeNull();
    await userEvent.click(control('fieldSettings')!);

    const maxInput = () =>
      document.querySelector<HTMLInputElement>(
        `input[aria-label="${i18n.t('widgets.workflow.formBuilder.maximum')}"]`
      )!;

    // Without its maximum the field has seed modes, which shuffle by themselves; the open popover must survive that.
    await userEvent.fill(maxInput(), '');
    expect(storedSettings()).not.toHaveProperty('max');
    expect(control('showShuffle')).toBeNull();

    await userEvent.fill(maxInput(), '50');
    expect(storedSettings()).toMatchObject({ max: 50 });
    expect(control('showShuffle')).not.toBeNull();
  });

  it('authors dropdown options and offers exactly those on the form', async () => {
    const { storedSettings } = await renderBuilder('prompt');
    const formBuilder = (key: string, index?: number) => i18n.t(`widgets.workflow.formBuilder.${key}`, { index });
    const byLabel = <T extends HTMLElement>(label: string) => document.querySelector<T>(`[aria-label="${label}"]`)!;

    await userEvent.click(host.querySelector(`[aria-label="${formBuilder('fieldSettings')}"]`)!);
    await userEvent.click(
      Array.from(document.querySelectorAll<HTMLElement>('[data-part="item"]')).find(
        (item) => item.textContent === formBuilder('controlDropdown')
      )!
    );
    expect(document.body.textContent).toContain(formBuilder('noOptions'));

    await userEvent.click(
      Array.from(document.querySelectorAll('button')).find((button) => button.textContent === formBuilder('addOption'))!
    );
    await userEvent.click(
      Array.from(document.querySelectorAll('button')).find((button) => button.textContent === formBuilder('addOption'))!
    );
    await userEvent.fill(byLabel<HTMLInputElement>(formBuilder('optionLabel', 1)), 'Fast');
    await userEvent.fill(byLabel<HTMLInputElement>(formBuilder('optionValue', 1)), 'fast');
    await userEvent.fill(byLabel<HTMLInputElement>(formBuilder('optionLabel', 2)), 'Slow');
    await userEvent.fill(byLabel<HTMLInputElement>(formBuilder('optionValue', 2)), 'slow');
    expect(storedSettings()).toMatchObject({
      component: 'dropdown',
      options: [
        { label: 'Fast', value: 'fast' },
        { label: 'Slow', value: 'slow' },
      ],
    });

    await userEvent.click(byLabel(formBuilder('removeOption', 1)));
    expect(storedSettings()).toMatchObject({ options: [{ label: 'Slow', value: 'slow' }] });
    expect(byLabel<HTMLInputElement>(formBuilder('optionLabel', 1)).value).toBe('Slow');

    await userEvent.keyboard('{Escape}');
    await act(() => userEvent.click(host.querySelector<HTMLElement>('[data-scope="select"][data-part="trigger"]')!));
    expect(
      Array.from(document.querySelectorAll<HTMLElement>('[data-scope="select"][data-part="item"]')).map(
        (item) => item.textContent
      )
    ).toEqual(['Slow']);
  });
});

describe('Node settings in the form', () => {
  let host: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    host = document.createElement('div');
    host.style.width = '480px';
    document.body.append(host);
    root = createRoot(host);
  });

  afterEach(async () => {
    await act(() => root.unmount());
    host.remove();
  });

  const render = async ({
    canUseCache = true,
    connected = [],
    connector = false,
    exposed = ['use_cache', 'is_intermediate'],
    exposeFlagValue = false,
    label,
    mode = 'view',
    nodeTemplate = pictureTemplate,
  }: {
    canUseCache?: boolean;
    connected?: string[];
    /** A connector between a Boolean and Save to Gallery, with buttons that feed or starve it. */
    connector?: boolean;
    exposed?: string[];
    /** Adds the value input of the Boolean that feeds the connected settings to the form. */
    exposeFlagValue?: boolean;
    /** Renames every exposed entry. */
    label?: string;
    mode?: 'builder' | 'view';
    nodeTemplate?: InvocationTemplate;
  } = {}) => {
    const node = { ...buildInvocationNode(nodeTemplate, { x: 0, y: 0 }), id: 'picture-node' };
    const flag = { ...buildInvocationNode(flagTemplate, { x: 0, y: 0 }), id: 'flag' };

    node.data.isIntermediate = true;

    let latest = createProjectGraph('node-settings-form');

    for (const added of [flag, node]) {
      latest = projectGraphReducer(latest, { node: added, type: 'addNode' });
    }

    for (const targetHandle of connected) {
      latest = projectGraphReducer(latest, {
        edge: {
          id: `e-${targetHandle}`,
          source: 'flag',
          sourceHandle: 'value',
          target: node.id,
          targetHandle,
          type: 'default',
        },
        type: 'addEdge',
      });
    }

    if (connector) {
      latest = projectGraphReducer(latest, {
        node: { ...buildConnectorNode({ x: 0, y: 0 }), id: 'conn' },
        type: 'addNode',
      });
      latest = projectGraphReducer(latest, {
        edge: {
          id: 'e-conn-out',
          source: 'conn',
          sourceHandle: 'out',
          target: node.id,
          targetHandle: 'is_intermediate',
          type: 'default',
        },
        type: 'addEdge',
      });
    }

    for (const fieldName of exposed) {
      latest = projectGraphReducer(latest, { fieldIdentifier: { fieldName, nodeId: node.id }, type: 'exposeField' });
    }

    if (exposeFlagValue) {
      latest = projectGraphReducer(latest, {
        fieldIdentifier: { fieldName: 'value', nodeId: flag.id },
        type: 'exposeField',
      });
    }

    if (label) {
      for (const element of Object.values(latest.form.elements)) {
        if (element.type === 'node-field') {
          latest = projectGraphReducer(latest, { elementId: element.id, label, type: 'setNodeFieldLabel' });
        }
      }
    }

    const capabilities = { getSnapshot: () => ({ canUseCache }), subscribe: () => () => undefined };
    const Harness = () => {
      const [projectGraph, setProjectGraph] = useState(latest);
      const editGraph = useCallback((action: ProjectGraphAction) => {
        setProjectGraph((current) => {
          latest = projectGraphReducer(current, action);

          return latest;
        });
      }, []);
      const adapter = useMemo(
        () =>
          ({
            capabilities,
            commands: { editGraph, redo: vi.fn(), undo: vi.fn() },
            project: TEST_PROJECT_PORT,
            widgets: { open: vi.fn(), patchValues: vi.fn() },
          }) as unknown as WorkflowUiAdapter,
        [editGraph]
      );

      return (
        <I18nextProvider i18n={i18n}>
          <WorkflowUiProvider adapter={adapter}>
            {connector ? (
              <>
                <button
                  onClick={() =>
                    editGraph({
                      edge: {
                        id: 'e-feed',
                        source: 'flag',
                        sourceHandle: 'value',
                        target: 'conn',
                        targetHandle: 'in',
                        type: 'default',
                      },
                      type: 'addEdge',
                    })
                  }
                >
                  feed
                </button>
                <button onClick={() => editGraph({ edgeIds: ['e-feed'], type: 'removeEdges' })}>starve</button>
              </>
            ) : null}
            {mode === 'view' ? (
              <LinearFormView projectGraph={projectGraph} />
            ) : (
              <FormBuilderTab projectGraph={projectGraph} />
            )}
          </WorkflowUiProvider>
        </I18nextProvider>
      );
    };

    await act(() => {
      root.render(
        <ChakraProvider value={system}>
          <Harness />
        </ChakraProvider>
      );
    });

    const nodeData = () => {
      const stored = latest.nodes.find((candidate) => candidate.id === node.id);

      return stored?.type === 'invocation' ? stored.data : undefined;
    };
    const switchFor = (name: string) => host.querySelector<HTMLInputElement>(`input[aria-label="${name}"]`);

    return { getLatest: () => latest, nodeData, switchFor };
  };

  it('drives the node with the control a boolean field has, Save to Gallery shown as the inverse of the stored flag', async () => {
    const { nodeData, switchFor } = await render();

    expect(switchFor('Use cache')).toHaveProperty('checked', true);
    expect(switchFor('Save to Gallery')).toHaveProperty('checked', false);

    await act(() => switchFor('Save to Gallery')!.click());
    expect(nodeData()?.isIntermediate).toBe(false);
    await act(() => switchFor('Use cache')!.click());
    expect(nodeData()?.useCache).toBe(false);
    // Nothing is connected, so the connection hint would contradict the switch.
    expect(host.textContent).not.toContain('Intermediate: true');
  });

  it('says a connected setting comes from its connection, and what true does to Save to Gallery on hover', async () => {
    await render({ connected: ['is_intermediate'] });

    expect(host.querySelector('input[aria-label="Save to Gallery"]')).toBeNull();
    expect(host.textContent).toContain('Provided by connection.');
    // The explanation is only the name's description: not rendered, so neither a visible line nor read on its own.
    const explanations = [...host.querySelectorAll<HTMLElement>('*')].filter(
      (element) => element.childElementCount === 0 && element.textContent?.includes('Intermediate: true')
    );
    expect(explanations.map((element) => element.checkVisibility())).toEqual([false]);
    expect(host.querySelector('input[aria-label="Use cache"]')).not.toBeNull();

    const label = [...host.querySelectorAll('span')].find((element) => element.textContent === 'Save to Gallery')!;
    await act(() => userEvent.hover(label));
    await vi.waitFor(() =>
      expect(document.querySelector('[data-scope="tooltip"][data-part="content"]')?.textContent).toContain(
        'Intermediate: true keeps the image out of the Gallery.'
      )
    );
  });

  /** Tabs from the top of the page; the elements passed on the way, the reached one last. */
  const tabThrough = async (isReached: (focused: HTMLElement) => boolean = () => false) => {
    const passed: HTMLElement[] = [];

    await act(() => (document.activeElement as HTMLElement | null)?.blur());
    for (let step = 0; step < 30; step += 1) {
      await act(() => userEvent.tab());
      passed.push(document.activeElement as HTMLElement);

      if (isReached(passed.at(-1)!)) {
        break;
      }
    }

    return passed;
  };

  it.each([
    ['View tab', 'view', undefined],
    ['View tab, renamed', 'view', 'Keep the draft'],
    ['Edit tab', 'builder', undefined],
    ['Edit tab, renamed', 'builder', 'Keep the draft'],
  ] as const)(
    'explains a connected Save to Gallery on keyboard focus and as its description in the %s',
    async (_case, mode, label) => {
      await render({ connected: ['is_intermediate'], exposed: ['is_intermediate'], label, mode });
      const name = label ?? 'Save to Gallery';
      const isName = (focused: HTMLElement) =>
        focused instanceof HTMLInputElement ? focused.value === name : focused.textContent === name;

      const focused = (await tabThrough(isName)).at(-1)!;
      const tooltip = () => document.querySelector('[data-scope="tooltip"][data-part="content"]')?.textContent ?? '';

      expect(isName(focused)).toBe(true);
      await vi.waitFor(() => expect(tooltip()).toContain('Intermediate: true keeps the image out of the Gallery.'));

      // Tabbing to a name out of view scrolls the form after the explanation opened; it has to outlast that.
      await act(async () => {
        const scrolled = new Promise((resolve) => {
          host.addEventListener('scroll', resolve, { once: true });
        });
        host.style.height = '24px';
        host.style.overflow = 'auto';
        host.scrollTop = host.scrollTop > 0 ? 0 : 8;
        await scrolled;
        for (let frame = 0; frame < 2; frame += 1) {
          await new Promise((resolve) => {
            requestAnimationFrame(resolve);
          });
        }
      });
      expect(tooltip()).toContain('Intermediate: true keeps the image out of the Gallery.');
      await expect
        .element(focused)
        .toHaveAccessibleDescription('Intermediate: true keeps the image out of the Gallery.');
      if (mode === 'builder') {
        await expect.element(focused).toHaveAccessibleName('Field label');
      }

      // The description holds with the tooltip shut, too.
      await act(() => userEvent.keyboard('{Escape}'));
      await vi.waitFor(() => expect(tooltip()).toBe(''));
      await expect
        .element(focused)
        .toHaveAccessibleDescription('Intermediate: true keeps the image out of the Gallery.');
    }
  );

  it.each(['view', 'builder'] as const)(
    'adds neither a focus stop nor a description to a connected Use cache (%s)',
    async (mode) => {
      await render({ connected: ['use_cache'], exposed: ['use_cache'], mode });

      const passed = await tabThrough();

      expect(passed.filter((focused) => focused.textContent === 'Use cache')).toEqual([]);
      if (mode === 'builder') {
        await expect
          .element(host.querySelector<HTMLElement>('input[aria-label="Field label"]')!)
          .toHaveAccessibleDescription('');
      }
    }
  );

  it('leaves the Boolean that feeds Use cache an ordinary switch for a user without the right', async () => {
    const { getLatest, switchFor } = await render({
      canUseCache: false,
      connected: ['use_cache'],
      exposed: [],
      exposeFlagValue: true,
    });

    expect(switchFor('Value')).toHaveProperty('disabled', false);
    await act(() => switchFor('Value')!.click());

    const flag = getLatest().nodes.find((candidate) => candidate.id === 'flag');

    expect(flag?.type === 'invocation' && flag.data.inputs.value?.value).toBe(true);
    expect(getLatest().edges.map((edge) => edge.targetHandle)).toEqual(['use_cache']);
  });

  it('shows the switch while a connector wired to Save to Gallery has nothing feeding it, and follows its upstream', async () => {
    const { nodeData, switchFor } = await render({ connector: true });
    const press = (name: string) =>
      act(() => [...host.querySelectorAll('button')].find((button) => button.textContent === name)!.click());

    expect(switchFor('Save to Gallery')).toHaveProperty('checked', false);
    expect(nodeData()?.isIntermediate).toBe(true);
    expect(host.textContent).not.toContain('Provided by connection.');

    await press('feed');
    expect(switchFor('Save to Gallery')).toBeNull();
    expect(host.textContent).toContain('Provided by connection.');

    await press('starve');
    expect(switchFor('Save to Gallery')).toHaveProperty('checked', false);
    expect(host.textContent).not.toContain('Provided by connection.');
  });

  it('shows the unavailable alert once the node no longer offers the setting', async () => {
    await render({ exposed: ['use_cache'], nodeTemplate: entryTemplate });

    expect(host.textContent).toContain('This field is no longer available.');
  });

  it('hides Use cache from a user without the right, and keeps its card in the builder, disabled and removable', async () => {
    const view = await render({ canUseCache: false });

    expect(view.switchFor('Use cache')).toBeNull();
    expect(view.switchFor('Save to Gallery')).not.toBeNull();

    await act(() => root.unmount());
    root = createRoot(host);

    const builder = await render({ canUseCache: false, exposed: ['use_cache'], mode: 'builder' });

    expect(builder.switchFor('Use cache')).toHaveProperty('disabled', true);
    expect(host.textContent).toContain('Only administrators can change Use cache.');

    await act(() => host.querySelector<HTMLElement>('button[aria-label="Remove from form"]')!.click());
    expect(Object.values(builder.getLatest().form.elements).some((element) => element.type === 'node-field')).toBe(
      false
    );
  });

  it('labels an entry on the element in the builder, offering none of the actions that mean nothing for a setting', async () => {
    const { getLatest, switchFor } = await render({ exposed: ['is_intermediate'], mode: 'builder' });
    const label = host.querySelector<HTMLInputElement>('input[aria-label="Field label"]')!;

    expect(label.placeholder).toBe('Save to Gallery');
    expect(host.querySelector('[aria-label="Show description"]')).toBeNull();
    expect(host.querySelector('[aria-label="Edit field description"]')).toBeNull();

    await act(() => userEvent.fill(label, 'Keep in gallery'));

    const element = Object.values(getLatest().form.elements).find((candidate) => candidate.type === 'node-field');

    expect(element?.type === 'node-field' && element.data.label).toBe('Keep in gallery');
    expect(switchFor('Keep in gallery')).not.toBeNull();
    expect(
      getLatest().nodes.some((candidate) => candidate.type === 'invocation' && candidate.data.inputs.is_intermediate)
    ).toBe(false);
  });
});
