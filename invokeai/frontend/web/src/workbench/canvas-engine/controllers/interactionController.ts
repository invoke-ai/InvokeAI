import type { CanvasToolCapability } from '@workbench/canvas-engine/capabilities';
import type { Tool, ToolContext } from '@workbench/canvas-engine/tools/tool';
import type { ToolId } from '@workbench/canvas-engine/types';

export interface ToolSwitchOptions {
  readonly temporary?: boolean;
  /** Why a real switch happens; absent when the application switches tools for an operation. */
  readonly cause?: 'pick' | 'sample';
}

export interface InteractionControllerOptions {
  readonly initialToolId?: ToolId;
  readonly getTool: (toolId: ToolId) => Tool | undefined;
  readonly getToolContext: () => ToolContext;
  /** Cancels an in-flight gesture through the still-active outgoing tool. */
  readonly cancelGesture?: () => void;
  readonly beforeSwitch?: (from: ToolId, to: ToolId, options?: ToolSwitchOptions) => void | boolean;
  readonly publishActiveTool: (toolId: ToolId) => void;
  readonly updateCursor: () => void;
  readonly invalidateOverlay: () => void;
  readonly stepBrushSize: (direction: 1 | -1) => void;
}

/** Owns active-tool transitions and the public tool command boundary. */
export class InteractionController {
  readonly tools: CanvasToolCapability;
  private activeToolId: ToolId;
  private disposed = false;

  constructor(private readonly options: InteractionControllerOptions) {
    this.activeToolId = options.initialToolId ?? 'view';
    this.tools = {
      setTool: (toolId, switchOptions) => this.setTool(toolId, switchOptions),
      stepBrushSize: (direction) => {
        if (!this.disposed) {
          options.stepBrushSize(direction);
        }
      },
    };
  }

  getActiveToolId(): ToolId {
    return this.activeToolId;
  }

  getActiveTool(): Tool | undefined {
    return this.options.getTool(this.activeToolId);
  }

  /** Returns whether the active tool changed. */
  setTool(toolId: ToolId, switchOptions?: ToolSwitchOptions): boolean {
    if (this.disposed || toolId === this.activeToolId) {
      return false;
    }
    if (!switchOptions?.temporary) {
      this.options.cancelGesture?.();
      // Ending a held temporary tool may already have restored the requested tool.
      if (toolId === this.activeToolId) {
        return false;
      }
    }
    const previous = this.activeToolId;
    if (this.options.beforeSwitch?.(previous, toolId, switchOptions) === false) {
      return false;
    }
    this.options.getTool(previous)?.onDeactivate?.(this.options.getToolContext(), switchOptions);
    this.activeToolId = toolId;
    this.options.getTool(toolId)?.onActivate?.(this.options.getToolContext(), switchOptions);
    this.options.publishActiveTool(toolId);
    this.options.updateCursor();
    this.options.invalidateOverlay();
    return true;
  }

  dispose(): void {
    this.disposed = true;
  }
}
