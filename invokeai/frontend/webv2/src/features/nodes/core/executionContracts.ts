export interface NodeInvocationStartedEvent {
  invocation_source_id: string;
}

export interface NodeInvocationCompleteEvent {
  item_id?: number;
  timestamp?: number;
  invocation?: { id: string; is_intermediate?: boolean };
  invocation_source_id: string;
  result: unknown;
}

export interface NodeInvocationErrorEvent {
  invocation_source_id: string;
  error_message: string;
}
