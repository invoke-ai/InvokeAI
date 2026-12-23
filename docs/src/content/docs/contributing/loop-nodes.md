---
title: Loop and Branch Architecture
---

The workflow editor, saved workflow format, and graph executor share the following contracts for loops and conditional
execution.

## Current execution-engine shape

`GraphExecutionState` owns graph validation, prepared execution-node identity, frame and iteration-path metadata,
persistence, and the boundary between invocation results and scheduling.

Readiness is split by admitted topology:

- `ExecutionPlan` and `ExecutionScheduler` provide opaque, deterministic node readiness and completion. They do not
  choose successors by node type or accept literal successor-node IDs.
- `_GenericGraphSchedulerAdapter` projects existing graph state into that scheduler for admitted fresh graphs and for
  the ordinary static-DAG/legacy compatibility path.
- `_GenericForPlanner`, the bounded `Iterate` planners, and the frame-scoped `If` dependency code supply the
  control-flow-specific preparation and activation rules for their exact admitted shapes.
- `_ExecutionMaterializer` prepares graphs with explicit `Branch` pairs, other topologies outside the generic
  scheduler's scope, and legacy snapshots.
- `CallSavedWorkflowInvocation` declares one capability-bound `spawn_execution` plus matching `await` effect (or a
  capability-bound `fail`). `GraphExecutionState` persists the pending lifecycle effects and generic child dependency;
  `WorkflowCallCoordinator` and `WorkflowCallQueueLifecycle` remain the durable owner of saved-workflow child queue
  rows, statuses, events, authorization, capacity, cancellation, recovery, retry, and parent/child projection.

Control-flow nodes remain concrete `BaseInvocation` subclasses. They do not inherit from a new control-flow engine
hierarchy, and they do not return a literal next-node ID. Internal planners and records may share implementation
helpers, while successor readiness is selected from frame-scoped dependencies and effects.

Execution ledgers are internal persistence data excluded from ordinary model serialization and public schemas.
Version 3 of `dump_execution_state()` omits derived execution references, ordinary output tokens, terminal lifecycle
records and completed child dependencies. Activation tokens and effects needed for resume are retained.

## Branch and Branch Return

Use `branch` to control which invocations run. The legacy `if` selects a value and can evaluate both paths.
A saved workflow and its compiled `Graph` use the same optional top-level `branches` map. In this example, `entry`
and `join` are the source node IDs of a `branch` and its `branch_return`.

```json
{
  "branches": {
    "entry": { "return_id": "join", "true_members": ["enhance", "call"], "false_members": [] }
  }
}
```

The graph is sufficient for a graph-only batch. When submitting both graph and workflow, send identical `branches`
metadata, including member order. Both lists are required even when empty. Their order does not schedule the members.
The editor draws **Branch Linkage** from `return_id`. This association carries no data. Omit `branch_linkage` from
graph edges and literal inputs. A copy or duplicate that includes an endpoint must include its partner. The editor
remaps the pair and only the selected members. Without the pair, pasted nodes lose their membership and in-place
duplicates keep it. Deleting an endpoint leaves its members assigned until explicitly moved or removed, so an
incomplete pair blocks execution instead of silently making conditional work unconditional.

- `branch.condition` accepts a Boolean literal or a compatible wire. Batch substitution for `branch.condition`
  accepts only JSON Booleans such as `[false, true]`, and the wire-only return inputs cannot be batched.
  Both endpoints and all members execute in the root frame. Use finalized loop outputs or close iterator streams
  with `Collect` before crossing into a branch. Each member belongs to one arm of one pair. Loop boundaries, another
  pair, `workflow_return`, and editor-only batch and generator nodes cannot be members.
- Ordinary outside sources may supply either arm, including directly wiring the raw prompt to `join.false_input`.
  A member may feed only its own arm or the matching return input. Each of `true_input` and `false_input` accepts
  zero or one wire and no literal. `branch_return` has no outgoing ports. Wire downstream nodes to `entry.value`,
  the final `BranchOutput.value` of type `Optional[Any]`. Every known wired source must match every destination,
  including collection item types. An unwired input adds `None` to the possible results even for a fixed condition.
  Every destination must accept that possibility. For instance, `Collect.item` accepts `None` but
  `Iterate.collection` requires a collection. A Canvas layer workflow can capture `entry.value` only when every
  possible result is a single image. It cannot capture a member’s output directly.
- The return waits for the selected source, if wired, and **all** selected members. For example, wiring
  `enhance.value` to `join.true_input` still requires the disconnected `call` to succeed on true. False skips both.
  Either or both inputs may be unwired. Selecting an unwired input produces `None` after the selected work succeeds.
  Failure or cancellation before the join releases no consumers and never switches arms.

A checkpoint preserves the hidden decision in `BranchOutput.selected`, completed work and any pending child identity.
The paired return result marks `entry.value` final, even when its value is `None`. Resume reuses those records.
Queue startup cancels interrupted active or waiting workflow-call chains. An explicit root retry starts a fresh
execution and may repeat side effects, including work interrupted before its completion was recorded.

See the user guide for [assigning nodes and wiring the pair](/users-guide/workflows/loop-nodes/#run-only-the-selected-branch).

### Return a prompt and a seed together

Each return input accepts one value. The [prompt and seed example](/users-guide/workflows/loop-nodes/#return-a-prompt-and-a-seed-together)
uses a `LoopState` with two keys, so both arms return the same type and downstream nodes can read each key separately.

## Core contract

`For` is a bounded collection loop, not a general `While` node. Its source is one `collection: list[Any]` input. Each
iteration exposes `item`, `index`, `total`, and `state`; the final execution surface exposes `output_collection` and
`final_state`. `ForReturn` closes one iteration and may provide an output item, updated state, and a
`continue_condition`.

Loop state is explicit `LoopState` graph data. It is copied and serialized with normal invocation inputs and results;
it is not stored in transient process-local context. If a return omits state, the previous state carries forward. A
missing or `None` continue condition continues; `False` finalizes the current loop after recording its output and
state.

The loop is sequential. A body failure or cancellation stops later iterations and does not release partial final-scoped
outputs. An empty collection is successful: no body node runs, `output_collection` is empty, and `final_state` is the
provided initial state or an empty state.

## Durable loop linkage

Every `For` and `ForReturn` pair has one canonical runtime `loop_linkage` edge:

```text
For.loop_linkage - - - - - - - - - - - - - - - - - > ForReturn.loop_linkage
For.item -> body path -> ForReturn.output
```

This edge is an association, not executable data flow. It is excluded from ordinary input propagation, cycle detection,
and scheduling. The backend requires exactly one outgoing linkage for every `For`, exactly one incoming linkage for
every `ForReturn`, and the exact `For.loop_linkage` to `ForReturn.loop_linkage` endpoints. Default edges using the
reserved `loop_linkage` field are invalid.

Authoring workflow JSON may represent the association through a one-to-one connector alias:

```text
For.loop_linkage -> connector.in -> connector.out -> ForReturn.loop_linkage
```

Every connector on that path must have exactly one input and one output. The path cannot branch, be reused as ordinary
data flow, or terminate at a different node. Graph construction canonicalizes a complete valid alias to one direct
runtime `loop_linkage` edge. No loop identity or body metadata is inferred from arbitrary topology or migrated from
unrelated fields.

## Body and output scopes

Iteration-scoped outputs (`item`, `index`, `total`, and `state`) define the loop body. Final-scoped outputs
(`output_collection` and `final_state`) are available only after the matching loop context completes. Body nodes must
terminate at the linked `ForReturn`; they cannot escape directly to after-loop nodes. Final outputs cannot feed back
into the loop body.

Downstream consumers, including a selected `If` branch, may consume `output_collection` directly. Its parent-frame scope
is preserved through branch selection, so a `final_state` edge is not needed just to make those consumers run.

`ForReturn.output` and `ForReturn.state` are scheduler-facing result fields and are hidden as downstream editor
outputs. They are still retained in execution results for aggregation, persistence, and resume. Ordinary state helper
nodes (`state_empty`, `state_get`, `state_set`, and `state_merge`) carry explicit `LoopState` values through the body.

## Supported nested shapes

Nested `For` boundaries are supported recursively when each inner boundary has its own direct linkage and matching
`ForReturn`. The inner final collection may feed the parent return directly or through an ordinary parent-scoped
continuation. Independent inner loops must all feed one explicit fan-in continuation; collection concatenation,
zipping, or Cartesian semantics come from the connected collection operation, not from loop scheduling.

A bounded single internal `Iterate` is supported for the canonical outer-`For` shape: one ordinary preparation node
converts `For.item` to the inner collection, one ordinary body node consumes `Iterate.item`, and one `Collect`
collapses that item dimension before the parent `ForReturn`:

```text
For.item -> preparation -> Iterate.collection
Iterate.item -> body -> Collect.item
Collect.collection -> ForReturn.output
```

The fresh generic scheduler admits this exact shape when the outer collection is a non-empty literal or one of the
supported input-driven outer-collection variants, and there is one final consumer of `For.output_collection`. Each
outer frame is isolated, including when the preparation node produces an empty inner collection. A checkpoint after a
nested iterator boundary restores the generic class-drain state and continues the same frame/stream order. Valid
topologies outside these bounds retain compatibility ownership; escaped body paths fail graph validation.

The exact serial two-`Iterate` body is also supported:

```text
For.item -> preparation1 -> Iterate1.collection
Iterate1.item -> preparation2 -> Iterate2.collection
Iterate2.item -> body -> Collect.item
Collect.collection -> ForReturn.output
```

Generic admission requires a non-empty literal outer collection, those two ordinary preparation nodes, one ordinary
body node, and one ordinary `For.output_collection` consumer: nine nodes and nine edges including linkage. This does
not admit sibling iterators, fan-in, or additional control-flow nodes.

Unsupported shapes, including independent iterator-derived body inputs, mixed nested `For`/`Iterate` bodies, escaping
body paths, ambiguous returns, and arbitrary cyclic graphs, are rejected before execution.

The backend classifies each `For` body once per graph in `invokeai/app/services/shared/graph_loop_topology.py`.
Validation and scheduling use the same classifier, so the shape validation accepts is the shape the scheduler runs.

## Generic `For` routing matrix

`_GenericForPlanner` owns these fresh shapes. `_ExecutionMaterializer` remains the compatibility facade for every other
shape and for explicitly forced compatibility runs:

- One flat `For`/`ForReturn`: literal empty or non-empty collection, supported non-empty input producer, or the exact
  four-node/four-edge empty input producer with no downstream consumer.
- Canonical two-level nested `For` with a non-empty literal outer collection or supported non-empty input producer;
  empty input-driven outer results remain compatibility-owned.
- Exact two-sibling nested `For` fan-in through `CollectionConcat`, with a non-empty literal outer collection.
- Exact serial three-level nested `For`, including its statically non-empty `CollectionConcat` producer variant.
- Exact serial four-level nested `For`.
- Exact bounded outer `For`/`Iterate`/`Collect`.
- Exact serial two-`Iterate` nested outer-`For` shape with one ordinary final consumer.

Valid shapes outside this admission matrix retain compatibility ownership, including legacy snapshots, unsupported
input producers, extra nodes or consumers, fan-out, nested `For` depth five or greater, unsupported sibling or deeper
shapes, and saved-workflow or `If`-containing `For` graphs. Malformed linkage, invalid output-scope edges, and
unsupported mixed bodies fail graph validation; a compatibility route does not make them executable. No invocation
emits or requires a literal successor node ID. This matrix changes no invocation, API, saved-workflow, frontend, or
generated-schema contract.

## Persistence and validation

Prepared execution nodes, source/prepared mappings, iteration paths, results, indegrees, and finalized loop contexts
are persisted through `GraphExecutionState`. Runtime-only queues and metadata are rebuilt when state is rehydrated.
Finalization is keyed by the loop source and its parent iteration path so nested or repeated contexts cannot mix output
collections or state.

The execution-engine seam is additive to this loop contract. The session runner applies each result through
`GraphExecutionState.apply()` using a stable execution reference and records frame-aware output tokens; accepted
`For`/`ForReturn` continuation state is mirrored by a typed, frame-scoped `ContinuationRecord`. `ForInvocation` and
`ForReturnInvocation` also declare one validated, frame-scoped `continuation` effect per prepared invocation. The `For`
effect starts the `for` continuation with the current iteration and state; the `ForReturn` effect completes it with
output, state, and the continue decision. These effects are persisted under the invocation reference. Session-built
effect references carry graph-state, durable-frame, iteration-path, and workflow-call-depth identity, and stale or
cross-scope effects are rejected before mutation. They never encode `loop_linkage` as a data token. A fresh graph with
exactly one static flat `For`/`ForReturn` pair, including an empty literal collection, a supported non-empty
input-driven collection producer, or the exact bounded empty input-driven producer shape, now uses the generic
scheduler adapter for readiness and continuation transitions. Graph state owns the generic continuation boundary.
`_GenericForPlanner` owns admitted For-specific preparation, materializes the next body iteration, preserves frame
paths and carried state, and finalizes nested completion. It shares only low-level execution-node construction
mechanics with the compatibility materializer. An empty literal collection completes through the existing synthetic
terminal `For` result without running the body or `ForReturn`. The generic scheduler remains opaque and never receives
a literal successor node ID. The compatibility continuation bridge is retained only for unsupported loop shapes and
explicitly legacy-loaded snapshots. Empty input-driven shapes outside the exact four-node/four-edge bounded topology,
unsupported input-driven outer collections, five-level-or-deeper or unsupported sibling nested loops, and unsupported
mixed control flow remain on the compatibility scheduler; the exact fresh two-sibling `For`/`ForReturn`
`CollectionConcat` fan-in shape, the narrow canonical two-level, and exact fresh three-level and four-level serial
nested-`For` shapes (one literal outer collection, or the exact statically non-empty `CollectionConcat` producer for
the three-level case, one direct child at each level, no continuation nodes) and the exact bounded
outer-`For`/`Iterate`/`Collect` shape are now generic-routed. This additive effect seam does not claim generic
scheduling for the remaining shapes. `Iterate` records ordered item tokens in a closed `StreamBuffer`; an empty
`Iterate` records an explicit empty close. A direct `Iterate.item` consumer waits for the canonical stream to close,
then `Collect` consumes its ordered values; a missing stream falls back to materialized results for legacy snapshots.
The exact fresh four-node `literal collection source -> Iterate -> one ordinary body -> Collect` shape and any number
of ordinary downstream consumers from `Collect.collection` use a private graph-state planner for prepared-copy
expansion, iteration paths, and the empty-stream barrier. The exact fresh
two-source/two-`Iterate`/shared-`Collect.item` and exact fresh three-source/three-`Iterate`/shared-`Collect.item`
fan-in shapes also use the planner for independent stream expansion, closure gating, and deterministic source-ordered
hydration. The exact fresh two-branch body-mediated shape, `source_a -> Iterate_a -> body_a -> Collect.item` plus
`source_b -> Iterate_b -> body_b -> Collect.item`, is also planner-owned: source IDs are ordered lexically, branch
order is preserved, and `Collect` waits for both streams to close, including empty streams. This is a private bounded
planner case with exactly seven nodes and six ordinary edges: two inputless ordinary sources, two `Iterate` nodes, two
ordinary bodies, and one `Collect`. It has no `Collect.collection` input, downstream consumer, or extra topology. Three
or more body-mediated branches, fan-in with four or more direct branches, unsupported nested or input-driven iterator
topologies, and mixed control flow outside the bounded per-item `Iterate`/`If`/`Collect` topology remain on the
compatibility materializer. The exact admitted serial nested-`Iterate` chains and producer-driven bounded
`For`/`Iterate`/`Collect` variants use the generic planner described above. Direct `Iterate`/`Collect`-only graphs and
the exact bounded nested shape use the generic scheduler adapter: its readiness predicate waits for the canonical
stream to close, and completion mirrors Iterate outputs into that ledger before releasing Collect. Rehydration restores
the active class-drain boundary so nested stream order is preserved across dump/load. For the exact fresh direct shape,
the planner owns expansion, downstream admission, and empty closure atomically: a failed expansion leaves no partial
prepared copies to be resumed. Versioned queue checkpoints and retries preserve the existing durable execution-state
boundary and receive fresh execution identities. Materialization still owns those responsibilities for fallback shapes.
Mixed control-flow outside the exact bounded admitted topology and queue lifecycle remain compatibility-owned.
`loop_linkage` remains association metadata and never becomes a data token.

The supported flat-loop behavior preserves generic/compatibility parity for successful execution, carried and replaced
state, early break, empty and input-driven fallback routing, `None` output items, body/return failure, partial
rehydration, frame identity, and SQLite cancellation/retry isolation. Continuation effects are normalized to JSON
values and validated before mutation: exact duplicate effects in one batch are retained once, while conflicting
terminal payloads (including type-distinct JSON values) are rejected. Before scheduler completion,
`ForInvocationOutput` and `ForReturnInvocationOutput` continuation fields must match their prepared nodes; the `For`
item must match its prepared collection item, and effects must independently match those values. Current versioned
snapshots must include an execution-effect ledger: every ledger key must name an executed prepared node, and pending
nodes, unknown references, missing executed markers, missing continuation effects, and malformed ownership are
rejected. Persisted `For` outputs are checked against prepared iteration data and, after finalization, the
authoritative returned collection and final state. Unversioned legacy snapshots retain their compatibility loader. A
`For` start effect must match the prepared index, collection total, and state; malformed effects leave the graph state
unchanged. Unsupported shapes retain the compatibility continuation/materialization owner.

`GraphExecutionState.complete()` remains the compatibility entry point for callers that already have a node result. Its
first JSON-safe completion uses the same validated, atomic ledger path as `apply()`, including output tokens and
synthetic `For`/`ForReturn` continuation effects. It still permits historical idempotent result replacement for an
already-applied node; arbitrary in-memory values that cannot be represented in the JSON ledger remain a scheduler-only
compatibility case and cannot be persisted. When an explicitly unversioned, partially completed legacy snapshot is
loaded, missing flat-loop continuation buckets are synthesized before a versioned re-save so the next load remains
valid. A loaded terminal legacy state may retain its empty in-memory ledger for compatibility, but
`dump_execution_state()` upgrades missing loop buckets in the versioned snapshot.

`IfInvocation` now declares the same seam for branch activation: it emits one frame-scoped activation token for the
selected branch, and the graph state validates and persists it after invocation. Fresh ordinary-node `If` graphs are
eager by default: both branch paths may be admitted and evaluated after the condition gate resolves, while the pending
`If` attaches and hydrates only the selected branch input. Outside the exact single-axis exception below, an ordinary
`If` runs only its selected private branch when no connected If-to-If path affects an `If` condition or selected branch
input, no `For`, `ForReturn`, or saved-workflow call exists anywhere in the graph, and no `Iterate`/`Collect` lies
upstream or downstream in its control-flow context. Disconnected `Iterate`/`Collect` subgraphs do not force eager
execution.
A nested `If` and its private producers are pruned when they are reachable only through a discarded literal branch;
shared inputs, fan-out, and connected control-flow paths remain live. Pruning also applies to the six-node, seven-edge
single-axis `Iterate`/`If`/`Collect` graph.
One inputless collection producer feeds one `Iterate`; its `item` directly feeds `If.condition` and one producer
for each branch; each branch producer consumes that same item and outputs only to its corresponding branch input;
and `If.value` is the sole input to a terminal `Collect.item`. No extra nodes or edges are admitted. The generic and
compatibility adapters consume the same frame-local dependency decisions and append-only execution edges; no
type-specific branch scheduler prunes edges or propagates skips. Legacy snapshots retain their generic compatibility
projection and old skipped-state metadata. Loop-containing `For`/`ForReturn`, saved-workflow control flow, and other
unsupported mixed shapes retain compatibility ownership. `apply()` replaces activation tokens by stable identity, and
activation effects are excluded from stream handling. Author-time activation ports and literal successor IDs remain
absent.

The engine keeps compatibility materialization and queue readiness for loop-containing graphs outside the routing
matrix and for existing snapshots. Admitted fresh `For` graphs use the generic opaque plan/scheduler plus
`_GenericForPlanner`; `_ExecutionNodeBuilder` supplies shared low-level graph mutation mechanics. Ordinary static DAGs,
supported fresh `If` graphs, direct `Iterate`/`Collect`-only graphs, and the exact bounded mixed
`Iterate`/`If`/`Collect` graph use the generic adapter; unsupported or legacy shapes retain their compatibility routes.
No activation, stream, or continuation ports are added to author-time graph JSON. Exact fresh serial nested-`Iterate`
chains through eight levels use the generic planner for ordered frame expansion, empty-stream closure, checkpoint
rehydration, source completion, and failure parity. Nine-level or deeper chains, five-level-or-deeper or unsupported
sibling nested loops, and unsupported mixed shapes remain compatibility-owned. The exact fresh two-sibling
`For`/`ForReturn` `CollectionConcat` fan-in shape, the exact fresh three-level serial nested-`For` shape with its
bounded static `CollectionConcat` producer, and the exact fresh four-level serial nested-`For` shape are
generic-routed. For `If`, inferred branch membership stays internal and old snapshots retain their skipped-state
projection for compatibility. Explicit `Branch` membership travels with the author-time graph.

The frontend and backend validate the same boundary rules. Saved workflows preserve node types, field handles, and the
direct linkage edge. The current invocation templates provide output-scope metadata when a workflow is loaded. The
editor's boundary overlay and contextual `ForReturn` picker are presentation aids; they do not replace whole-graph
validation.

Collection helpers are ordinary explicit nodes: `CollectionConcat` preserves left-to-right order and accepts unequal
lengths, `CollectionZip` requires equal lengths, and `CollectionCartesian` produces deterministic
left-major/right-minor pairs with a 100,000-pair limit. They do not add implicit loop dimensions.
