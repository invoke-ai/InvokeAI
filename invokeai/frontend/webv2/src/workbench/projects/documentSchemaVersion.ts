/** The whole-document schema the browser works in, and a project the server holds whole is saved in. */
export const PROJECT_DOCUMENT_SCHEMA_VERSION = 3;

/**
 * The server's project format from document schema 4: the project content and each member's workspace, saved apart
 * (`projectHalves.ts`). Every save this build makes is of that format, and its content says so whatever the floor.
 */
export const PROJECT_SPLIT_DOCUMENT_SCHEMA_VERSION = 4;

/**
 * Split content holding a timeline sequence. A build that predates the field would drop it on its next save, so a
 * project with one is refused there instead. The format stays 4; only the floor rises. The Sequence feature's parser
 * drops fields it does not know, so a later build that adds sequence fields must raise this floor (or the sequence's
 * own `schemaVersion`, which this build refuses above its own) or this build will drop them on its next save.
 * The floor counts content cutovers only; it is independent of the workspace half's own stamp, which the server never
 * reads.
 */
export const PROJECT_SEQUENCE_DOCUMENT_SCHEMA_VERSION = 5;

/** The newest document schema this build reads: what it declares on every request and refuses projects above. */
export const MAX_SUPPORTED_DOCUMENT_SCHEMA_VERSION = PROJECT_SEQUENCE_DOCUMENT_SCHEMA_VERSION;
