from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from contextlib import AbstractContextManager
from typing import Optional

from invokeai.app.services.session_queue.session_queue_common import RetriedQueueItem, SessionQueueItem
from invokeai.app.services.working_memory_calibration.working_memory_calibration_common import (
    RetriesInFlight,
    WorkingMemoryCalibrationModelSummary,
    WorkingMemoryCalibrationPlan,
    WorkingMemoryCalibrationRequest,
    WorkingMemoryCalibrationResetResult,
    WorkingMemoryCalibrationRunCreated,
    WorkingMemoryCalibrationSdDecode,
    WorkingMemoryCalibrationStatus,
)
from invokeai.backend.working_memory.probe import MeasuredWindow


class WorkingMemoryCalibrationServiceBase(ABC):
    """Calibration runs: enqueues them, admits their queue items, and keeps their measurements per device class."""

    @abstractmethod
    async def create_run(
        self, model_key: str, request: WorkingMemoryCalibrationRequest, user_id: str
    ) -> WorkingMemoryCalibrationRunCreated:
        """Validate the request, record the run and enqueue its batch as `user_id`, who must be an administrator.

        The queue takes all of the batch's items or none (`CalibrationQueueFullError`). With a retry key, a repeat of
        the request returns the run it created and enqueues nothing; once a reset removed the run, it raises
        `CalibrationRunNotFoundError`."""

    @abstractmethod
    def admit(self, queue_item: SessionQueueItem, run_id: str) -> Optional[str]:
        """Called by the session runner before a calibration item runs: None to run it, or why it must fail."""

    @abstractmethod
    def retry_admission(self, sources: Mapping[int, tuple[Optional[str], int]]) -> AbstractContextManager[None]:
        """Held by the session queue from `retries_starting` through the commit of the retries, `sources` as there:
        when an item is a calibration's, the lock every calibration attempt's creation holds from its checks through
        its enqueue, so that no attempt is created between a retry's checks and its commit. A retry of generations
        alone takes nothing. Raises `CalibrationStoreError` when the lock cannot be taken: the queue retries nothing."""

    @abstractmethod
    def retries_starting(self, sources: Mapping[int, tuple[Optional[str], int]]) -> Optional[RetriesInFlight]:
        """Called by the session queue before it commits retries: per item a retry is made of, that item's origin and
        the item its lineage started from. Counts the retries in flight on the runs of the calibration items among
        them, in the store, so that a retry the store then fails to record keeps its attempt from feeding a fit. None
        when no item is a calibration's, which touches no store file. Raises `CalibrationAttemptBusyError` or
        `CalibrationAttemptInterleavedError` when retrying one of the calibration items would break attempt exclusivity
        (also an item of a run without an attempt, retried between another attempt's steps), and
        `CalibrationStoreError` when the store cannot be written: the queue then retries nothing, the request's other
        items included."""

    @abstractmethod
    def retries_committed(self, in_flight: RetriesInFlight, retried: Optional[Iterable[RetriedQueueItem]]) -> None:
        """Called by the session queue once it committed the retries `retries_starting` counted, or rolled them back
        (`retried` empty): record each retry of `retried` on its run, pending and standing for the item its lineage
        started from, and count the retries in flight down again. `retried` None when the queue failed at or after its
        commit, which may have committed: the count then stays. Never raises; a failure is logged and leaves the count
        up."""

    @abstractmethod
    def model_reset_epochs(self, run_id: str) -> dict[str, int]:
        """The reset epoch of every model reset on the run's device class; empty when the run does not exist. Read
        when a node starts and passed to `record_windows`."""

    @abstractmethod
    def record_windows(
        self, run_id: str, windows: list[MeasuredWindow], model_reset_epochs: Optional[Mapping[str, int]] = None
    ) -> None:
        """Persist one node's measured windows. Windows of a run that no longer exists are dropped, and so are those
        of a model reset since `model_reset_epochs` was read (by default, at this call): the reset removed the
        model's points, these among them. A reset by another process sharing the root counts as well."""

    @abstractmethod
    def observe(
        self,
        queue_item: SessionQueueItem,
        run_id: str,
        error: Optional[BaseException] = None,
        finished: Optional[SessionQueueItem] = None,
    ) -> None:
        """Record the item's queue status in its run, after the session runner is done with it. `error` is what the
        runner raised, which fails an item the queue still has as running. `finished` is the item as the queue left
        it after the session, as the runner saw it. An item the queue no longer has keeps the outcome `finished` shows
        when that one is final (completed, failed or canceled: a prune or a clear removed it since), even with an
        `error` raised after it; otherwise it failed with `error`, or counts as canceled."""

    @abstractmethod
    def get_status(self) -> WorkingMemoryCalibrationStatus:
        """Every device class's runs, with derived status, point counts and environments."""

    @abstractmethod
    def reset_run(self, run_id: str) -> WorkingMemoryCalibrationResetResult:
        """Remove a run and its points. Every reset keeps the ids of the runs it removed: a repeat of the request that
        started one cannot start it again."""

    @abstractmethod
    def reset_model(self, model_key: str, device_class_id: Optional[str] = None) -> WorkingMemoryCalibrationResetResult:
        """Remove a model's runs and points from one device class, the current one by default."""

    @abstractmethod
    def reset_all(self, device_class_id: Optional[str] = None) -> WorkingMemoryCalibrationResetResult:
        """Remove every run and point of one device class, the current one by default."""

    @abstractmethod
    def export(self, device_class_id: Optional[str] = None) -> Optional[bytes]:
        """The device class's store file as it is on disk, the current one by default; None when it has none."""

    @abstractmethod
    def refresh_user_fits(self) -> None:
        """Bring the user fits estimates read (`backend/working_memory/user_fit.py`) up to date with the store: per
        GPU generation device, the fit of its device class's windows in the current environment, leaving out the
        windows of calibration runs still running. Re-reads a file only when its signature or the environment changed,
        so an unchanged store whose runs all finished costs one stat per device; while a run is unfinished, also one
        queue read of its unfinished items by id. The session runner calls this when it starts any queue item;
        building a plan and a reset call it too. Estimates read the fits from memory."""

    @abstractmethod
    def get_plan(self, model_key: str) -> WorkingMemoryCalibrationPlan:
        """The cases that calibrate the model on this machine's GPU, or why it cannot be calibrated here. Raises
        UnknownModelException for an unknown key."""

    @abstractmethod
    def get_sd_decode(
        self, vae_key: str, *, width: int, height: int, fp32: bool, tiled: bool, tile_size: int
    ) -> WorkingMemoryCalibrationSdDecode:
        """The dtype an SD1/SDXL decode node with these `fp32`, `tiled` and `tile_size` fields runs the VAE `vae_key` in
        on the calibration device now, whether that is its float16 fallback, and whether its pass at `width` x `height`
        is within a plan's decode budget. Raises UnknownModelException for an unknown key, CalibrationGraphError for a
        model no SD decode loads or a VAE on the CPU, and CalibrationUnavailableError where this machine cannot
        calibrate."""

    @abstractmethod
    def get_model_summary(
        self, model_key: str, device_class_id: Optional[str] = None
    ) -> WorkingMemoryCalibrationModelSummary:
        """What the windows that feed the model's lines measured on one device class, the current one by default: per
        line and environment, the shipped and the user estimate at each size, whether the user line applies, and which
        models measured it; and the model's runs. Raises UnknownModelException for an unknown key."""
