from lightning.pytorch.callbacks import Callback
import os, csv
from typing import Mapping, Optional
import time
import torch
import logging
from lightning_utilities.core.rank_zero import rank_prefixed_message, rank_zero_only


class TrainLogger(Callback):
    """Writes one CSV row per validation epoch (metrics, epoch time, peak GPU memory) per rank."""

    def __init__(self, filename="Train", precision=4):
        super().__init__()
        self.filename = filename
        self.precision = precision
        self.train_start_time = None
        self.epoch_start_time = None
        self.epoch_time_s = None
        self.peak_memory_mb = None
        self.fieldnames = None

    def on_train_start(self, trainer, pl_module) -> None:
        self.train_start_time = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(pl_module.device)

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        self.epoch_start_time = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(pl_module.device)

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        if self.epoch_start_time is not None:
            self.epoch_time_s = time.time() - self.epoch_start_time
        if torch.cuda.is_available():
            self.peak_memory_mb = torch.cuda.max_memory_allocated(pl_module.device) / (1024 ** 2)
        else:
            self.peak_memory_mb = 0.0

    def _file_path(self, trainer) -> str:
        return os.path.join(trainer.log_dir or ".", f"{self.filename}_rank_{trainer.global_rank}.csv")

    def on_validation_end(self, trainer, pl_module):
        # on_validation_end (not *_epoch_end): callbacks' epoch-end hooks run before the
        # LightningModule's, so metrics the module logs there would be missed.
        if trainer.sanity_checking or trainer.current_epoch == 0:
            return

        raw_metrics = {
            'epoch': trainer.current_epoch,
            'step': trainer.global_step,
            'rank': trainer.global_rank,
        }
        if self.epoch_time_s is not None:
            raw_metrics['epoch_time_s'] = round(self.epoch_time_s, self.precision)
        if self.peak_memory_mb is not None:
            raw_metrics['peak_memory_mb'] = round(self.peak_memory_mb, self.precision)

        for k, v in trainer.callback_metrics.items():
            if k.endswith('_step'):
                continue
            value = v.detach().cpu().item() if torch.is_tensor(v) else v
            raw_metrics[k] = round(value, self.precision) if isinstance(value, float) else value

        if self.fieldnames is None:
            self.fieldnames = sorted(raw_metrics.keys())

        file_path = self._file_path(trainer)
        file_exists = os.path.isfile(file_path)
        with open(file_path, mode='a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames, extrasaction='ignore')
            if not file_exists:
                writer.writeheader()
            writer.writerow(raw_metrics)

    def on_train_end(self, trainer, pl_module) -> None:
        if self.train_start_time is None or not self.fieldnames:
            return
        peak_memory_mb = 0.0
        if torch.cuda.is_available():
            peak_memory_mb = torch.cuda.max_memory_allocated(pl_module.device) / (1024 ** 2)
        raw_metrics = {
            'epoch': 'total',
            'step': trainer.global_step,
            'rank': trainer.global_rank,
            'epoch_time_s': round(time.time() - self.train_start_time, self.precision),
            'peak_memory_mb': round(peak_memory_mb, self.precision),
        }
        with open(self._file_path(trainer), mode='a', newline='') as f:
            csv.DictWriter(f, fieldnames=self.fieldnames, extrasaction='ignore').writerow(raw_metrics)


class RankedLogger(logging.LoggerAdapter):
    """A multi-GPU-friendly python command line logger."""

    def __init__(
        self,
        name: str = __name__,
        rank_zero_only: bool = False,
        extra: Optional[Mapping[str, object]] = None,
    ) -> None:
        """Initializes a multi-GPU-friendly python command line logger that logs on all processes
        with their rank prefixed in the log message.

        :param name: The name of the logger. Default is ``__name__``.
        :param rank_zero_only: Whether to force all logs to only occur on the rank zero process. Default is `False`.
        :param extra: (Optional) A dict-like object which provides contextual information. See `logging.LoggerAdapter`.
        """
        logger = logging.getLogger(name)
        super().__init__(logger=logger, extra=extra)
        self.rank_zero_only = rank_zero_only

    def log(self, level: int, msg: str, rank: Optional[int] = None, *args, **kwargs) -> None:
        """Delegate a log call to the underlying logger, after prefixing its message with the rank
        of the process it's being logged from. If `'rank'` is provided, then the log will only
        occur on that rank/process.

        :param level: The level to log at. Look at `logging.__init__.py` for more information.
        :param msg: The message to log.
        :param rank: The rank to log at.
        :param args: Additional args to pass to the underlying logging function.
        :param kwargs: Any additional keyword args to pass to the underlying logging function.
        """
        if self.isEnabledFor(level):
            msg, kwargs = self.process(msg, kwargs)
            current_rank = getattr(rank_zero_only, "rank", None)
            if current_rank is None:
                raise RuntimeError("The `rank_zero_only.rank` needs to be set before use")
            msg = rank_prefixed_message(msg, current_rank)
            if self.rank_zero_only:
                if current_rank == 0:
                    self.logger.log(level, msg, *args, **kwargs)
            else:
                if rank is None:
                    self.logger.log(level, msg, *args, **kwargs)
                elif current_rank == rank:
                    self.logger.log(level, msg, *args, **kwargs)
