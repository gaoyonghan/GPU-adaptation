"""Per-run timing publication; partial runs cannot replace full timing."""

from .timing import TimingJournal, _ft_atomic, _ft_validate


class ForwardJournal(TimingJournal):
    def __init__(self, path, context, args):
        super().__init__(path)
        self.context = context
        self.args = args

    def publish(self, model_dir=None, *, expected=None, publish_full=False):
        count = sum(x["sample_count"] for x in self.units.values())
        if not count or expected is not None and count != expected:
            return None
        value = _ft_validate(
            sum(x["total_latency_s"] for x in self.units.values()), count
        )
        out = self.context.paths.RESULT_DIR
        record = {self.context.spec["key"]: value}
        run = out / "runs" / self.args.run_id
        run.mkdir(parents=True, exist_ok=True)
        _ft_atomic(run / "inference_time.json", record)
        if (
            publish_full
            and not self.args.max_samples
            and getattr(self.args, "request", None) is None
        ):
            _ft_atomic(out / "inference_time.json", record)
        return value
