"""Capture compact per-rank PyTorch process-group and schedule events."""

from functools import wraps
import json


class CommunicationTrace:
    def __init__(self, torch, run_dir, rank, placement=None):
        self.torch = torch
        self.run_dir = run_dir
        self.rank = rank
        self.placement = placement
        self.profiler = None

    def start(self):
        self.profiler = self.torch.profiler.profile(
            activities=[self.torch.profiler.ProfilerActivity.CPU], record_shapes=True,
        )
        self.profiler.start()

    def stop(self):
        self.profiler.stop()
        raw = self.run_dir / f"comm-rank-{self.rank}.chrome.json"
        result = self.run_dir / f"comm-rank-{self.rank}.json"
        self.profiler.export_chrome_trace(str(raw))
        events = json.loads(raw.read_text())["traceEvents"]
        operations = [
            {"name": e["name"], "ts": e["ts"], "dur": e["dur"], "args": e.get("args", {})}
            for e in events
            if e.get("ph") == "X" and (e.get("name") == "record_param_comms"
                                       or e.get("name", "").startswith("pipeline/"))
        ]
        if not any(e["name"] == "record_param_comms" for e in operations):
            raise RuntimeError(f"No PyTorch communication events captured for rank {self.rank}")
        pending = result.with_suffix(".tmp")
        pending.write_text(json.dumps({
            "rank": self.rank, "placement": self.placement, "events": operations,
        }, separators=(",", ":")) + "\n")
        pending.replace(result)
        raw.unlink()

    def instrument_schedule(self, schedules):
        for direction in ("forward", "backward"):
            name = f"{direction}_step"
            setattr(schedules, name, self.wrap(getattr(schedules, name), f"pipeline/{direction}"))

    def wrap(self, function, name):
        @wraps(function)
        def recorded(*args, **kwargs):
            with self.torch.profiler.record_function(name):
                return function(*args, **kwargs)

        return recorded
