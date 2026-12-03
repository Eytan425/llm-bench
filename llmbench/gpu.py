"""Optional GPU sampling through nvidia-smi. If it isn't installed (no NVIDIA GPU on the client
machine) sampling is simply skipped."""
import asyncio
import shutil

QUERY = "utilization.gpu,memory.used,power.draw"


def available() -> bool:
    return shutil.which("nvidia-smi") is not None


def parse_line(line: str) -> dict | None:
    try:
        util, mem, power = [float(x.strip().split()[0]) for x in line.split(",")]
        return {"util_pct": util, "mem_mib": mem, "power_w": power}
    except (ValueError, IndexError):
        return None


class GpuSampler:
    def __init__(self, interval: float = 0.5):
        self.interval, self.samples, self._task = interval, [], None

    async def _loop(self):
        while True:
            proc = await asyncio.create_subprocess_exec(
                "nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
            out, _ = await proc.communicate()
            for line in out.decode().splitlines():
                s = parse_line(line)
                if s:
                    self.samples.append(s)
            await asyncio.sleep(self.interval)

    def start(self):
        if available():
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> dict | None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        if not self.samples:
            return None
        n = len(self.samples)
        return {"samples": n,
                "avg_util_pct": round(sum(s["util_pct"] for s in self.samples) / n, 1),
                "peak_mem_mib": max(s["mem_mib"] for s in self.samples),
                "avg_power_w": round(sum(s["power_w"] for s in self.samples) / n, 1)}
