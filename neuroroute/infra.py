"""Infrastructure: config, .env loading, disk cache, rate limiting, pricing, telemetry."""
from __future__ import annotations

import datetime as dt
import glob
import hashlib
import json
import os
import sqlite3
import threading
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- config / env
def load_env(path: Path = ROOT / ".env") -> None:
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def load_config(path: Path = ROOT / "config.yaml") -> dict:
    load_env()
    return yaml.safe_load(path.read_text())


# ---------------------------------------------------------------- sqlite store
class Store:
    """One sqlite file for: response cache, rate-limit counters, spend tracking."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock:
            self.db.executescript(
                """
                CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT, ts REAL);
                CREATE TABLE IF NOT EXISTS usage (provider TEXT, day TEXT, calls INT, spend REAL,
                                                  PRIMARY KEY (provider, day));
                """
            )

    @staticmethod
    def key(payload: dict) -> str:
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def get(self, key: str):
        with self.lock:
            row = self.db.execute("SELECT value FROM cache WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, value: dict) -> None:
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?)", (key, json.dumps(value), time.time()))
            self.db.commit()

    def usage(self, provider: str) -> tuple[int, float, float]:
        """(calls today, spend today, spend all-time)"""
        day = dt.date.today().isoformat()
        with self.lock:
            r = self.db.execute("SELECT calls, spend FROM usage WHERE provider=? AND day=?", (provider, day)).fetchone()
            total = self.db.execute("SELECT COALESCE(SUM(spend),0) FROM usage WHERE provider=?", (provider,)).fetchone()[0]
        return (r[0], r[1], total) if r else (0, 0.0, total)

    def record(self, provider: str, spend: float) -> None:
        day = dt.date.today().isoformat()
        with self.lock:
            self.db.execute(
                "INSERT INTO usage VALUES (?,?,1,?) ON CONFLICT(provider,day) DO UPDATE "
                "SET calls=calls+1, spend=spend+excluded.spend",
                (provider, day, spend),
            )
            self.db.commit()


# ---------------------------------------------------------------- rate limiting
class BudgetExceeded(RuntimeError):
    pass


class RateLimiter:
    """Per-provider: requests/minute (sliding window) + daily call cap + spend cap."""

    def __init__(self, store: Store, providers: dict):
        self.store, self.providers = store, providers
        self.windows: dict[str, list[float]] = {p: [] for p in providers}
        self.lock = threading.Lock()

    def acquire(self, provider: str) -> None:
        cfg = self.providers[provider]
        calls, _, total_spend = self.store.usage(provider)
        if calls >= cfg.get("daily", 1e12):
            raise BudgetExceeded(f"{provider}: daily call cap {cfg['daily']} reached")
        if total_spend >= cfg.get("max_spend_usd", 1e12):
            raise BudgetExceeded(f"{provider}: spend cap ${cfg['max_spend_usd']} reached")
        rpm = cfg.get("rpm", 1e12)
        while True:
            with self.lock:
                now = time.time()
                w = self.windows[provider] = [t for t in self.windows[provider] if now - t < 60]
                if len(w) < rpm:
                    w.append(now)
                    return
                wait = 60 - (now - w[0]) + 0.05
            time.sleep(wait)


# ---------------------------------------------------------------- pricing
def deepseek_is_peak(now: dt.datetime | None = None) -> bool:
    """Peak: Mon-Fri 01:00-04:00 and 06:00-10:00 UTC (Chinese holidays ignored)."""
    now = now or dt.datetime.now(dt.timezone.utc)
    return now.weekday() < 5 and (1 <= now.hour < 4 or 6 <= now.hour < 10)


def price(tier: dict, tokens_in: int, tokens_out: int, cached_in: int = 0) -> float:
    p_in, p_out = tier["price_in"], tier["price_out"]
    p_cached = tier.get("price_in_cached", p_in)
    cost = ((tokens_in - cached_in) * p_in + cached_in * p_cached + tokens_out * p_out) / 1e6
    if tier["provider"] == "deepseek" and not deepseek_is_peak():
        cost *= 0.5
    return cost


# ---------------------------------------------------------------- telemetry
def cpu_temp_c() -> float | None:
    """x86_pkg_temp from thermal zones (lets us flag throttled latency samples)."""
    for zone in glob.glob("/sys/class/thermal/thermal_zone*"):
        try:
            if Path(zone, "type").read_text().strip() == "x86_pkg_temp":
                return int(Path(zone, "temp").read_text()) / 1000
        except OSError:
            continue
    return None


class CallLog:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.lock = threading.Lock()

    def write(self, record: dict) -> None:
        record = {"ts": time.time(), "cpu_temp_c": cpu_temp_c(), **record}
        with self.lock, open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")
