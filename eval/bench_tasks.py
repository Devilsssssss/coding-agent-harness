"""Frozen 10-task realistic Python engineering & debugging benchmark for controlled ablations.

Each task sets up a realistic multi-file workspace with visible tests AND hidden grading tests,
plus realistic noisy logs/fixtures to exercise ObservationPack, Prefix-Preserving Compaction,
and Execution Guardrails (LoopGuard, VerifyGuard, RollbackGuard).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BenchTask:
    task_id: str
    category: str
    prompt: str
    files: dict[str, str]
    hidden_test_file: str
    hidden_test_code: str


def _noisy_log(prefix: str, n: int, clue_idx: int, clue: str) -> str:
    lines = [f"2026-11-01T10:{i//60:02d}:{i%60:02d}Z INFO [{prefix}] req_id={1000+i} status=200 latency_ms={(i*7)%43}" for i in range(n)]
    lines[clue_idx] = f"2026-11-01T10:{clue_idx//60:02d}:{clue_idx%60:02d}Z ERROR [{prefix}] {clue}"
    return "\n".join(lines) + "\n"


TASKS: list[BenchTask] = [
    BenchTask(
        task_id="t01_rate_limiter",
        category="concurrency_state",
        prompt=(
            "Fix the token-bucket rate limiter in `limiter.py`. "
            "There is a production incident log in `prod.log` and unit tests in `test_limiter.py`. "
            "Ensure fractional refill rates, burst capacity caps, and negative/zero cost edge cases work properly."
        ),
        files={
            "prod.log": _noisy_log(
                "limiter",
                160,
                84,
                "AssertionError: burst cap exceeded: tokens=15.0 > capacity=10.0 after idle refill; also cost=0 rejected",
            ),
            "limiter.py": (
                "class TokenBucket:\n"
                "    def __init__(self, rate: float, capacity: float, now_fn=None):\n"
                "        self.rate = rate\n"
                "        self.capacity = capacity\n"
                "        self.now_fn = now_fn or (lambda: 0.0)\n"
                "        self.tokens = capacity\n"
                "        self.last_ts = self.now_fn()\n\n"
                "    def _refill(self):\n"
                "        now = self.now_fn()\n"
                "        elapsed = now - self.last_ts\n"
                "        # BUG 1: does not cap tokens at self.capacity; BUG 2: negative elapsed clock skew\n"
                "        self.tokens = self.tokens + elapsed * self.rate\n"
                "        self.last_ts = now\n\n"
                "    def allow(self, cost: float = 1.0) -> bool:\n"
                "        if cost <= 0:\n"
                "            return False  # BUG 3: cost == 0 should be allowed, cost < 0 should raise ValueError\n"
                "        self._refill()\n"
                "        if self.tokens > cost:  # BUG 4: should be >=\n"
                "            self.tokens -= cost\n"
                "            return True\n"
                "        return False\n"
            ),
            "test_limiter.py": (
                "import pytest\n"
                "from limiter import TokenBucket\n\n"
                "def test_basic_burst_and_exact_boundary():\n"
                "    t = [0.0]\n"
                "    b = TokenBucket(rate=2.0, capacity=5.0, now_fn=lambda: t[0])\n"
                "    assert b.allow(5.0) is True\n"
                "    assert b.allow(1.0) is False\n\n"
                "def test_refill_capped_at_capacity():\n"
                "    t = [0.0]\n"
                "    b = TokenBucket(rate=10.0, capacity=5.0, now_fn=lambda: t[0])\n"
                "    assert b.allow(3.0) is True\n"
                "    t[0] = 100.0\n"
                "    assert b.allow(5.0) is True\n"
                "    assert b.allow(0.1) is False\n"
            ),
        },
        hidden_test_file="test_hidden_limiter.py",
        hidden_test_code=(
            "import pytest\n"
            "from limiter import TokenBucket\n\n"
            "def test_zero_and_negative_cost():\n"
            "    t = [0.0]\n"
            "    b = TokenBucket(rate=1.0, capacity=2.0, now_fn=lambda: t[0])\n"
            "    assert b.allow(0.0) is True\n"
            "    with pytest.raises(ValueError):\n"
            "        b.allow(-1.0)\n\n"
            "def test_clock_skew_backwards():\n"
            "    t = [10.0]\n"
            "    b = TokenBucket(rate=1.0, capacity=5.0, now_fn=lambda: t[0])\n"
            "    assert b.allow(2.0) is True\n"
            "    t[0] = 5.0\n"
            "    assert b.allow(3.0) is True\n"
            "    assert b.allow(1.0) is False\n"
        ),
    ),
    BenchTask(
        task_id="t02_cron_parser",
        category="parsing",
        prompt=(
            "Fix `cron_parser.py` so that 5-field cron expressions (minute, hour, dom, month, dow) "
            "correctly parse wildcards (`*`), steps (`*/n`, `a-b/n`), ranges (`a-b`), lists (`a,b,c`), "
            "and reject out-of-range or invalid step (<=0) values with ValueError. Run `pytest` to verify."
        ),
        files={
            "cron_parser.py": (
                "FIELD_BOUNDS = [\n"
                "    ('minute', 0, 59),\n"
                "    ('hour', 0, 23),\n"
                "    ('dom', 1, 31),\n"
                "    ('month', 1, 12),\n"
                "    ('dow', 0, 6),\n"
                "]\n\n"
                "def _parse_field(expr: str, lo: int, hi: int) -> list[int]:\n"
                "    vals = set()\n"
                "    for part in expr.split(','):\n"
                "        step = 1\n"
                "        if '/' in part:\n"
                "            part, step_s = part.split('/', 1)\n"
                "            step = int(step_s)\n"
                "        if part == '*':\n"
                "            start, end = lo, hi\n"
                "        elif '-' in part:\n"
                "            a, b = part.split('-', 1)\n"
                "            start, end = int(a), int(b)\n"
                "        else:\n"
                "            start = end = int(part)\n"
                "        # BUG: missing bounds check, step<=0 check, start>end check, and range excludes end\n"
                "        for v in range(start, end, step):\n"
                "            vals.add(v)\n"
                "    return sorted(vals)\n\n"
                "def parse_cron(expr: str) -> dict[str, list[int]]:\n"
                "    parts = expr.strip().split()\n"
                "    if len(parts) != 5:\n"
                "        raise ValueError('Cron must have 5 fields')\n"
                "    return {name: _parse_field(p, lo, hi) for (name, lo, hi), p in zip(FIELD_BOUNDS, parts)}\n"
            ),
            "test_cron.py": (
                "import pytest\n"
                "from cron_parser import parse_cron\n\n"
                "def test_basic_ranges_and_steps():\n"
                "    r = parse_cron('*/15 0 1,15 * 1-5')\n"
                "    assert r['minute'] == [0, 15, 30, 45]\n"
                "    assert r['hour'] == [0]\n"
                "    assert r['dom'] == [1, 15]\n"
                "    assert r['dow'] == [1, 2, 3, 4, 5]\n"
            ),
        },
        hidden_test_file="test_hidden_cron.py",
        hidden_test_code=(
            "import pytest\n"
            "from cron_parser import parse_cron\n\n"
            "def test_range_with_step_and_single_value():\n"
            "    r = parse_cron('5-20/5 23 31 12 0')\n"
            "    assert r['minute'] == [5, 10, 15, 20]\n"
            "    assert r['hour'] == [23]\n"
            "    assert r['dom'] == [31]\n"
            "    assert r['month'] == [12]\n"
            "    assert r['dow'] == [0]\n\n"
            "def test_invalid_inputs_raise():\n"
            "    for bad in ['*/0 * * * *', '60 * * * *', '10-5 * * * *', '* * 0 * *', '1 2 3']:\n"
            "        with pytest.raises(ValueError):\n"
            "            parse_cron(bad)\n"
        ),
    ),
    BenchTask(
        task_id="t03_dag_scheduler",
        category="algorithms",
        prompt=(
            "Fix the priority-aware topological DAG scheduler in `scheduler.py` (which uses `models.py`). "
            "When multiple tasks are ready, execute lower priority number first (ties broken lexicographically by task id). "
            "Detect cycles and missing dependency references by raising ValueError."
        ),
        files={
            "models.py": (
                "from dataclasses import dataclass, field\n\n"
                "@dataclass\n"
                "class TaskSpec:\n"
                "    id: str\n"
                "    priority: int = 10\n"
                "    deps: list[str] = field(default_factory=list)\n"
            ),
            "scheduler.py": (
                "from collections import defaultdict\n"
                "from models import TaskSpec\n\n"
                "def schedule(tasks: list[TaskSpec]) -> list[str]:\n"
                "    by_id = {t.id: t for t in tasks}\n"
                "    indeg = {t.id: len(t.deps) for t in tasks}\n"
                "    children = defaultdict(list)\n"
                "    for t in tasks:\n"
                "        for d in t.deps:\n"
                "            children[d].append(t.id)\n"
                "    # BUG 1: uses plain list pop(0) instead of priority heap; BUG 2: ignores missing deps/cycles/duplicate deps\n"
                "    ready = [t.id for t in tasks if indeg[t.id] == 0]\n"
                "    order = []\n"
                "    while ready:\n"
                "        cur = ready.pop(0)\n"
                "        order.append(cur)\n"
                "        for nxt in children[cur]:\n"
                "            indeg[nxt] -= 1\n"
                "            if indeg[nxt] == 0:\n"
                "                ready.append(nxt)\n"
                "    return order\n"
            ),
            "test_scheduler.py": (
                "import pytest\n"
                "from models import TaskSpec\n"
                "from scheduler import schedule\n\n"
                "def test_priority_order():\n"
                "    tasks = [\n"
                "        TaskSpec('deploy', priority=1, deps=['build', 'test']),\n"
                "        TaskSpec('test', priority=2, deps=['build']),\n"
                "        TaskSpec('lint', priority=1, deps=[]),\n"
                "        TaskSpec('build', priority=5, deps=[]),\n"
                "    ]\n"
                "    assert schedule(tasks) == ['lint', 'build', 'test', 'deploy']\n"
            ),
        },
        hidden_test_file="test_hidden_scheduler.py",
        hidden_test_code=(
            "import pytest\n"
            "from models import TaskSpec\n"
            "from scheduler import schedule\n\n"
            "def test_cycle_and_missing_dep_and_duplicates():\n"
            "    with pytest.raises(ValueError):\n"
            "        schedule([TaskSpec('a', deps=['b']), TaskSpec('b', deps=['a'])])\n"
            "    with pytest.raises(ValueError):\n"
            "        schedule([TaskSpec('a', deps=['nonexistent'])])\n"
            "    # Duplicate dep entries should not deadlock\n"
            "    assert schedule([TaskSpec('a'), TaskSpec('b', deps=['a', 'a'])]) == ['a', 'b']\n"
            "    # Lexicographical tie-break on equal priority\n"
            "    assert schedule([TaskSpec('z', priority=1), TaskSpec('a', priority=1)]) == ['a', 'z']\n"
        ),
    ),
    BenchTask(
        task_id="t04_lru_ttl_cache",
        category="data_structures",
        prompt=(
            "Fix `ttl_cache.py` so `LRUTTLCache` properly handles TTL expiration (expired entries are treated as misses "
            "and removed before capacity eviction), LRU recency updates on get/put, and hit/miss counters."
        ),
        files={
            "ttl_cache.py": (
                "from collections import OrderedDict\n\n"
                "class LRUTTLCache:\n"
                "    def __init__(self, capacity: int, default_ttl: float, now_fn=None):\n"
                "        if capacity <= 0:\n"
                "            raise ValueError('capacity must be > 0')\n"
                "        self.capacity = capacity\n"
                "        self.default_ttl = default_ttl\n"
                "        self.now_fn = now_fn or (lambda: 0.0)\n"
                "        self._data = OrderedDict()\n"
                "        self.hits = 0\n"
                "        self.misses = 0\n\n"
                "    def get(self, key, default=None):\n"
                "        if key not in self._data:\n"
                "            self.misses += 1\n"
                "            return default\n"
                "        val, exp = self._data[key]\n"
                "        # BUG 1: does not check expiration; BUG 2: does not move_to_end\n"
                "        self.hits += 1\n"
                "        return val\n\n"
                "    def put(self, key, value, ttl=None):\n"
                "        exp = self.now_fn() + (self.default_ttl if ttl is None else ttl)\n"
                "        self._data[key] = (value, exp)\n"
                "        # BUG 3: does not purge expired before evicting live entries; does not move_to_end on update\n"
                "        if len(self._data) > self.capacity:\n"
                "            self._data.popitem(last=False)\n"
            ),
            "test_ttl_cache.py": (
                "from ttl_cache import LRUTTLCache\n\n"
                "def test_lru_and_ttl():\n"
                "    t = [0.0]\n"
                "    c = LRUTTLCache(capacity=2, default_ttl=10.0, now_fn=lambda: t[0])\n"
                "    c.put('a', 1)\n"
                "    c.put('b', 2)\n"
                "    assert c.get('a') == 1  # 'a' is now MRU\n"
                "    c.put('c', 3)  # should evict 'b', not 'a'\n"
                "    assert c.get('b') is None\n"
                "    assert c.get('a') == 1\n"
                "    t[0] = 10.0\n"
                "    assert c.get('a') is None\n"
            ),
        },
        hidden_test_file="test_hidden_ttl_cache.py",
        hidden_test_code=(
            "from ttl_cache import LRUTTLCache\n\n"
            "def test_purge_expired_before_eviction_and_counters():\n"
            "    t = [0.0]\n"
            "    c = LRUTTLCache(capacity=2, default_ttl=5.0, now_fn=lambda: t[0])\n"
            "    c.put('old', 1, ttl=2.0)\n"
            "    c.put('keep', 2, ttl=20.0)\n"
            "    t[0] = 3.0\n"
            "    c.put('new', 3, ttl=20.0)  # 'old' is expired so 'keep' must NOT be evicted\n"
            "    assert c.get('keep') == 2\n"
            "    assert c.get('new') == 3\n"
            "    assert c.get('old') is None\n"
            "    assert c.hits == 2 and c.misses == 1\n"
        ),
    ),
    BenchTask(
        task_id="t05_invoice_ledger",
        category="finance_precision",
        prompt=(
            "Fix `ledger.py` for multi-currency invoice billing and refunds. "
            "Check `incident.log` and `test_ledger.py`. Ensure exact Decimal arithmetic (HALF_UP to 2 decimal places), "
            "idempotent charge keys, and refund bounds checking (cannot refund more than remaining refundable balance)."
        ),
        files={
            "incident.log": _noisy_log(
                "billing",
                180,
                92,
                "ValueError: float rounding drift 0.1+0.2=0.30000000000000004 and duplicate idempotency_key double-charged",
            ),
            "ledger.py": (
                "from decimal import Decimal\n\n"
                "class InvoiceLedger:\n"
                "    def __init__(self):\n"
                "        self.charges = {}  # id -> dict\n"
                "        self.refunds = {}  # charge_id -> total refunded\n\n"
                "    def charge(self, charge_id: str, amount: str, tax_rate: str = '0.00') -> Decimal:\n"
                "        # BUG 1: float arithmetic instead of Decimal; BUG 2: not idempotent\n"
                "        total = float(amount) * (1.0 + float(tax_rate))\n"
                "        total_d = Decimal(str(round(total, 2)))\n"
                "        self.charges[charge_id] = total_d\n"
                "        self.refunds[charge_id] = Decimal('0.00')\n"
                "        return total_d\n\n"
                "    def refund(self, charge_id: str, amount: str) -> Decimal:\n"
                "        if charge_id not in self.charges:\n"
                "            raise KeyError(charge_id)\n"
                "        amt = Decimal(amount)\n"
                "        # BUG 3: does not prevent negative refund or over-refunding\n"
                "        self.refunds[charge_id] += amt\n"
                "        return self.charges[charge_id] - self.refunds[charge_id]\n"
            ),
            "test_ledger.py": (
                "from decimal import Decimal\n"
                "import pytest\n"
                "from ledger import InvoiceLedger\n\n"
                "def test_decimal_half_up_and_idempotency():\n"
                "    lg = InvoiceLedger()\n"
                "    t1 = lg.charge('c1', '10.05', tax_rate='0.05')  # 10.5525 -> 10.55\n"
                "    t2 = lg.charge('c2', '10.05', tax_rate='0.055')  # 10.60275 -> 10.60\n"
                "    t3 = lg.charge('c3', '1.00', tax_rate='0.005')  # 1.005 -> 1.01 (HALF_UP)\n"
                "    assert t1 == Decimal('10.55')\n"
                "    assert t2 == Decimal('10.60')\n"
                "    assert t3 == Decimal('1.01')\n"
                "    # Idempotent repeat returns original amount without resetting refunds\n"
                "    lg.refund('c1', '5.00')\n"
                "    assert lg.charge('c1', '10.05', tax_rate='0.05') == Decimal('10.55')\n"
                "    assert lg.refund('c1', '5.55') == Decimal('0.00')\n"
            ),
        },
        hidden_test_file="test_hidden_ledger.py",
        hidden_test_code=(
            "from decimal import Decimal\n"
            "import pytest\n"
            "from ledger import InvoiceLedger\n\n"
            "def test_over_refund_and_negative_rejected():\n"
            "    lg = InvoiceLedger()\n"
            "    lg.charge('c1', '20.00', '0.10')  # 22.00\n"
            "    assert lg.refund('c1', '10.00') == Decimal('12.00')\n"
            "    with pytest.raises(ValueError):\n"
            "        lg.refund('c1', '12.01')\n"
            "    with pytest.raises(ValueError):\n"
            "        lg.refund('c1', '-1.00')\n"
            "    with pytest.raises(ValueError):\n"
            "        lg.charge('c2', '-5.00')\n"
        ),
    ),
    BenchTask(
        task_id="t06_semver_resolver",
        category="versioning",
        prompt=(
            "Fix `semver.py` so `satisfies(version, constraint)` handles comma-separated constraints, "
            "`>=`, `<=`, `>`, `<`, `==`, caret (`^1.2.3`, `^0.2.3`, `^0.0.3`), tilde (`~1.2.3`), "
            "and pre-release precedence (`1.0.0-alpha < 1.0.0`)."
        ),
        files={
            "semver.py": (
                "import re\n\n"
                "def parse_version(v: str) -> tuple[int, int, int, str]:\n"
                "    m = re.fullmatch(r'(\\d+)\\.(\\d+)\\.(\\d+)(?:-([0-9A-Za-z.-]+))?', v.strip())\n"
                "    if not m:\n"
                "        raise ValueError(f'Invalid semver: {v}')\n"
                "    return int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4) or ''\n\n"
                "def cmp_version(a: str, b: str) -> int:\n"
                "    va, vb = parse_version(a), parse_version(b)\n"
                "    # BUG: '' < 'alpha' in Python tuples, which reverses semver pre-release order!\n"
                "    if va < vb:\n"
                "        return -1\n"
                "    if va > vb:\n"
                "        return 1\n"
                "    return 0\n\n"
                "def satisfies(version: str, constraint: str) -> bool:\n"
                "    for part in constraint.split(','):\n"
                "        p = part.strip()\n"
                "        if p.startswith('^'):\n"
                "            maj, min_, pat, _ = parse_version(p[1:])\n"
                "            # BUG: caret on 0.x.y and 0.0.x is wrong\n"
                "            upper = f'{maj + 1}.0.0'\n"
                "            if not (cmp_version(version, p[1:]) >= 0 and cmp_version(version, upper) < 0):\n"
                "                return False\n"
                "        elif p.startswith('~'):\n"
                "            maj, min_, pat, _ = parse_version(p[1:])\n"
                "            upper = f'{maj}.{min_ + 1}.0'\n"
                "            if not (cmp_version(version, p[1:]) >= 0 and cmp_version(version, upper) < 0):\n"
                "                return False\n"
                "        elif p.startswith('>='):\n"
                "            if cmp_version(version, p[2:]) < 0:\n"
                "                return False\n"
                "        elif p.startswith('<='):\n"
                "            if cmp_version(version, p[2:]) > 0:\n"
                "                return False\n"
                "        elif p.startswith('>'):\n"
                "            if cmp_version(version, p[1:]) <= 0:\n"
                "                return False\n"
                "        elif p.startswith('<'):\n"
                "            if cmp_version(version, p[1:]) >= 0:\n"
                "                return False\n"
                "        elif p.startswith('=='):\n"
                "            if cmp_version(version, p[2:]) != 0:\n"
                "                return False\n"
                "    return True\n"
            ),
            "test_semver.py": (
                "from semver import cmp_version, satisfies\n\n"
                "def test_prerelease_and_caret():\n"
                "    assert cmp_version('1.0.0-alpha', '1.0.0') < 0\n"
                "    assert satisfies('0.2.5', '^0.2.3') is True\n"
                "    assert satisfies('0.3.0', '^0.2.3') is False\n"
                "    assert satisfies('0.0.3', '^0.0.3') is True\n"
                "    assert satisfies('0.0.4', '^0.0.3') is False\n"
            ),
        },
        hidden_test_file="test_hidden_semver.py",
        hidden_test_code=(
            "from semver import cmp_version, satisfies\n\n"
            "def test_compound_and_tilde():\n"
            "    assert cmp_version('1.0.0-alpha.2', '1.0.0-alpha.10') < 0\n"
            "    assert satisfies('1.2.9', '~1.2.3') is True\n"
            "    assert satisfies('1.3.0', '~1.2.3') is False\n"
            "    assert satisfies('1.5.0', '>=1.2.0, <2.0.0') is True\n"
            "    assert satisfies('2.0.0-rc.1', '>=1.2.0, <2.0.0') is True\n"
        ),
    ),
    BenchTask(
        task_id="t07_circuit_breaker",
        category="resilience",
        prompt=(
            "Fix `breaker.py` implementing a 3-state CircuitBreaker (`CLOSED`, `OPEN`, `HALF_OPEN`). "
            "After `failure_threshold` consecutive failures in CLOSED, transition to OPEN for `recovery_timeout` seconds. "
            "Once timeout elapses, allow up to `half_open_max_calls` trial calls in HALF_OPEN; "
            "if a trial succeeds, reset to CLOSED; if a trial fails, immediately reopen."
        ),
        files={
            "breaker.py": (
                "class CircuitOpenError(RuntimeError):\n"
                "    pass\n\n"
                "class CircuitBreaker:\n"
                "    def __init__(self, failure_threshold: int = 3, recovery_timeout: float = 10.0, half_open_max_calls: int = 1, now_fn=None):\n"
                "        self.failure_threshold = failure_threshold\n"
                "        self.recovery_timeout = recovery_timeout\n"
                "        self.half_open_max_calls = half_open_max_calls\n"
                "        self.now_fn = now_fn or (lambda: 0.0)\n"
                "        self.state = 'CLOSED'\n"
                "        self.failures = 0\n"
                "        self.opened_at = None\n"
                "        self.half_open_calls = 0\n\n"
                "    def call(self, fn, *args, **kwargs):\n"
                "        # BUG: never transitions OPEN -> HALF_OPEN, never resets failures on success\n"
                "        if self.state == 'OPEN':\n"
                "            raise CircuitOpenError('Circuit is OPEN')\n"
                "        try:\n"
                "            res = fn(*args, **kwargs)\n"
                "            return res\n"
                "        except Exception:\n"
                "            self.failures += 1\n"
                "            if self.failures >= self.failure_threshold:\n"
                "                self.state = 'OPEN'\n"
                "                self.opened_at = self.now_fn()\n"
                "            raise\n"
            ),
            "test_breaker.py": (
                "import pytest\n"
                "from breaker import CircuitBreaker, CircuitOpenError\n\n"
                "def test_lifecycle():\n"
                "    t = [0.0]\n"
                "    cb = CircuitBreaker(failure_threshold=2, recovery_timeout=5.0, now_fn=lambda: t[0])\n"
                "    def boom(): raise ValueError('fail')\n"
                "    for _ in range(2):\n"
                "        with pytest.raises(ValueError):\n"
                "            cb.call(boom)\n"
                "    assert cb.state == 'OPEN'\n"
                "    with pytest.raises(CircuitOpenError):\n"
                "        cb.call(lambda: 1)\n"
                "    t[0] = 6.0\n"
                "    assert cb.call(lambda: 42) == 42\n"
                "    assert cb.state == 'CLOSED'\n"
            ),
        },
        hidden_test_file="test_hidden_breaker.py",
        hidden_test_code=(
            "import pytest\n"
            "from breaker import CircuitBreaker, CircuitOpenError\n\n"
            "def test_half_open_failure_reopens_and_success_resets_counter():\n"
            "    t = [0.0]\n"
            "    cb = CircuitBreaker(failure_threshold=2, recovery_timeout=5.0, half_open_max_calls=1, now_fn=lambda: t[0])\n"
            "    def boom(): raise RuntimeError('x')\n"
            "    with pytest.raises(RuntimeError): cb.call(boom)\n"
            "    assert cb.call(lambda: 'ok') == 'ok'  # resets consecutive failures!\n"
            "    with pytest.raises(RuntimeError): cb.call(boom)\n"
            "    assert cb.state == 'CLOSED'\n"
            "    with pytest.raises(RuntimeError): cb.call(boom)\n"
            "    assert cb.state == 'OPEN'\n"
            "    t[0] = 5.0\n"
            "    with pytest.raises(RuntimeError): cb.call(boom)  # half-open probe fails -> reopens at t=5\n"
            "    assert cb.state == 'OPEN'\n"
            "    t[0] = 8.0\n"
            "    with pytest.raises(CircuitOpenError): cb.call(lambda: 1)\n"
        ),
    ),
    BenchTask(
        task_id="t08_config_merger",
        category="config_systems",
        prompt=(
            "Fix `config_loader.py` to support deep merging nested dicts (without mutating inputs), "
            "replacing lists (not concatenating unless `merge_lists=True`), and resolving `${VAR}` and `${VAR:default}` "
            "environment placeholders recursively across dicts and lists. Missing required `${VAR}` must raise KeyError."
        ),
        files={
            "config_loader.py": (
                "import re\n\n"
                "def deep_merge(base: dict, override: dict, merge_lists: bool = False) -> dict:\n"
                "    # BUG 1: mutates base in place and shallow-overwrites nested dicts\n"
                "    base.update(override)\n"
                "    return base\n\n"
                "def interpolate(obj, env: dict[str, str]):\n"
                "    # BUG 2: does not handle default values ${VAR:default} or missing keys or lists\n"
                "    if isinstance(obj, str):\n"
                "        return re.sub(r'\\$\\{([^}]+)\\}', lambda m: env.get(m.group(1), ''), obj)\n"
                "    if isinstance(obj, dict):\n"
                "        return {k: interpolate(v, env) for k, v in obj.items()}\n"
                "    return obj\n"
            ),
            "test_config.py": (
                "import pytest\n"
                "from config_loader import deep_merge, interpolate\n\n"
                "def test_deep_merge_non_mutating():\n"
                "    a = {'db': {'host': 'localhost', 'port': 5432}, 'tags': ['a']}\n"
                "    b = {'db': {'port': 6432}, 'tags': ['b']}\n"
                "    m = deep_merge(a, b)\n"
                "    assert m == {'db': {'host': 'localhost', 'port': 6432}, 'tags': ['b']}\n"
                "    assert a['db']['port'] == 5432\n"
            ),
        },
        hidden_test_file="test_hidden_config.py",
        hidden_test_code=(
            "import pytest\n"
            "from config_loader import deep_merge, interpolate\n\n"
            "def test_interpolate_defaults_lists_and_missing():\n"
            "    cfg = {'url': 'http://${HOST:127.0.0.1}:${PORT}', 'items': ['${A}', '${B:fallback}']}\n"
            "    res = interpolate(cfg, {'PORT': '8080', 'A': 'ok'})\n"
            "    assert res == {'url': 'http://127.0.0.1:8080', 'items': ['ok', 'fallback']}\n"
            "    with pytest.raises(KeyError):\n"
            "        interpolate({'x': '${MISSING}'}, {})\n"
            "    assert deep_merge({'xs': [1]}, {'xs': [2]}, merge_lists=True) == {'xs': [1, 2]}\n"
        ),
    ),
]


def materialize_task(task: BenchTask, dest_dir: Path, include_hidden: bool = False) -> None:
    """Write a frozen task's files into an isolated sandbox directory."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    for rel_path, content in task.files.items():
        p = dest_dir / rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    if include_hidden:
        hp = dest_dir / task.hidden_test_file
        hp.write_text(task.hidden_test_code, encoding="utf-8")
