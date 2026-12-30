"""QVC runboard. Read-only Textual monitor for Slurm arrays and JSON task feeds."""

import argparse
import csv
import json
import re
import time
from collections import Counter, deque
from pathlib import Path
from statistics import median

from rich.table import Table
from rich.text import Text
from textual import work, events
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import DataTable, Static, Footer, Input
from textual.binding import Binding
from textual.theme import Theme
from source import HERE, fetch, cache

LIME, PINK, ORANGE, RED, DIM, FG, VIOLET = (
    "#a6e22e",
    "#f92672",
    "#fd971f",
    "#ff6188",
    "#bcbcae",
    "#f8f8f2",
    "#ae81ff",
)
COLORS = {"Ready": LIME, "Active": PINK, "Queued": ORANGE, "Failed": RED, "Other": DIM}
FILTERS = ["Active", "All", "Queued", "Ready", "Failed", "Other"]


def state(t):
    c = t.get("code", "?")
    if c in ("R", "CG", "RUNNING", "COMPLETING"):
        return "Active"
    if c in ("PD", "CF", "PENDING", "CONFIGURING"):
        return "Queued"
    if c.split("+")[0] in (
        "CA",
        "F",
        "TO",
        "OOM",
        "NF",
        "CANCELLED",
        "FAILED",
        "TIMEOUT",
        "NODE_FAIL",
        "OUT_OF_MEMORY",
        "PREEMPTED",
        "BOOT_FAIL",
        "DEADLINE",
    ):
        return "Failed"
    if t.get("verified"):
        return "Ready"
    return "Other"


def txt(s="", color=FG):
    return Text(str(s), style=color, no_wrap=True, overflow="ellipsis")


def duration(n):
    n = max(0, int(n))
    return (
        f"{n//3600}h {n%3600//60:02}m"
        if n >= 3600
        else f"{n//60}m {n%60:02}s" if n >= 60 else f"{n}s"
    )


def bar(f, n=16, color=LIME):
    f = min(1, max(0, f))
    k = round(n * f)
    if 0 < f < 1:
        k = max(1, min(n - 1, k))
    return txt("━" * k, color) + txt("━" * (n - k), "#424339")


def counts(rows):
    c = Counter(state(r) for r in rows)
    return c


def key(t):
    return f"{t['job']}_{t['index']}"


class Help(ModalScreen):
    BINDINGS = [("escape", "dismiss", "Back"), ("question_mark", "dismiss", "Back")]

    def compose(self):
        yield Static(
            """[bold #a6e22e]✦  RUNBOARD     /     Guide[/]

[bold]↑ ↓[/]   Inspect a task             [bold]Enter[/]   Toggle details
[bold]f[/]     Cycle task states          [bold]a[/]       Cycle arrays
[bold]/[/]     Search IDs, machines, nodes or phases
[bold]Esc[/]   Clear filters or close this guide
[bold]n[/]     Next experiment           [bold]r[/]       Refresh
[bold]q[/]     Close dashboard only

[bold #f92672]Reading the display[/]
Ready counts finished tasks with a validated result.
For a plain Slurm feed, Ready means scheduler completion.
Other includes unverified completions and unknown states.
Progress and ETA refer to the current stage. A dash
means there is no reliable time estimate. A completed
Adam stage does not count as a completed fit.

[bold #fd971f]Offline[/] keeps the last good snapshot and its timestamp.
The dashboard never cancels, submits or reprioritizes jobs.""",
            id="helpbox",
        )


class Board(App):
    CSS_PATH = "board.tcss"
    TITLE = "QVC • Runboard"
    BINDINGS = [
        ("f", "filter", "State"),
        ("a", "array", "Array"),
        ("slash", "find", "Search"),
        ("enter", "detail", "Details"),
        ("n", "next", "Project"),
        ("r", "reload", "Refresh"),
        ("question_mark", "help", "Help"),
        ("q", "quit", "Quit"),
        Binding("escape", "reset", "Reset", show=False),
    ]

    def __init__(self, configs, offline=False):
        super().__init__()
        self.register_theme(
            Theme(
                name="monokai-bright",
                primary=LIME,
                secondary=VIOLET,
                accent=PINK,
                foreground=FG,
                background="#080908",
                surface="#11120f",
                panel="#21221d",
                success=LIME,
                warning=ORANGE,
                error=RED,
                dark=True,
            )
        )
        self.theme = "monokai-bright"
        self.configs = configs
        self.offline = offline
        self.project = 0
        self.reading = False
        self.logbook = deque(maxlen=24)
        self.drawer = False
        self.cols = ()
        self.selected = None
        self.rows = {}
        self.data = {}
        self.error = ""
        self.query_text = ""
        self.array = 0
        self.filter_index = 0
        self.next_update = 0
        self.metrics = {}

    def compose(self) -> ComposeResult:
        yield Static(id="top")
        yield Static(id="notice", markup=False)
        with Horizontal(id="cards"):
            for i in range(5):
                yield Static(id=f"c{i}", classes="metric")
        yield Static(id="runs")
        with Horizontal(id="body"):
            with Vertical(id="feed"):
                yield Static(id="activity")
                yield Input(
                    id="find",
                    placeholder="Object, machine, array, stage or node   ·   Enter to return",
                )
                yield DataTable(
                    id="tasks",
                    cursor_type="row",
                    cursor_foreground_priority="renderable",
                    zebra_stripes=True,
                    show_row_labels=False,
                )
            with VerticalScroll(id="rail"):
                yield Static(id="detail")
                yield Static(id="events")
        yield Footer()

    def on_mount(self):
        self.open_project()
        self.set_interval(1, self.tick)
        self.query_one(DataTable).focus()

    def open_project(self):
        self.cfg = self.configs[self.project]
        self.runs = {str(r["job"]): r for r in self.cfg["runs"]}
        self.interval = max(15, int(self.cfg.get("interval", 60)))
        self.array = 0
        self.filter_index = 0
        self.query_text = ""
        self.query_one(Input).value = ""
        self.query_one(Input).display = False
        self.selected = None
        self.logbook.clear()
        self.error = ""
        self.data = {}
        self.metrics = {}
        self.saved = {}
        try:
            self.data = json.loads(cache(self.cfg).read_text())
        except (OSError, ValueError):
            pass
        self.render_board()
        self.action_reload()

    def action_help(self):
        self.push_screen(Help())

    def action_reload(self):
        if not self.reading:
            self.reading = True
            self.poll(self.project, self.cfg)

    @work(thread=True)
    def poll(self, project, cfg):
        try:
            data = json.loads(cache(cfg).read_text()) if self.offline else fetch(cfg)
            self.call_from_thread(self.received, project, data, "")
        except Exception as ex:
            self.call_from_thread(self.received, project, {}, str(ex))

    def received(self, project, data, error):
        self.reading = False
        if self.project != project:
            self.action_reload()
            return
        self.next_update = time.time() + self.interval
        self.error = error
        if not error:
            old = {key(t): t for t in self.data.get("tasks", [])}
            prev = self.data.get("at")
            self.data = data
            now = time.strftime("%H:%M")
            changes = Counter()
            for t in data["tasks"]:
                o = old.get(key(t))
                if not o:
                    continue
                if state(t) != state(o) or t.get("phase") != o.get("phase"):
                    changes[
                        (t["job"], t.get("phase") if state(t) == "Active" else state(t))
                    ] += 1
            if changes:
                for (j, phase), n in changes.items():
                    self.logbook.appendleft(
                        (now, f"{self.runs[j]['name']}  ·  {n} → {phase or 'Active'}")
                    )
            elif not self.logbook:
                self.logbook.appendleft(
                    (now, "Snapshot loaded" if prev else "Connected")
                )
        self.render_board()

    def tick(self):
        if not self.offline and time.time() >= self.next_update:
            self.action_reload()
        self.header()

    def on_resize(self, event: events.Resize):
        if hasattr(self, "cfg"):
            self.call_after_refresh(self.render_board)

    def header(self):
        when = self.data.get("at")
        age = time.time() - when if when else 0
        status, color = (
            ("OFFLINE", RED)
            if self.error
            else (
                ("CACHED", ORANGE)
                if self.offline
                else (
                    ("READING", PINK)
                    if self.reading
                    else (
                        ("STALE", ORANGE) if age > 2 * self.interval else ("LIVE", LIME)
                    )
                )
            )
        )
        line = (
            txt("✦  QVC", f"bold {LIME}")
            + txt("   /   ", DIM)
            + txt(self.cfg["title"], "bold " + FG)
        )
        if self.size.width > 92:
            line += txt("    " + getattr(self, "location", "").upper(), DIM)
        end = txt("● " + status, "bold " + color)
        if when:
            end += txt(
                "   "
                + time.strftime("%H:%M:%S", time.localtime(when))
                + "  ·  "
                + duration(age)
                + " ago",
                DIM,
            )
        if self.size.width > 120 and not self.offline:
            end += txt(f"    ↻ {self.interval}s", DIM)
        line += txt(" " * max(2, self.size.width - len(line) - len(end) - 5)) + end
        self.query_one("#top", Static).update(line)

    def render_board(self):
        width = self.size.width
        slim = width < 114
        self.set_class(slim, "compact")
        self.set_class(self.size.height < 28, "short")
        rail = self.query_one("#rail")
        rail.display = (not slim) != self.drawer
        self.query_one("#feed").display = not (slim and self.drawer)
        rail.styles.width = "100%" if slim else "32%"
        notice = self.query_one("#notice", Static)
        msg = self.error or "  ".join(self.data.get("warnings", []))
        notice.display = bool(msg)
        notice.update(("Refresh failed · " if self.error else "") + msg)
        rows = [dict(t, machine=self.machine(t)) for t in self.data.get("tasks", [])]
        machines = {t["machine"] for t in rows}
        self.location = (
            next(iter(machines))
            if len(machines) == 1
            else ("Multiple machines" if machines else "")
        )
        self.header()
        extra = self.data.get("other_active", []) if not self.cfg.get("worker_only") else []
        active = Counter(t["machine"] for t in rows + extra if state(t) == "Active")
        breakdown = "  ·  ".join(f"{host} {n}" for host, n in sorted(active.most_common(), key=lambda item: item[0] != "Vega"))
        self.rows = {key(t): t for t in rows + extra}
        c = counts(rows)
        total = sum(r["count"] for r in self.runs.values())
        ids = {t.get("oid") for t in rows if t.get("oid")}
        matched = sum(
            v == len(self.runs)
            for v in Counter(
                t.get("oid") for t in rows if state(t) == "Ready" and t.get("oid")
            ).values()
        )
        for i, (name, num, hint, color) in enumerate(
            [
                (
                    "READY",
                    f"{c['Ready']}/{total}",
                    f"{c['Ready']/total:.1%} of tasks",
                    LIME,
                ),
                ("RUNNING TOTAL" if extra else "RUNNING", sum(active.values()), breakdown or "Across all arrays", PINK),
                ("QUEUED", c["Queued"], "Waiting or paused", ORANGE),
                (
                    "FAILED",
                    c["Failed"],
                    f"{c['Other']} other states",
                    RED if c["Failed"] else DIM,
                ),
                (
                    "MATCHED" if ids else "ARRAYS",
                    f"{matched}/{len(ids)}" if ids else len(self.runs),
                    "All arms ready" if ids else "Tracked jobs",
                    VIOLET,
                ),
            ]
        ):
            content = Text()
            content.append(name + "\n", style=f"bold {color}")
            content.append(str(num) if rows else "—", style="bold " + FG)
            content.append("\n" + (hint if rows else "Waiting"), style=DIM)
            self.query_one("#c" + str(i), Static).update(content)
        table = Table.grid(expand=True, padding=(0, 1))
        specs = [
            ("ARRAY", None),
            ("JOB", 9),
            ("READY", 9),
            ("PROGRESS", None),
            ("RUN", 5),
            ("WAIT", 6),
            ("FAIL", 5),
            ("OTHER", 6),
        ]
        if width < 85:
            specs = [p for p in specs if p[0] not in ("JOB", "OTHER")]
        for k, w in specs:
            table.add_column(
                width=w,
                ratio=(2 if k == "PROGRESS" else 1) if not w else None,
                justify="left" if not w else "right",
                no_wrap=True,
            )
        table.add_row(*[txt(k, DIM) for k, _ in specs])
        self.metrics = {}
        if self.cfg.get("analysis"):
            try:
                with Path(self.cfg["analysis"]).open() as file:
                    pairs = list(csv.DictReader(file))
                for r in self.runs.values():
                    subset = [t for t in pairs if t["arm"] == r["key"]]
                    if subset:
                        self.metrics[r["key"]] = (
                            len(subset),
                            median(float(t["dA"]) for t in subset),
                            median(float(t["dm"]) for t in subset),
                        )
            except (OSError, KeyError, TypeError, ValueError):
                pass
        for i, (j, r) in enumerate(self.runs.items(), 1):
            sub = [t for t in rows if t["job"] == j]
            count = counts(sub)
            n = count["Ready"]
            k = r["count"]
            blen = max(5, min(100, (width - 54) * 2 // 3 - 10))
            cells = {
                "ARRAY": txt(
                    ("▸ " if self.array == i else "  ") + r["name"],
                    LIME if self.array == i else FG,
                ),
                "JOB": txt("Vega" if self.cfg.get("worker_only") else j, DIM),
                "READY": txt(f"{n}/{k}" if sub else "—", LIME),
                "PROGRESS": bar(n / k, blen) + txt(f" {n/k:5.1%}", DIM),
            }
            for a, b in zip(
                ("RUN", "WAIT", "FAIL", "OTHER"),
                ("Active", "Queued", "Failed", "Other"),
            ):
                cells[a] = txt(count[b] if sub else "—", COLORS[b] if count[b] else DIM)
            table.add_row(*(cells[k] for k, _ in specs))
        self.query_one("#runs", Static).update(table)
        self.fill()

    def machine(self, task):
        run = self.runs[task["job"]]
        raw = (
            task.get("machine")
            or task.get("host")
            or run.get("machine")
            or self.cfg.get("machine")
            or self.cfg.get("host")
            or "Unknown"
        )
        host = raw.rsplit("@", 1)[-1]
        return {
            "bouchet": "Bouchet",
            "vega": "Vega",
            "local": "Local",
            "laptop": "Laptop",
        }.get(host.split(".")[0].lower(), host)

    def fill(self):
        t = self.query_one(DataTable)
        w = self.size.width
        rail = self.query_one("#rail").display
        room = w - (min(72, max(40, int(0.32 * w))) + 2 if rail and w >= 114 else 0) - 5
        subset = (
            sorted(self.rows.values(), key=lambda t: t["machine"] != "Vega")
            if self.cfg.get("worker_root")
            else list(self.rows.values())
        )
        focus = list(self.runs.values())[self.array - 1] if self.array else None
        if focus:
            subset = [r for r in subset if r["job"] == focus["job"]]
        group = FILTERS[self.filter_index]
        if group != "Active":
            subset = [r for r in subset if not str(r["index"]).startswith("VB")]
        if group != "All":
            subset = [r for r in subset if state(r) == group]
        if self.query_text:
            subset = [
                r
                for r in subset
                if self.query_text
                in (key(r) + " " + str(r) + " " + self.runs[r["job"]]["name"]).lower()
            ]
        line = txt(f"{group.upper()}   {len(subset)}", "bold " + PINK) + txt(
            "    /    " + (focus["name"] if focus else "All arrays"), DIM
        )
        if any(str(r["index"]).startswith("VB") for r in subset):
            line += txt("    ·    V = main    VB = boundary", VIOLET)
        if self.query_text:
            line += txt("    ·    " + self.query_text, ORANGE)
        if not subset:
            line += txt("    f  change state", ORANGE)
        self.query_one("#activity", Static).update(line)
        names = [
            ("Task", 6),
            ("Object", 9),
            ("Machine", 10),
            ("Array", 14),
            ("Stage", 13),
            ("Progress", max(11, min(36, room - 92))),
            ("Elapsed", 10),
            ("Stage ETA", 10),
            ("Node", 14),
            ("Redshift", 9),
            ("Log age", 9),
        ]
        for cutoff, drop in [
            (154, "Log age"),
            (140, "Redshift"),
            (118, "Node"),
            (95, "Elapsed"),
            (86, "Array"),
            (70, "Stage ETA"),
            (58, "Task"),
        ]:
            if room < cutoff:
                names = [p for p in names if p[0] != drop]
        # Use the available space for the bar after hiding secondary columns.
        free = (
            room
            - 2 * len(names)
            - sum(size for name, size in names if name != "Progress")
            - 2
        )
        names = [
            (name, max(11, min(72, free)) if name == "Progress" else size)
            for name, size in names
        ]
        with self.batch_update():
            prior = self.selected
            if self.cols != names:
                t.clear(columns=True)
                for name, size in names:
                    t.add_column(name, width=size)
                self.cols = names
            else:
                t.clear()
            pos = 0
            for i, row in enumerate(subset):
                st = state(row)
                phase = row.get("phase", "Running") if st == "Active" else st
                if st == "Other":
                    phase = (
                        "Validating"
                        if row["code"] in ("CD", "COMPLETED")
                        else row["code"]
                    )
                color = {
                    "Sampling": LIME,
                    "Warmup": "#e6db74",
                    "Full Adam": VIOLET,
                }.get(phase, COLORS[st])
                length = dict(names)["Progress"]
                if row.get("total") and st == "Active":
                    frac = row["n"] / row["total"]
                    progress = bar(frac, length - 6, color) + txt(f"{frac:5.0%}", color)
                elif st == "Ready":
                    progress = bar(1, length - 6) + txt(" 100%", LIME)
                elif st == "Active":
                    progress = txt("•••", color)
                else:
                    progress = txt(row.get("reason", "—"), DIM)
                vals = [
                    txt(row["index"], DIM),
                    txt(row.get("oid") or "—", "bold " + FG),
                    txt(
                        row["machine"],
                        {"Bouchet": LIME, "Vega": VIOLET, "Laptop": ORANGE}.get(
                            row["machine"], FG
                        ),
                    ),
                    txt(self.runs[row["job"]]["name"]),
                    txt(phase, color),
                    progress,
                    txt(row.get("elapsed", "—")),
                    txt(row.get("eta") or "—", DIM),
                    txt(row.get("node") or row.get("sample_group", "—").title(), DIM),
                    txt(f"{float(row['z']):.3f}" if row.get("z") else "—"),
                    txt(
                        (
                            duration(time.time() - row["mtime"])
                            if row.get("mtime")
                            else "—"
                        ),
                        DIM,
                    ),
                ]
                rec = dict(
                    zip(
                        [
                            "Task",
                            "Object",
                            "Machine",
                            "Array",
                            "Stage",
                            "Progress",
                            "Elapsed",
                            "Stage ETA",
                            "Node",
                            "Redshift",
                            "Log age",
                        ],
                        vals,
                    )
                )
                t.add_row(*(rec[name] for name, _ in names), key=key(row))
                if key(row) == prior:
                    pos = i
            self.selected = key(subset[pos]) if subset else None
            if subset:
                t.move_cursor(row=pos, animate=False)
        self.inspect_task()

    def on_data_table_row_selected(self, e):
        self.action_detail()

    def on_data_table_row_highlighted(self, e):
        if e.row_key.value in self.rows:
            self.selected = e.row_key.value
            self.inspect_task()

    def inspect_task(self):
        r = self.rows.get(self.selected)
        content = Text()

        def label(s):
            content.append(s + "\n", style="bold " + LIME)

        def pair(k, v, color=FG):
            content.append(f"{k:<13}", style=DIM)
            content.append(str(v) + "\n", style=color)

        label("TASK INSPECTOR")
        if r:
            run = self.runs[r["job"]]
            pair(
                "Task",
                run["name"]
                + "   ·   "
                + (
                    r["index"]
                    if r["machine"] == "Vega" and str(r["index"]).startswith("V")
                    else key(r)
                ),
            )
            pair("Target" if state(r) == "Queued" else "Machine", r["machine"])
            if r.get("oid"):
                pair(
                    "Quasar",
                    r["oid"] + ("    z = %.3f" % float(r["z"]) if r.get("z") else ""),
                )
            if r.get("faint"):
                pair("Brightness", "Faint" if r["faint"] == "True" else "Bright")
            pair(
                "State",
                r.get("phase", r["code"]) if state(r) == "Active" else r["code"],
                COLORS[state(r)],
            )
            if r.get("total"):
                pair(
                    "Stage",
                    f"{r['n']:,} / {r['total']:,}   ·   {r['n']/r['total']:.1%}",
                )
            if r.get("elapsed"):
                pair("Elapsed", r["elapsed"])
            if r.get("node"):
                pair("Node", r["node"])
            elif r.get("reason"):
                pair("Reason", r["reason"])
            if r.get("div") is not None:
                pair("Divergences", r["div"], ORANGE)
            if r.get("mtime"):
                pair("Log age", duration(time.time() - r["mtime"]))
            line = r.get("log", "")
            if line:
                rate = re.search(r"([\d.]+)\s*(s/it|it/s)", line)
                steps = re.search(r"(\d+) steps of size", line)
                acc = re.search(r"acc\. prob=([\d.]+)", line)
                if rate:
                    pair("Rate", rate.group(0))
                if steps:
                    pair("Last steps", steps[1])
                if acc:
                    pair("Acceptance", acc[1])
                if not rate and not steps:
                    content.append("\n" + line + "\n", style=DIM)
        else:
            pair("Selection", "No matching task")
        if self.cfg.get("chains"):
            label("\nSAMPLING")
            pair("Chains", str(self.cfg["chains"]) + " per task")
            pair(
                "Per chain",
                f"{self.cfg.get('warmup','—')} warmup · {self.cfg.get('draws','—')} draws",
            )
        if self.cfg.get("analysis"):
            label("\nVEGA   /   PAIRED MEDIANS")
            if self.metrics:
                content.append("                N     ΔA₂₅₀₀     Δmᵢₙₜ\n", style=DIM)
                for a in self.runs.values():
                    if a["key"] in self.metrics:
                        n, da, dm = self.metrics[a["key"]]
                        content.append(
                            f"{a['name']:<12} {n:4}   {da:+7.3f}   {dm:+7.3f}\n",
                            style=FG,
                        )
                content.append(
                    "New − archive, mag · partial until complete\n", style=DIM
                )
            else:
                content.append("Waiting for paired results\n", style=DIM)
        self.query_one("#detail", Static).update(content)
        recent = Text("ACTIVITY\n", style="bold " + LIME)
        for when, msg in self.logbook:
            recent.append(when + "  ", style=DIM)
            recent.append(msg + "\n", style=FG)
        self.query_one("#events", Static).update(recent)

    def action_detail(self):
        self.drawer = not self.drawer
        self.render_board()

    def action_filter(self):
        self.filter_index = (self.filter_index + 1) % len(FILTERS)
        self.fill()

    def action_array(self):
        self.array = (self.array + 1) % (len(self.runs) + 1)
        self.fill()

    def action_next(self):
        self.project = (self.project + 1) % len(self.configs)
        self.open_project()

    def action_find(self):
        field = self.query_one(Input)
        field.display = True
        field.focus()

    def on_input_changed(self, e):
        self.query_text = e.value.strip().lower()
        self.fill()

    def on_input_submitted(self):
        self.query_one(Input).display = False
        self.query_one(DataTable).focus()

    def action_reset(self):
        self.array = 0
        self.filter_index = 0
        self.query_one(Input).value = ""
        self.on_input_submitted()
        self.fill()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--config", type=Path)
    p.add_argument(
        "--offline", action="store_true", help="use cached snapshot without SSH"
    )
    inputs.add_argument(
        "--jobs", nargs="+", metavar="JOB:SIZE", help="Slurm arrays (zero-based)"
    )
    p.add_argument("--host", default="bouchet")
    args = p.parse_args()
    if args.jobs:
        runs = []
        for spec in args.jobs:
            job, n = spec.split(":")
            runs.append(dict(job=job, count=int(n), key=job, name="Array " + job))
        cfgs = [dict(title="Slurm arrays", host=args.host, runs=runs)]
    else:
        cfgs = json.loads(args.config.read_text())
        for cfg in cfgs:
            for k in ["analysis", "snapshot"]:
                if k in cfg:
                    cfg[k] = str((args.config.resolve().parent / cfg[k]).resolve())
    for cfg in cfgs:
        if not cfg["runs"] or any(r["count"] <= 0 for r in cfg["runs"]):
            p.error("Expected positive array sizes")
        for r in cfg["runs"]:
            r["job"] = str(r["job"])
    Board(cfgs, args.offline).run()


if __name__ == "__main__":
    main()
