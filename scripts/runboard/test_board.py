import json, unittest
from unittest.mock import patch
from board import Board, state, Help, DataTable, Input, HERE
from probe import progress
from source import cache


class TestUI(unittest.IsolatedAsyncioTestCase):
    async def test_controls(self):
        c = json.loads((HERE / "experiments.json").read_text())[0]
        c["analysis"] = str((HERE / c["analysis"]).resolve())
        sample = dict(c, runs=[dict(r, count=3) for r in c["runs"][:3]])
        sample.pop("worker_root", None)
        data = {
            "at": 1,
            "tasks": [
                dict(
                    job=r["job"],
                    index=i,
                    oid=str(i + 100),
                    code=["R", "PD", "FAILED"][i],
                )
                for r in c["runs"][:3]
                for i in range(3)
            ],
        }
        data["tasks"][3]["machine"] = "vega"
        data["tasks"][6]["machine"] = "laptop"
        app = Board([sample, c])
        with patch("board.fetch", return_value=data):
            async with app.run_test(size=(135, 38)) as pilot:
                await pilot.pause()
                table = app.query_one(DataTable)
                self.assertEqual(table.row_count, 3)
                self.assertEqual(
                    [table.get_row_at(i)[2].plain for i in range(3)],
                    ["Bouchet", "Vega", "Laptop"],
                )
                await pilot.press("slash", "v", "e", "g", "a")
                self.assertEqual(table.row_count, 1)
                await pilot.press("enter", "escape", "up")
                await pilot.press("down")
                self.assertEqual(app.selected, sample["runs"][1]["job"] + "_0")
                await pilot.press("f", "a")
                self.assertEqual(table.row_count, 3)
                await pilot.press("slash", "1", "0", "2")
                self.assertEqual(table.row_count, 1)
                await pilot.press("enter", "escape")
                self.assertEqual(table.row_count, 3)
                await pilot.press("question_mark")
                self.assertIsInstance(app.screen, Help)
                app.tick()
                await pilot.press("escape")
                await pilot.resize_terminal(80, 24)
                await pilot.pause()
                await pilot.press("enter")
                self.assertTrue(app.query_one("#rail").display)
                await pilot.press("enter")
                await pilot.resize_terminal(255, 58)
                await pilot.pause()
                app.received(0, {}, "SSH disconnected")
                self.assertTrue(app.query_one("#notice").display)
                self.assertEqual(table.row_count, 3)

    def test_stage(self):
        c = dict(warmup=500, draws=500, steps={"5000": "Full Adam"})
        x = progress(
            "warmup:  4%|▎| 40/1000 [03:20<1:20:00,  5.00s/it, 255 steps]", "", c
        )
        self.assertEqual((x["phase"], x["n"], x["eta"]), ("Warmup", 40, "38:20"))
        x = progress("sample: 80%|▎| 800/1000 [03:20<02:01,  1.00s/it]", "", c)
        self.assertEqual((x["phase"], x["n"], x["eta"]), ("Sampling", 300, "02:01"))
        self.assertEqual(
            progress("100%|█| 5000/5000 [00:30<00:00]", "", c)["phase"], "NUTS setup"
        )
        self.assertEqual(progress("", "FAST16 3 0 0", c)["n"], 4)

    def test_states(self):
        for code, done, expected in [
            ("CD", False, "Other"),
            ("CD", True, "Ready"),
            ("FAILED", True, "Failed"),
            ("PD", False, "Queued"),
            ("R", False, "Active"),
        ]:
            self.assertEqual(state(dict(code=code, verified=done)), expected)
