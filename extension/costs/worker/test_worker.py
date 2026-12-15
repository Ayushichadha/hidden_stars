import json
from unittest import TestCase, main
from unittest.mock import patch

import measure
from summarize import summarize


class WorkerTest(TestCase):
    def test_real_calls_and_outputs(self):
        tab, params = measure.setup()
        rows, paths = measure.inputs()
        for seed in list(rows)[::593]:
            row = rows[seed]
            for name in measure.POLICIES:
                t, h, q = measure.expected(row, paths, params, name)
                for mode in measure.MODES:
                    with (patch.object(measure, "verify", wraps=measure.verify) as check,
                          patch.object(measure, "refill", wraps=measure.refill) as work):
                        best, result = measure.execute(seed, mode, name, tab, params)
                    self.assertEqual(work.call_count, 21)
                    self.assertEqual(check.call_count, 1 + (mode == "checked") * q)
                    self.assertEqual(result[:6], (t, h, len(best), q, 21, check.call_count))
                    self.assertEqual(sorted(best), row["solutions"][t])

    def test_replay(self):
        self.assertEqual(summarize(), json.loads((measure.ROOT / "summary.json").read_text()))


if __name__ == "__main__":
    main()
