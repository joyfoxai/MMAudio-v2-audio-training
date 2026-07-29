import importlib
import sys
import unittest
from unittest.mock import patch


class RunnerOptionalAvBenchTest(unittest.TestCase):

    def test_runner_import_does_not_require_av_bench(self):
        sys.modules.pop("mmaudio.runner", None)

        original_import = __import__

        def import_without_av_bench(name, *args, **kwargs):
            if name.startswith("av_bench"):
                raise ModuleNotFoundError("No module named 'av_bench'")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=import_without_av_bench):
            module = importlib.import_module("mmaudio.runner")

        self.assertTrue(hasattr(module, "Runner"))


if __name__ == "__main__":
    unittest.main()
