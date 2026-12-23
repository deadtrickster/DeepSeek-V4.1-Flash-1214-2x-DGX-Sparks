"""tools/stream_search/swap.py without a GPU: which kernels it takes, and what it leaves behind in every case."""
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("swap", ROOT / "tools" / "stream_search" / "swap.py")
swap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(swap)


def kernel(key, one=False, **change):
    params = [{"name": n, "type": t} for n, t in swap.PARAMS if not (one and n == "nsplit")]
    consts = {**swap.CONSTS, **({"nsplit": {"int": 1}} if one else {})}
    return {"hash": key, "name": swap.NAME, "fn": swap.NAME, "params": params, "consts": consts, **swap.SHAPE, **change}


class StreamSearch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.assets = Path(tmp.name)
        self.cubins = self.assets / "aot" / "cubins"
        self.cubins.mkdir(parents=True)
        self.kernels = [kernel("many-a"), kernel("many-b"), kernel("one-a", one=True),
                        kernel("rows-fixed", consts={**swap.CONSTS, "R": {"int": 1}}), kernel("other", name="_rms")]
        (self.assets / "aot" / "aot.json").write_text(json.dumps({"kernels": self.kernels}))
        self.fresh()
        self.compared = []

    def fresh(self):
        for k in self.kernels:
            (self.cubins / (k["hash"] + ".cubin")).write_text("triton " + k["hash"][:-2])

    def files(self):
        return {p.stem: p.read_text() for p in self.cubins.iterdir()}

    def run_swap(self, mode, verdict=lambda name: True, source="new"):
        def compile_cubins(folder):
            out = {}
            for name in ("many", "one"):
                out[name] = str(Path(folder) / name)
                Path(out[name]).write_text(source + " " + name)
            return out

        def compare(pairs):
            self.compared.append({k[0]: Path(old).read_text() for k, (old, _) in pairs.items()})
            return {k: verdict(k[0]) for k in pairs}
        return swap.main(["swap.py", mode, str(self.assets)], compile_cubins, compare)

    def test_only_the_two_known_shapes_are_replaced(self):
        before = self.files()
        self.assertEqual(self.run_swap("on"), 0)
        after = self.files()
        self.assertEqual({h for h in after if after[h] != before[h]}, {"many-a", "many-b", "one-a"})
        self.assertEqual((after["many-a"], after["one-a"]), ("new many", "new one"))
        for change in (dict(shared=8192), dict(num_warps=4), dict(pdl=True), dict(consts={**swap.CONSTS, "K": {"int": 256}}),
                       dict(params=kernel("x")["params"][::-1])):
            self.assertIsNone(swap.variant(kernel("x", **change)))

    def test_off_restores_every_byte(self):
        before = self.files()
        self.run_swap("on")
        self.assertEqual(self.run_swap("off"), 0)
        self.assertEqual(self.files(), before)
        self.assertFalse((self.assets / "stream-search.json").exists())

    def test_a_single_different_list_keeps_triton(self):
        before = self.files()
        self.assertEqual(self.run_swap("on", lambda name: name == "one"), 0)
        after = self.files()
        self.assertEqual({h for h in after if after[h] != before[h]}, {"one-a"})

    def test_a_second_run_does_nothing_and_a_new_source_compares_with_triton_again(self):
        self.run_swap("on")
        self.run_swap("on")
        self.assertEqual(len(self.compared), 1)
        state = self.assets / "stream-search.json"
        state.write_text(json.dumps({**json.loads(state.read_text()), "source": "an older version"}))
        self.run_swap("on", source="newer")
        self.assertEqual(self.compared[1], {"many": "triton many", "one": "triton one"})
        self.assertEqual(self.files()["many-a"], "newer many")
        state.write_text(json.dumps({**json.loads(state.read_text()), "source": "an older version"}))
        self.run_swap("on", lambda name: False)
        self.assertEqual(self.files()["many-a"], "triton many")

    def test_kernels_compiled_again_by_triton_are_new_originals(self):
        self.run_swap("on")
        self.fresh()
        self.run_swap("on")
        self.assertEqual(len(self.compared), 2)
        self.run_swap("off")
        self.assertEqual(self.files()["many-a"], "triton many")

    def test_check_changes_nothing(self):
        before = self.files()
        self.assertEqual(self.run_swap("check"), 0)
        self.assertEqual(self.run_swap("check", lambda name: False), 1)
        self.assertEqual(self.files(), before)

    def test_a_failed_compile_leaves_the_triton_kernels(self):
        before = self.files()

        def broken(folder):
            raise RuntimeError("nvcc")
        with self.assertRaises(RuntimeError):
            swap.main(["swap.py", "on", str(self.assets)], broken, None)
        self.assertEqual(self.files(), before)
        shutil.rmtree(self.assets / "aot")


if __name__ == "__main__":
    unittest.main()
