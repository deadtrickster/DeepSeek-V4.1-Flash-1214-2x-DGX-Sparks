#!/usr/bin/env python3
"""Serve the context search of long prompts with stream_search.cu instead of the compiled Triton `_stream_rb2`.

    swap.py on ASSETS_DIR      compile, compare with the Triton kernel on this GPU, swap only if every list is identical
    swap.py off ASSETS_DIR     put the Triton kernels back
    swap.py check ASSETS_DIR   compare and time only, change nothing

Runs inside the engine image (nvcc, libcuda); stdlib only. scripts/generate_assets.sh calls it with STREAM_SEARCH=1 / 0.
A kernel is replaced only if its record in aot/aot.json has exactly the shape stream_search.cu was written for; every other one, and
every one that gives a single different list, stays as Triton compiled it. The originals are kept in ASSETS_DIR/triton-originals."""
import ctypes, hashlib, json, os, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, "stream_search.cu")
NAME = "_stream_rb2"
SHAPE = {"num_warps": 8, "num_ctas": 1, "shared": 24576, "global_scratch": 0, "profile_scratch": 0, "pdl": False}
CONSTS = {"RATIO": {"int": 2}, "H": {"int": 32}, "D": {"int": 128}, "BP": {"int": 64}, "WS": {"f32": 1043662067},
          "SCALE": {"f32": 1035273459}, "SPLIT": {"int": 16384}, "K": {"int": 512}, "CAP": {"int": 1024}, "PSH": {"int": 7},
          "KFP8": {"int": 1}}
PARAMS = [("QI", "*bf16"), ("W", "*fp32"), ("w_stride", "i32"), ("IK", "*u8"), ("POS", "*i32"), ("R", "i32"), ("BUF", "*i64"),
          ("nsplit", "i32"), ("PT", "*i32")]
H, D, K, CAP, SPLIT, KEY = 32, 128, 512, 1024, 16384, 132


def variant(kernel):
    """"many" (nsplit is an argument), "one" (compiled with nsplit = 1), or None: not a kernel this source replaces."""
    if kernel.get("name") != NAME or any(kernel.get(k) != v for k, v in SHAPE.items()):
        return None
    params = [(p["name"], p["type"]) for p in kernel["params"]]
    if params == PARAMS and kernel["consts"] == CONSTS:
        return "many"
    if params == [p for p in PARAMS if p[0] != "nsplit"] and kernel["consts"] == {**CONSTS, "nsplit": {"int": 1}}:
        return "one"
    return None


def targets(assets):
    with open(os.path.join(assets, "aot", "aot.json")) as f:
        kernels = json.load(f)["kernels"]
    return [(k["hash"], v) for k in kernels for v in [variant(k)] if v]


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def put(data, path):
    with open(path + ".new", "wb") as f:
        f.write(data)
    os.replace(path + ".new", path)


def read(path):
    with open(path, "rb") as f:
        return f.read()


def compile_cubins(folder):
    out = {}
    for name, flags in (("many", []), ("one", ["-DONE_SPLIT"])):
        out[name] = os.path.join(folder, name + ".cubin")
        subprocess.run(["nvcc", "-O3", "-std=c++17", "-arch=sm_121", "-cubin", *flags, "-o", out[name], SOURCE], check=True)
    return out


class Gpu:
    """The few libcuda calls the comparison needs."""

    def __init__(self):
        self.cu = ctypes.CDLL("libcuda.so.1")
        self.call("cuInit", 0)
        dev, self.ctx, self.stream = ctypes.c_int(), ctypes.c_void_p(), ctypes.c_void_p()
        self.call("cuDeviceGet", ctypes.byref(dev), 0)
        self.call("cuDevicePrimaryCtxRetain", ctypes.byref(self.ctx), dev)
        self.call("cuCtxSetCurrent", self.ctx)
        self.call("cuStreamCreate", ctypes.byref(self.stream), 0)

    def call(self, name, *args):
        rc = getattr(self.cu, name)(*args)
        if rc:
            raise RuntimeError("%s failed: CUDA error %d" % (name, rc))

    def alloc(self, size, data=None):
        ptr = ctypes.c_uint64()
        self.call("cuMemAlloc_v2", ctypes.byref(ptr), ctypes.c_size_t(size))
        if data is not None:
            self.call("cuMemcpyHtoD_v2", ptr, bytes(data), ctypes.c_size_t(size))
        return ptr

    def free(self, ptr):
        self.call("cuMemFree_v2", ptr)

    def fetch(self, ptr, size):
        host = ctypes.create_string_buffer(size)
        self.call("cuMemcpyDtoH_v2", host, ptr, ctypes.c_size_t(size))
        return host.raw

    def kernel(self, path):
        mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
        self.call("cuModuleLoad", ctypes.byref(mod), path.encode())
        self.call("cuModuleGetFunction", ctypes.byref(fn), mod, NAME.encode())
        return fn

    def run(self, fn, grid, fields):
        """Launch as the engine does (256 threads, 24,576 bytes of shared memory); milliseconds, best of 3."""
        class P(ctypes.Structure):
            _fields_ = [("f%d" % i, t) for i, (t, _) in enumerate(fields)]
        p = P(*[v for _, v in fields])
        size = ctypes.c_size_t(ctypes.sizeof(p))
        extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(p), 2, ctypes.addressof(size), 0)
        best = 1e9
        for _ in range(3):
            self.call("cuStreamSynchronize", self.stream)
            t = time.perf_counter()
            self.call("cuLaunchKernel", fn, grid[0], grid[1], 1, 256, 1, 1, SHAPE["shared"], self.stream, None, extra)
            self.call("cuStreamSynchronize", self.stream)
            best = min(best, time.perf_counter() - t)
        return best * 1e3


# rows, first position: segments of a long prompt, odd sizes, a last short piece, lists with fewer than 512 keys
CASES = {"many": [(2048, 176000), (2047, 60001), (300, 200000), (17, 90000), (2048, 32768)],
         "one": [(2048, 30720), (2048, 4096), (1000, 0), (33, 1023)]}
KEYS = 131072  # stored keys: every second position
FLOAT_HI = bytes((b & 0x80) | 0x3C | (b & 3) for b in range(256))      # random bytes -> +-[2^-7, 2)
NOT_NAN = bytes(b ^ 1 if b & 127 == 127 else b for b in range(256))    # e4m3 has one NaN a sign


def key_rows(kind):
    import array
    keys = bytearray(os.urandom(KEYS * KEY).translate(NOT_NAN))
    page = [i * 577 % (KEYS // 128) for i in range(KEYS // 128)]
    scale = array.array("f", bytes(4 * KEYS))
    rnd = os.urandom(KEYS)
    for i in range(KEYS):                                              # i: the key's place in the text
        at = page[i >> 7] * 128 + (i & 127)
        scale[at] = {"even": 0.0625, "uneven": 0.01 + rnd[i] / 2048, "rising": 0.01 + 0.05 * i / KEYS, "equal": 0.0625}[kind]
    raw = scale.tobytes()
    for b in range(4):
        keys[D + b::KEY] = raw[b::4]
    if kind == "equal":                                                # masses of equal scores: only the position decides
        for i in range(0, KEYS * KEY, 64 * KEY):
            keys[i:i + 64 * KEY] = keys[:KEY] * 64
    return bytes(keys), array.array("i", page).tobytes()


def same_lists(gpu, name, old, new):
    """True if both kernels give the same 512 keys with the same scores for every row and split of every case."""
    import array
    rows = max(r for r, _ in CASES[name])
    q = bytearray(os.urandom(rows * H * D * 2))
    q[1::2] = bytes(q[1::2]).translate(FLOAT_HI)
    w = bytearray(os.urandom(rows * H * 4))
    w[3::4] = bytes(w[3::4]).translate(FLOAT_HI)
    dq, dw = gpu.alloc(len(q), q), gpu.alloc(len(w), w)
    total = bad = 0
    spent = [0.0, 0.0]
    for kind in ("even", "uneven", "rising", "equal"):
        keys, table = key_rows(kind)
        dk, dt = gpu.alloc(len(keys), keys), gpu.alloc(len(table), table)
        for r, start in CASES[name]:
            ns = ((start + r) // 2 + SPLIT - 1) // SPLIT
            dp, size = gpu.alloc(4, start.to_bytes(4, "little")), r * ns * CAP * 8
            lists = []
            for i, fn in enumerate((old, new)):
                buf = gpu.alloc(size)
                gpu.call("cuMemsetD8_v2", buf, ctypes.c_ubyte(0xA5), ctypes.c_size_t(size))
                u64, i32 = ctypes.c_uint64, ctypes.c_int
                f = [(u64, dq.value), (u64, dw.value), (i32, H), (u64, dk.value), (u64, dp.value), (i32, r), (u64, buf.value)]
                f += [(i32, ns)] if name == "many" else []
                spent[i] += gpu.run(fn, ((r + 1) // 2, ns), f + [(u64, dt.value)])
                lists.append(array.array("q", gpu.fetch(buf, size)))
                gpu.free(buf)
            for at in range(0, r * ns * CAP, CAP):                     # the order inside a list is not part of the contract
                total += 1
                bad += sorted(lists[0][at:at + K]) != sorted(lists[1][at:at + K])
            gpu.free(dp)
        gpu.free(dk)
        gpu.free(dt)
    gpu.free(dq)
    gpu.free(dw)
    print("stream search (%s split%s): %d of %d lists differ, Triton %.1f ms, this one %.1f ms (%.2fx)"
          % (name, "s" if name == "many" else "", bad, total, spent[0], spent[1], spent[0] / spent[1]))
    return total > 0 and bad == 0


def compare(pairs):
    gpu = Gpu()
    return {key: same_lists(gpu, key[0], gpu.kernel(old), gpu.kernel(new)) for key, (old, new) in pairs.items()}


def main(argv, compile_cubins=compile_cubins, compare=compare):
    if len(argv) != 3 or argv[1] not in ("on", "off", "check"):
        print(__doc__, file=sys.stderr)
        return 2
    mode, assets = argv[1:]
    cubins, kept = os.path.join(assets, "aot", "cubins"), os.path.join(assets, "triton-originals")
    path = lambda h: os.path.join(cubins, h + ".cubin")
    keep = lambda h: os.path.join(kept, h + ".cubin")
    state_file = os.path.join(assets, "stream-search.json")
    state = json.loads(read(state_file)) if os.path.exists(state_file) else {"source": "", "files": {}}
    ours = lambda h: state["files"].get(h) == sha(path(h)) and os.path.exists(keep(h))
    found = targets(assets)
    if mode == "off":
        back = [h for h, _ in found if ours(h)]
        for h in back:
            put(read(keep(h)), path(h))
        if os.path.exists(state_file):
            os.remove(state_file)
        print("stream search: Triton kernels in use (%d put back)" % len(back))
        return 0
    if mode == "on" and found and state["source"] == sha(SOURCE) and all(ours(h) for h, _ in found):
        print("stream search: already in place (%d kernels)" % len(found))
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        new = compile_cubins(tmp)
        original = {h: keep(h) if ours(h) else path(h) for h, _ in found}
        pairs = {(v, sha(original[h])): (original[h], new[v]) for h, v in found}
        same = compare(pairs)
        if mode == "check":
            return 0 if pairs and all(same.values()) else 1
        os.makedirs(kept, exist_ok=True)
        files = {}
        for h, v in found:
            good, was_ours = same[(v, sha(original[h]))], ours(h)
            if good:
                if not was_ours:
                    put(read(path(h)), keep(h))
                put(read(new[v]), path(h))
                files[h] = sha(path(h))
            elif was_ours:
                put(read(keep(h)), path(h))
        put(json.dumps({"source": sha(SOURCE), "files": files}, indent=1).encode() + b"\n", state_file)
    print("stream search: %d of %d kernels swapped%s" % (len(files), len(found), "" if len(files) == len(found) and found else
                                                         "; the others stay as Triton compiled them"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
