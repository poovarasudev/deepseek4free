"""DeepSeek Proof-of-Work challenge solver.

Original author: @xtekky. Implements a WebAssembly (custom sha3) solver for the
computational challenge DeepSeek requires before a chat completion.

The WASM blob is shipped as package data and located via ``importlib.resources``
so it resolves correctly whether the package is installed as a wheel, from a
git checkout, or zipimported.
"""

from __future__ import annotations

import base64
import json
from typing import Any, Dict, Optional

import numpy as np
import wasmtime

try:  # Python 3.9+ stdlib; the files() API is stable from 3.9.
    from importlib.resources import as_file, files
except ImportError:  # pragma: no cover - very old Python
    from importlib_resources import as_file, files  # type: ignore


def _wasm_path() -> str:
    resource = files("deepseek4free").joinpath("wasm/sha3_wasm_bg.7b9ca65ddd.wasm")
    with as_file(resource) as path:
        return str(path)


class DeepSeekHash:
    def __init__(self):
        self.instance = None
        self.memory = None
        self.store = None

    def init(self, wasm_path: str) -> "DeepSeekHash":
        engine = wasmtime.Engine()

        with open(wasm_path, "rb") as f:
            wasm_bytes = f.read()

        module = wasmtime.Module(engine, wasm_bytes)

        self.store = wasmtime.Store(engine)
        linker = wasmtime.Linker(engine)
        linker.define_wasi()

        self.instance = linker.instantiate(self.store, module)
        self.memory = self.instance.exports(self.store)["memory"]

        return self

    def _write_to_memory(self, text: str):
        encoded = text.encode("utf-8")
        length = len(encoded)
        ptr = self.instance.exports(self.store)["__wbindgen_export_0"](self.store, length, 1)

        memory_view = self.memory.data_ptr(self.store)
        for i, byte in enumerate(encoded):
            memory_view[ptr + i] = byte

        return ptr, length

    def calculate_hash(
        self,
        algorithm: str,
        challenge: str,
        salt: str,
        difficulty: int,
        expire_at: int,
    ) -> Optional[int]:
        prefix = f"{salt}_{expire_at}_"
        retptr = self.instance.exports(self.store)["__wbindgen_add_to_stack_pointer"](
            self.store, -16
        )

        try:
            challenge_ptr, challenge_len = self._write_to_memory(challenge)
            prefix_ptr, prefix_len = self._write_to_memory(prefix)

            self.instance.exports(self.store)["wasm_solve"](
                self.store,
                retptr,
                challenge_ptr,
                challenge_len,
                prefix_ptr,
                prefix_len,
                float(difficulty),
            )

            memory_view = self.memory.data_ptr(self.store)
            status = int.from_bytes(
                bytes(memory_view[retptr : retptr + 4]), byteorder="little", signed=True
            )

            if status == 0:
                return None

            value_bytes = bytes(memory_view[retptr + 8 : retptr + 16])
            value = np.frombuffer(value_bytes, dtype=np.float64)[0]

            return int(value)

        finally:
            self.instance.exports(self.store)["__wbindgen_add_to_stack_pointer"](self.store, 16)


class DeepSeekPOW:
    def __init__(self):
        self.hasher = DeepSeekHash().init(_wasm_path())

    def solve_challenge(self, config: Dict[str, Any]) -> str:
        """Solve a proof-of-work challenge and return the base64-encoded response."""
        answer = self.hasher.calculate_hash(
            config["algorithm"],
            config["challenge"],
            config["salt"],
            config["difficulty"],
            config["expire_at"],
        )

        result = {
            "algorithm": config["algorithm"],
            "challenge": config["challenge"],
            "salt": config["salt"],
            "answer": answer,
            "signature": config["signature"],
            "target_path": config["target_path"],
        }

        return base64.b64encode(json.dumps(result).encode()).decode()
