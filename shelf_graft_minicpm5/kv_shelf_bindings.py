"""
kv_shelf_bindings.py - Python ctypes bindings for custom llama.cpp KV-shelf C-ABI
and incremental llama_decode primitives.
"""

import ctypes
import os
import threading
from typing import Any, Callable, List, Optional, Tuple

import numpy as np


class LlamaBatch(ctypes.Structure):
    """Mirrors `struct llama_batch` in `include/llama.h`."""

    _fields_ = [
        ("n_tokens", ctypes.c_int32),
        ("token", ctypes.POINTER(ctypes.c_int32)),
        ("embd", ctypes.POINTER(ctypes.c_float)),
        ("pos", ctypes.POINTER(ctypes.c_int32)),
        ("n_seq_id", ctypes.POINTER(ctypes.c_int32)),
        ("seq_id", ctypes.POINTER(ctypes.POINTER(ctypes.c_int32))),
        ("logits", ctypes.POINTER(ctypes.c_int8)),
    ]


class LlamaKVBlockRoutingParams(ctypes.Structure):
    """Mirrors `struct llama_kv_block_routing_params` in `include/llama.h`."""

    _fields_ = [
        ("enabled", ctypes.c_bool),
        ("block_size", ctypes.c_uint32),
        ("top_k_blocks", ctypes.c_uint32),
        ("n_sink_blocks", ctypes.c_uint32),
        ("n_recent_blocks", ctypes.c_uint32),
        ("use_quest_bounds", ctypes.c_bool),
        ("recall_band_tokens", ctypes.c_uint32),
        ("use_in_graph_mask", ctypes.c_bool),
    ]


LLAMA_KV_SHELF_PULL_CB = ctypes.CFUNCTYPE(
    ctypes.c_bool,
    ctypes.c_void_p,
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_int32),
    ctypes.c_size_t,
    ctypes.c_int32,
)


def _as_ctx_ptr(ctx_ptr: Any) -> ctypes.c_void_p:
    if isinstance(ctx_ptr, ctypes.c_void_p):
        return ctx_ptr
    if hasattr(ctx_ptr, "ctx"):
        val = getattr(ctx_ptr, "ctx")
        if isinstance(val, ctypes.c_void_p):
            return val
        return ctypes.c_void_p(val)
    if isinstance(ctx_ptr, int):
        return ctypes.c_void_p(ctx_ptr)
    return ctypes.c_void_p(ctx_ptr)


def _load_cdll(lib_path: str) -> ctypes.CDLL:
    abs_path = os.path.abspath(lib_path)
    dll_dir = os.path.dirname(abs_path)
    if dll_dir and os.path.isdir(dll_dir) and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(dll_dir)
    if os.name == "nt":
        return ctypes.CDLL(abs_path, winmode=0)
    return ctypes.CDLL(abs_path)


def _resolve_llama_lib(
    lib: Optional[Any] = None,
    lib_path: Optional[str] = None,
) -> Any:
    if lib is not None:
        return lib

    if lib_path:
        return _load_cdll(lib_path)

    try:
        import sys
        if "llama_cpp" in sys.modules:
            return sys.modules["llama_cpp"].llama_cpp._lib
    except Exception:
        pass

    env_dir = os.environ.get("LLAMA_CPP_LIB_PATH")
    if env_dir:
        cand = os.path.join(env_dir, "llama.dll" if os.name == "nt" else "libllama.so")
        if os.path.isfile(cand):
            return _load_cdll(cand)

    env_path = os.environ.get("LLAMA_CPP_LIB")
    if env_path:
        return _load_cdll(env_path)

    import llama_cpp

    return llama_cpp.llama_cpp._lib


class KVShelfLib:
    """
    Thin ctypes wrapper around llama.dll's KV-shelf paging, window-sliding,
    memory inspection, and incremental batch-decode APIs.
    """

    def __init__(
        self,
        lib: Optional[Any] = None,
        lib_path: Optional[str] = None,
    ) -> None:
        self._lib = _resolve_llama_lib(lib=lib, lib_path=lib_path)
        self._batch_type = LlamaBatch
        self._export_lock = threading.Lock()
        self._export_scratch = bytearray()
        self._decode_batch_1 = None
        if lib is None and not lib_path and not os.environ.get("LLAMA_CPP_LIB"):
            try:
                import llama_cpp

                if self._lib is llama_cpp.llama_cpp._lib:
                    self._batch_type = getattr(
                        llama_cpp.llama_cpp, "llama_batch", LlamaBatch
                    )
            except Exception:
                pass

        self._has_kv_shelf = False
        self._has_block_routing = False
        self._block_router_pull_cb_ref: Optional[Any] = None
        self._bind_standard_symbols()
        self._bind_kv_shelf_symbols()
        self._bind_block_routing_symbols()

    def _bind_standard_symbols(self) -> None:
        lib = self._lib

        self._llama_get_memory = lib.llama_get_memory
        self._llama_get_memory.argtypes = [ctypes.c_void_p]
        self._llama_get_memory.restype = ctypes.c_void_p

        self._llama_memory_seq_pos_min = lib.llama_memory_seq_pos_min
        self._llama_memory_seq_pos_min.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        self._llama_memory_seq_pos_min.restype = ctypes.c_int32

        self._llama_memory_seq_pos_max = lib.llama_memory_seq_pos_max
        self._llama_memory_seq_pos_max.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        self._llama_memory_seq_pos_max.restype = ctypes.c_int32

        self._llama_memory_can_shift = lib.llama_memory_can_shift
        self._llama_memory_can_shift.argtypes = [ctypes.c_void_p]
        self._llama_memory_can_shift.restype = ctypes.c_bool

        self._llama_memory_seq_rm = lib.llama_memory_seq_rm
        self._llama_memory_seq_rm.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        self._llama_memory_seq_rm.restype = ctypes.c_bool

        self._llama_memory_seq_add = lib.llama_memory_seq_add
        self._llama_memory_seq_add.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        self._llama_memory_seq_add.restype = None

        self._llama_batch_init = lib.llama_batch_init
        self._llama_batch_init.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        self._llama_batch_init.restype = self._batch_type

        self._llama_batch_free = lib.llama_batch_free
        self._llama_batch_free.argtypes = [self._batch_type]
        self._llama_batch_free.restype = None

        self._llama_decode = lib.llama_decode
        self._llama_decode.argtypes = [ctypes.c_void_p, self._batch_type]
        self._llama_decode.restype = ctypes.c_int32

        try:
            self._llama_set_embeddings = lib.llama_set_embeddings
            self._llama_set_embeddings.argtypes = [ctypes.c_void_p, ctypes.c_bool]
            self._llama_set_embeddings.restype = None
        except AttributeError:
            self._llama_set_embeddings = None

        try:
            self._llama_model_n_layer = lib.llama_model_n_layer
            self._llama_model_n_layer.argtypes = [ctypes.c_void_p]
            self._llama_model_n_layer.restype = ctypes.c_int32

            self._llama_model_n_head = lib.llama_model_n_head
            self._llama_model_n_head.argtypes = [ctypes.c_void_p]
            self._llama_model_n_head.restype = ctypes.c_int32

            self._llama_model_n_head_kv = lib.llama_model_n_head_kv
            self._llama_model_n_head_kv.argtypes = [ctypes.c_void_p]
            self._llama_model_n_head_kv.restype = ctypes.c_int32

            self._llama_model_n_embd = lib.llama_model_n_embd
            self._llama_model_n_embd.argtypes = [ctypes.c_void_p]
            self._llama_model_n_embd.restype = ctypes.c_int32
        except AttributeError:
            self._llama_model_n_layer = None
            self._llama_model_n_head = None
            self._llama_model_n_head_kv = None
            self._llama_model_n_embd = None

    def _bind_kv_shelf_symbols(self) -> None:
        lib = self._lib
        try:
            fn_get_size = lib.llama_kv_shelf_get_size
            fn_export = lib.llama_kv_shelf_export_range
            fn_import = lib.llama_kv_shelf_import_range
            fn_slide = lib.llama_kv_window_slide
        except AttributeError:
            self._llama_kv_shelf_get_size = None
            self._llama_kv_shelf_export_range = None
            self._llama_kv_shelf_import_range = None
            self._llama_kv_window_slide = None
            self._has_kv_shelf = False
            return

        fn_get_size.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        fn_get_size.restype = ctypes.c_size_t

        fn_export.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
        ]
        fn_export.restype = ctypes.c_size_t

        fn_import.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.c_int32,
        ]
        fn_import.restype = ctypes.c_size_t

        fn_slide.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        fn_slide.restype = ctypes.c_int32

        self._llama_kv_shelf_get_size = fn_get_size
        self._llama_kv_shelf_export_range = fn_export
        self._llama_kv_shelf_import_range = fn_import
        self._llama_kv_window_slide = fn_slide
        self._has_kv_shelf = True

        try:
            fn_import_def = lib.llama_kv_shelf_import_range_deferred
            fn_mem_upd = lib.llama_kv_memory_update
            fn_import_def.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_size_t,
                ctypes.c_int32,
            ]
            fn_import_def.restype = ctypes.c_size_t
            fn_mem_upd.argtypes = [ctypes.c_void_p]
            fn_mem_upd.restype = ctypes.c_bool
            self._llama_kv_shelf_import_range_deferred = fn_import_def
            self._llama_kv_memory_update = fn_mem_upd
        except AttributeError:
            self._llama_kv_shelf_import_range_deferred = None
            self._llama_kv_memory_update = None

    def _bind_block_routing_symbols(self) -> None:
        lib = self._lib
        try:
            fn_default_params = lib.llama_kv_block_routing_default_params
            fn_configure = lib.llama_kv_block_routing_configure
            fn_export_bk = lib.llama_kv_shelf_export_block_keys
            fn_set_bank = lib.llama_kv_block_router_set_bank
            fn_score_select = lib.llama_kv_block_router_score_and_select
            fn_last_sel = lib.llama_kv_block_router_get_last_selection
        except AttributeError:
            self._llama_kv_block_routing_default_params = None
            self._llama_kv_block_routing_configure = None
            self._llama_kv_shelf_export_block_keys = None
            self._llama_kv_block_router_set_bank = None
            self._llama_kv_block_router_score_and_select = None
            self._llama_kv_block_router_get_last_selection = None
            self._has_block_routing = False
            return

        fn_default_params.argtypes = []
        fn_default_params.restype = LlamaKVBlockRoutingParams

        fn_configure.argtypes = [ctypes.c_void_p, LlamaKVBlockRoutingParams]
        fn_configure.restype = ctypes.c_bool

        fn_export_bk.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        fn_export_bk.restype = ctypes.c_size_t

        fn_set_bank.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_bool,
            LLAMA_KV_SHELF_PULL_CB,
            ctypes.c_void_p,
        ]
        fn_set_bank.restype = ctypes.c_bool

        fn_score_select.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
        ]
        fn_score_select.restype = ctypes.c_size_t

        fn_last_sel.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
        ]
        fn_last_sel.restype = ctypes.c_size_t

        self._llama_kv_block_routing_default_params = fn_default_params
        self._llama_kv_block_routing_configure = fn_configure
        self._llama_kv_shelf_export_block_keys = fn_export_bk
        self._llama_kv_block_router_set_bank = fn_set_bank
        self._llama_kv_block_router_score_and_select = fn_score_select
        self._llama_kv_block_router_get_last_selection = fn_last_sel
        self._has_block_routing = True

    @property
    def has_block_routing(self) -> bool:
        return self._has_block_routing

    def has_block_routing_api(self) -> bool:
        return self._has_block_routing

    def has_kv_shelf_api(self) -> bool:
        return self._has_kv_shelf

    def get_model_kv_dims(self, model_ptr: Any) -> Tuple[int, int, int, int]:
        """Returns (n_layer, n_head, n_head_kv, n_embd) from a llama_model pointer, or (0,0,0,0)."""
        if (
            model_ptr is None
            or self._llama_model_n_layer is None
            or self._llama_model_n_head is None
            or self._llama_model_n_head_kv is None
            or self._llama_model_n_embd is None
        ):
            return (0, 0, 0, 0)
        mp = _as_ctx_ptr(model_ptr)
        return (
            int(self._llama_model_n_layer(mp)),
            int(self._llama_model_n_head(mp)),
            int(self._llama_model_n_head_kv(mp)),
            int(self._llama_model_n_embd(mp)),
        )

    def _require_block_routing_api(self) -> None:
        if not self._has_block_routing:
            raise RuntimeError(
                "Loaded llama library does not export custom KV block-routing symbols "
                "(llama_kv_block_routing_*, llama_kv_shelf_export_block_keys, llama_kv_block_router_*)."
            )

    def default_block_routing_params(self) -> LlamaKVBlockRoutingParams:
        self._require_block_routing_api()
        return self._llama_kv_block_routing_default_params()

    def configure_block_routing(
        self,
        ctx_ptr: Any,
        enabled: bool = True,
        block_size: int = 64,
        top_k_blocks: int = 16,
        n_sink_blocks: int = 2,
        n_recent_blocks: int = 8,
        use_quest_bounds: bool = True,
        recall_band_tokens: int = 1536,
    ) -> bool:
        self._require_block_routing_api()
        params = LlamaKVBlockRoutingParams(
            enabled=bool(enabled),
            block_size=int(block_size),
            top_k_blocks=int(top_k_blocks),
            n_sink_blocks=int(n_sink_blocks),
            n_recent_blocks=int(n_recent_blocks),
            use_quest_bounds=bool(use_quest_bounds),
            recall_band_tokens=int(recall_band_tokens),
        )
        return bool(self._llama_kv_block_routing_configure(_as_ctx_ptr(ctx_ptr), params))

    def export_block_keys(
        self,
        ctx_ptr: Any,
        seq_id: int,
        p0: int,
        p1: int,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int]]:
        self._require_block_routing_api()
        ctx = _as_ctx_ptr(ctx_ptr)
        n_layer = ctypes.c_uint32(0)
        n_head_kv = ctypes.c_uint32(0)
        d_head = ctypes.c_uint32(0)
        n_elems = int(
            self._llama_kv_shelf_export_block_keys(
                ctx,
                int(seq_id),
                int(p0),
                int(p1),
                None,
                None,
                None,
                0,
                ctypes.byref(n_layer),
                ctypes.byref(n_head_kv),
                ctypes.byref(d_head),
            )
        )
        if n_elems <= 0 or n_layer.value == 0 or n_head_kv.value == 0 or d_head.value == 0:
            return None

        elems_per_block = int(n_layer.value) * int(n_head_kv.value) * int(d_head.value)
        n_blocks = max(1, n_elems // elems_per_block) if elems_per_block > 0 else 1
        shape = (
            (n_layer.value, n_head_kv.value, d_head.value)
            if n_blocks == 1
            else (n_blocks, n_layer.value, n_head_kv.value, d_head.value)
        )
        k_min = np.empty(shape, dtype=np.float16)
        k_max = np.empty(shape, dtype=np.float16)
        k_rep = np.empty(shape, dtype=np.float16)

        written = int(
            self._llama_kv_shelf_export_block_keys(
                ctx,
                int(seq_id),
                int(p0),
                int(p1),
                k_min.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                k_max.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                k_rep.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                n_elems,
                ctypes.byref(n_layer),
                ctypes.byref(n_head_kv),
                ctypes.byref(d_head),
            )
        )
        if written <= 0:
            return None
        return (k_min, k_max, k_rep, int(n_layer.value), int(n_head_kv.value), int(d_head.value))

    def set_block_router_bank(
        self,
        ctx_ptr: Any,
        k_min_ptr: int,
        k_max_ptr: int,
        scales_ptr: int,
        n_shelves: int,
        n_layer: int,
        n_head_kv: int,
        d_head: int,
        is_int8: bool,
        pull_cb: Optional[Callable[[Any, int, Any, int, int], bool]] = None,
        user_data: int = 0,
    ) -> bool:
        self._require_block_routing_api()
        ctx = _as_ctx_ptr(ctx_ptr)
        if pull_cb is not None:
            cb_c = (
                pull_cb
                if isinstance(pull_cb, LLAMA_KV_SHELF_PULL_CB)
                else LLAMA_KV_SHELF_PULL_CB(pull_cb)
            )
        else:
            cb_c = LLAMA_KV_SHELF_PULL_CB()
        self._block_router_pull_cb_ref = cb_c

        scales_c = (
            ctypes.cast(ctypes.c_void_p(int(scales_ptr)), ctypes.POINTER(ctypes.c_float))
            if scales_ptr
            else ctypes.POINTER(ctypes.c_float)()
        )
        return bool(
            self._llama_kv_block_router_set_bank(
                ctx,
                ctypes.c_void_p(int(k_min_ptr)),
                ctypes.c_void_p(int(k_max_ptr)),
                scales_c,
                int(n_shelves),
                int(n_layer),
                int(n_head_kv),
                int(d_head),
                bool(is_int8),
                cb_c,
                ctypes.c_void_p(int(user_data)),
            )
        )

    def score_and_select_blocks(
        self,
        ctx_ptr: Any,
        q_vec: Any,
        layer_id: int,
        n_head: int,
        top_k: int,
    ) -> List[Tuple[int, float]]:
        self._require_block_routing_api()
        if top_k <= 0:
            return []
        q_arr = np.ascontiguousarray(q_vec, dtype=np.float32)
        out_ids = (ctypes.c_int32 * int(top_k))()
        out_scores = (ctypes.c_float * int(top_k))()
        n = int(
            self._llama_kv_block_router_score_and_select(
                _as_ctx_ptr(ctx_ptr),
                q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(layer_id),
                int(n_head),
                int(top_k),
                out_ids,
                out_scores,
            )
        )
        return [(int(out_ids[i]), float(out_scores[i])) for i in range(n)]

    def get_last_block_selection(
        self,
        ctx_ptr: Any,
        max_shelves: int = 64,
    ) -> List[int]:
        self._require_block_routing_api()
        if max_shelves <= 0:
            return []
        out_ids = (ctypes.c_int32 * int(max_shelves))()
        n = int(
            self._llama_kv_block_router_get_last_selection(
                _as_ctx_ptr(ctx_ptr),
                out_ids,
                int(max_shelves),
            )
        )
        return [int(out_ids[i]) for i in range(n)]

    def set_embeddings(self, ctx_ptr: Any, enabled: bool) -> None:
        if self._llama_set_embeddings is not None:
            self._llama_set_embeddings(_as_ctx_ptr(ctx_ptr), bool(enabled))

    def _require_kv_shelf_api(self) -> None:
        if not self._has_kv_shelf:
            raise RuntimeError(
                "Loaded llama library does not export custom KV-shelf symbols "
                "(llama_kv_shelf_get_size/export_range/import_range, llama_kv_window_slide)."
            )

    def get_shelf_size(self, ctx_ptr: Any, seq_id: int, p0: int, p1: int) -> int:
        self._require_kv_shelf_api()
        ctx = _as_ctx_ptr(ctx_ptr)
        return int(self._llama_kv_shelf_get_size(ctx, seq_id, p0, p1))

    def export_range(self, ctx_ptr: Any, seq_id: int, p0: int, p1: int) -> bytes:
        self._require_kv_shelf_api()
        ctx = _as_ctx_ptr(ctx_ptr)
        size = int(self._llama_kv_shelf_get_size(ctx, seq_id, p0, p1))
        if size <= 0:
            return b""
        if size > 512 * 1024 * 1024:
            raise ValueError(
                f"export_range({p0}, {p1}) requested {size} bytes (> 512 MiB); aborting allocation"
            )
        with self._export_lock:
            if len(self._export_scratch) < size:
                self._export_scratch = bytearray(size)
            mv = memoryview(self._export_scratch)[:size]
            buf_ptr = (ctypes.c_uint8 * size).from_buffer(mv)
            try:
                written = int(
                    self._llama_kv_shelf_export_range(ctx, seq_id, p0, p1, buf_ptr, size)
                )
                if written <= 0:
                    return b""
                return bytes(mv[:written])
            finally:
                del buf_ptr
                mv.release()

    def import_range(
        self,
        ctx_ptr: Any,
        seq_id: int,
        dst_p0: int,
        data: bytes,
        rope_shift: int = 0,
        defer_update: bool = False,
    ) -> int:
        self._require_kv_shelf_api()
        if not data:
            return 0
        ctx = _as_ctx_ptr(ctx_ptr)
        n = len(data)
        buf = (ctypes.c_uint8 * n).from_buffer_copy(data)
        fn = (
            self._llama_kv_shelf_import_range_deferred
            if (defer_update and getattr(self, "_llama_kv_shelf_import_range_deferred", None) is not None)
            else self._llama_kv_shelf_import_range
        )
        return int(fn(ctx, seq_id, dst_p0, buf, n, rope_shift))

    def memory_update(self, ctx_ptr: Any) -> bool:
        fn = getattr(self, "_llama_kv_memory_update", None)
        if fn is None:
            return False
        return bool(fn(_as_ctx_ptr(ctx_ptr)))

    def window_slide(
        self, ctx_ptr: Any, seq_id: int, evict_p0: int, evict_p1: int
    ) -> int:
        self._require_kv_shelf_api()
        ctx = _as_ctx_ptr(ctx_ptr)
        return int(self._llama_kv_window_slide(ctx, seq_id, evict_p0, evict_p1))

    def pos_min(self, ctx_ptr: Any, seq_id: int = 0) -> int:
        mem = self._llama_get_memory(_as_ctx_ptr(ctx_ptr))
        if not mem:
            return -1
        return int(self._llama_memory_seq_pos_min(mem, seq_id))

    def pos_max(self, ctx_ptr: Any, seq_id: int = 0) -> int:
        mem = self._llama_get_memory(_as_ctx_ptr(ctx_ptr))
        if not mem:
            return -1
        return int(self._llama_memory_seq_pos_max(mem, seq_id))

    def can_shift(self, ctx_ptr: Any) -> bool:
        mem = self._llama_get_memory(_as_ctx_ptr(ctx_ptr))
        if not mem:
            return False
        return bool(self._llama_memory_can_shift(mem))

    def seq_rm(self, ctx_ptr: Any, seq_id: int, p0: int, p1: int) -> bool:
        mem = self._llama_get_memory(_as_ctx_ptr(ctx_ptr))
        if not mem:
            return False
        return bool(self._llama_memory_seq_rm(mem, seq_id, p0, p1))

    def seq_add(
        self, ctx_ptr: Any, seq_id: int, p0: int, p1: int, delta: int
    ) -> None:
        mem = self._llama_get_memory(_as_ctx_ptr(ctx_ptr))
        if mem:
            self._llama_memory_seq_add(mem, seq_id, p0, p1, delta)

    def decode_tokens(
        self,
        ctx_ptr: Any,
        tokens: List[int],
        start_pos: int,
        seq_id: int = 0,
        n_batch: int = 512,
        logits_last_only: bool = True,
    ) -> int:
        if not tokens:
            return 0
        if n_batch <= 0:
            raise ValueError(f"n_batch must be positive, got {n_batch}")

        ctx = _as_ctx_ptr(ctx_ptr)
        total = len(tokens)
        if total == 1:
            if self._decode_batch_1 is None:
                self._decode_batch_1 = self._llama_batch_init(1, 0, 1)
            batch = self._decode_batch_1
            batch.n_tokens = 1
            batch.token[0] = int(tokens[0])
            batch.pos[0] = start_pos
            batch.n_seq_id[0] = 1
            batch.seq_id[0][0] = seq_id
            batch.logits[0] = 1
            return int(self._llama_decode(ctx, batch))

        tok_arr = np.asarray(tokens, dtype=np.int32)
        for offset in range(0, total, n_batch):
            n_tok = min(n_batch, total - offset)
            batch = self._llama_batch_init(n_tok, 0, 1)
            try:
                batch.n_tokens = n_tok
                np.ctypeslib.as_array(batch.token, shape=(n_tok,))[:] = tok_arr[offset : offset + n_tok]
                np.ctypeslib.as_array(batch.pos, shape=(n_tok,))[:] = np.arange(
                    start_pos + offset, start_pos + offset + n_tok, dtype=np.int32
                )
                np.ctypeslib.as_array(batch.n_seq_id, shape=(n_tok,))[:] = 1
                logits_view = np.ctypeslib.as_array(batch.logits, shape=(n_tok,))
                if logits_last_only:
                    logits_view.fill(0)
                    if offset + n_tok == total:
                        logits_view[n_tok - 1] = 1
                else:
                    logits_view.fill(1)
                for i in range(n_tok):
                    batch.seq_id[i][0] = seq_id
                rc = int(self._llama_decode(ctx, batch))
                if rc != 0:
                    return rc
            finally:
                self._llama_batch_free(batch)
        return 0
