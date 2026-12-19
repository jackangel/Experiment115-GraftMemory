"""
Unit and orchestration tests for KV-shelf paging:
  1. KVShelfStore (compression round-trip, bounded RAM LRU eviction with/without backing_dir, temporary_kv_shelves)
  2. KVShelfLib (has_kv_shelf_api against bin/llama.dll + ctypes argtypes/restype verification)
  3. MiniCPM5ShelfGraftEngine incremental KV-cache orchestration (multi-turn delta decode,
     middle eviction + window_slide, KV recall with rope_shift vs text-prefill fallback)

Run: python -m unittest discover -s LMServer/shelf_graft_minicpm5 -p "test_kv_shelf_paging.py" -v
"""

import ctypes
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock

import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_LMSERVER_DIR = os.path.dirname(_THIS_DIR)
if _LMSERVER_DIR not in sys.path:
    sys.path.insert(0, _LMSERVER_DIR)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

# Ensure real external_shelf_store is loaded (not a stub from another test module)
_ess_mod = sys.modules.get("external_shelf_store")
if _ess_mod is not None and not getattr(_ess_mod, "__file__", None):
    del sys.modules["external_shelf_store"]

# Ensure llama_cpp stub is available if llama_cpp isn't installed in test env
if "llama_cpp" not in sys.modules:
    try:
        import llama_cpp  # noqa: F401
    except ImportError:
        llama_stub = types.ModuleType("llama_cpp")
        llama_stub.Llama = MagicMock()
        llama_stub.LogitsProcessorList = lambda lst: lst
        llama_stub.StoppingCriteriaList = lambda lst: lst
        sys.modules["llama_cpp"] = llama_stub

if "hierarchical_memory" not in sys.modules:
    try:
        import hierarchical_memory  # noqa: F401
    except ImportError:
        hm_stub = types.ModuleType("hierarchical_memory")
        hm_stub.SurprisalMemoryGate = MagicMock()
        sys.modules["hierarchical_memory"] = hm_stub

from external_shelf_store import ExternalShelfBank, KVShelfStore, compute_chunk_landmarks
from kv_shelf_bindings import KVShelfLib
from shelf_graft_minicpm5.serve_cpp import ActiveKVState, MiniCPM5ShelfGraftEngine


class KVShelfStoreTests(unittest.TestCase):
    def test_put_get_compression_round_trip_preserves_bytes_and_metadata(self):
        payload = (b"KV_HEADER_BLOCK_" + bytes(range(256))) * 32
        store = KVShelfStore(max_kv_ram_mb=16, compress=True)
        entry = store.put(
            shelf_id=7,
            kv_bytes=payload,
            orig_p0=1024,
            orig_p1=1088,
            n_tokens=64,
        )
        self.assertTrue(entry.compressed)
        self.assertIn(entry.codec, ("lz4", "zlib"))
        self.assertEqual(entry.storage_tier, "ram")
        self.assertLess(entry.stored_bytes, len(payload))

        res = store.get(7)
        self.assertIsNotNone(res)
        got_bytes, orig_p0, orig_p1, n_tokens = res
        self.assertEqual(got_bytes, payload)
        self.assertEqual((orig_p0, orig_p1, n_tokens), (1024, 1088, 64))

    def test_bounded_ram_eviction_with_backing_dir_spills_to_disk_and_recalls(self):
        # Each uncompressed 10 KB blob fits ~1-2 in a 0.015 MB (~15.7 KB) RAM budget
        blob_a = os.urandom(10 * 1024)
        blob_b = os.urandom(10 * 1024)
        with tempfile.TemporaryDirectory() as tmpdir:
            store = KVShelfStore(
                max_kv_ram_mb=15 * 1024 / (1024 * 1024),  # 15 KB
                backing_dir=tmpdir,
                compress=False,
            )
            e1 = store.put(shelf_id=1, kv_bytes=blob_a, orig_p0=0, orig_p1=64, n_tokens=64)
            self.assertEqual(e1.storage_tier, "ram")

            e2 = store.put(shelf_id=2, kv_bytes=blob_b, orig_p0=64, orig_p1=128, n_tokens=64)
            self.assertEqual(e2.storage_tier, "ram")

            # Shelf 1 should have been spilled to disk
            e1_after = store.get_entry(1)
            self.assertIsNotNone(e1_after)
            self.assertEqual(e1_after.storage_tier, "disk")
            self.assertTrue(os.path.exists(e1_after.disk_path))
            self.assertLessEqual(store.current_ram_bytes, store.max_kv_ram_bytes)
            self.assertGreater(store.current_disk_bytes, 0)

            # Reading shelf 1 back from disk returns exact bytes and promotes it to RAM
            got_1 = store.get(1)
            self.assertIsNotNone(got_1)
            self.assertEqual(got_1[0], blob_a)
            self.assertEqual(got_1[1:], (0, 64, 64))

    def test_bounded_ram_eviction_without_backing_dir_drops_lru(self):
        blob_a = os.urandom(10 * 1024)
        blob_b = os.urandom(10 * 1024)
        store = KVShelfStore(
            max_kv_ram_mb=15 * 1024 / (1024 * 1024),  # 15 KB
            backing_dir=None,
            compress=False,
        )
        store.put(shelf_id=10, kv_bytes=blob_a, orig_p0=0, orig_p1=64, n_tokens=64)
        store.put(shelf_id=11, kv_bytes=blob_b, orig_p0=64, orig_p1=128, n_tokens=64)

        self.assertIsNone(store.get(10))
        self.assertEqual(store.evicted_shelves, 1)
        got_11 = store.get(11)
        self.assertIsNotNone(got_11)
        self.assertEqual(got_11[0], blob_b)

    def test_temporary_kv_shelves_context_cleanup(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = KVShelfStore(max_kv_ram_mb=16, backing_dir=tmpdir, compress=False)
            store.put(shelf_id=0, kv_bytes=b"perm-0", orig_p0=0, orig_p1=64, n_tokens=64)

            with store.temporary_kv_shelves() as tmp_store:
                tmp_store.put(shelf_id=1, kv_bytes=b"temp-1", orig_p0=64, orig_p1=128, n_tokens=64)
                tmp_store.put(shelf_id=2, kv_bytes=b"temp-2", orig_p0=128, orig_p1=192, n_tokens=64)
                self.assertEqual(len(store), 3)

            self.assertEqual(len(store), 1)
            self.assertIsNotNone(store.get(0))
            self.assertIsNone(store.get(1))
            self.assertIsNone(store.get(2))


class KVShelfLibTests(unittest.TestCase):
    def test_has_kv_shelf_api_and_ctypes_signatures_on_llama_dll(self):
        dll_path = os.path.join(_THIS_DIR, "bin", "llama.dll")
        if not os.path.isfile(dll_path):
            self.skipTest(f"Custom llama.dll not found at {dll_path}")

        kv_lib = KVShelfLib(lib_path=dll_path)
        self.assertTrue(kv_lib.has_kv_shelf_api())

        # Verify ctypes argtypes and restype definitions
        self.assertEqual(
            kv_lib._llama_kv_shelf_get_size.argtypes,
            [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32],
        )
        self.assertEqual(kv_lib._llama_kv_shelf_get_size.restype, ctypes.c_size_t)

        self.assertEqual(
            kv_lib._llama_kv_shelf_export_range.argtypes,
            [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_size_t,
            ],
        )
        self.assertEqual(kv_lib._llama_kv_shelf_export_range.restype, ctypes.c_size_t)

        self.assertEqual(
            kv_lib._llama_kv_shelf_import_range.argtypes,
            [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_size_t,
                ctypes.c_int32,
            ],
        )
        self.assertEqual(kv_lib._llama_kv_shelf_import_range.restype, ctypes.c_size_t)

        self.assertEqual(
            kv_lib._llama_kv_window_slide.argtypes,
            [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32],
        )
        self.assertEqual(kv_lib._llama_kv_window_slide.restype, ctypes.c_int32)

        if kv_lib._llama_set_embeddings is not None:
            self.assertEqual(
                kv_lib._llama_set_embeddings.argtypes,
                [ctypes.c_void_p, ctypes.c_bool],
            )
            self.assertIsNone(kv_lib._llama_set_embeddings.restype)


class _MockKVShelfLib:
    """Lightweight in-memory mock of KVShelfLib tracking KV calls and positions."""

    def __init__(self):
        self.decode_calls = []
        self.seq_rm_calls = []
        self.seq_add_calls = []
        self.export_calls = []
        self.import_calls = []
        self.slide_calls = []
        self.set_embeddings_calls = []
        self.exported_payload = b"MOCK_KV_SLICE_DATA_V1" * 8

    def has_kv_shelf_api(self) -> bool:
        return True

    def set_embeddings(self, ctx_ptr, enabled: bool) -> None:
        self.set_embeddings_calls.append(bool(enabled))

    def seq_rm(self, ctx_ptr, seq_id: int, p0: int, p1: int) -> bool:
        self.seq_rm_calls.append((seq_id, p0, p1))
        return True

    def seq_add(self, ctx_ptr, seq_id: int, p0: int, p1: int, delta: int) -> None:
        self.seq_add_calls.append((seq_id, p0, p1, delta))

    def export_range(self, ctx_ptr, seq_id: int, p0: int, p1: int) -> bytes:
        self.export_calls.append((seq_id, p0, p1))
        return self.exported_payload

    def import_range(
        self, ctx_ptr, seq_id: int, dst_p0: int, data: bytes, rope_shift: int = 0
    ) -> int:
        self.import_calls.append((seq_id, dst_p0, data, rope_shift))
        return len(data)

    def window_slide(self, ctx_ptr, seq_id: int, evict_p0: int, evict_p1: int) -> int:
        self.slide_calls.append((seq_id, evict_p0, evict_p1))
        return 0

    def decode_tokens(
        self,
        ctx_ptr,
        tokens,
        start_pos: int,
        seq_id: int = 0,
        n_batch: int = 512,
        logits_last_only: bool = True,
    ) -> int:
        self.decode_calls.append((list(tokens), start_pos, seq_id, logits_last_only))
        return 0


class _MockLlama:
    IM_END_ID = 999

    def __init__(self):
        self.ctx = ctypes.c_void_p(0x1234)

    def tokenize(self, text_bytes: bytes, add_bos: bool = False, special: bool = False):
        if text_bytes == b"<|im_end|>":
            return [self.IM_END_ID]
        return [300 + (b % 200) for b in text_bytes[:32]] or [301]

    def detokenize(self, toks):
        return (" ".join(f"t{int(t)}" for t in toks)).encode("utf-8")


def _make_orchestration_engine(
    chunk_size: int = 64,
    max_kv_ram_mb: float = 16.0,
    backing_dir=None,
    kv_recall_band: int = 256,
    kv_evict_block: int = 2048,
):
    import threading

    engine = MiniCPM5ShelfGraftEngine.__new__(MiniCPM5ShelfGraftEngine)
    engine.llm = _MockLlama()
    engine.kv_lib = _MockKVShelfLib()
    engine.n_vocab = 32000
    engine.max_active_tokens = 32768
    engine.device = torch.device("cpu")
    engine.kv_paging_mode = "kv"
    engine.sidecar = None
    engine.self_weights = None
    engine.sessions = {}
    engine.lock = threading.RLock()
    engine.shelf_bank = ExternalShelfBank(
        max_shelves=128,
        d_key=64,
        chunk_size=chunk_size,
        key_quant="none",
        token_dtype="int32",
    )
    engine.kv_store = KVShelfStore(
        max_kv_ram_mb=max_kv_ram_mb,
        backing_dir=backing_dir,
        compress=True,
        shelf_bank=engine.shelf_bank,
    )
    engine.args = types.SimpleNamespace(
        kv_recall_band=kv_recall_band,
        kv_paging_mode="kv",
        max_kv_ram_mb=max_kv_ram_mb,
        kv_evict_block=kv_evict_block,
    )
    engine._kv_states = {}
    engine._active_kv_session_id = None
    return engine


class IncrementalKVOrchestrationTests(unittest.TestCase):
    def test_multi_turn_delta_decode_skips_pinned_sys_and_prior_history(self):
        engine = _make_orchestration_engine(chunk_size=64, kv_recall_band=0)
        ctx_ptr = engine.llm.ctx
        kv_state = ActiveKVState()

        # Construct a 16K+ pinned_sys (within _find_sys_end's 18432 search limit) + 24K total prompt
        # 2 occurrences of IM_END_ID mark the end of system + tools prefix
        pinned_sys = [100] * 16000
        pinned_sys[500] = _MockLlama.IM_END_ID
        pinned_sys[15999] = _MockLlama.IM_END_ID

        history_t1 = list(range(1000, 9000))  # 8,000 tokens -> total 24,000
        prompt_t1 = pinned_sys + history_t1

        delta_1, voff_1 = engine._prepare_kv_for_prompt(
            ctx_ptr, kv_state, prompt_t1, max_keep=32768, use_shelf_bank=True
        )
        self.assertEqual(delta_1, len(prompt_t1))
        self.assertEqual(voff_1, 0)
        self.assertEqual(kv_state.sys_end, 16000)
        self.assertEqual(len(kv_state.active_tokens), 24000)

        # Turn 2: append only 48 new tokens
        engine.kv_lib.decode_calls.clear()
        new_turn_toks = list(range(20000, 20048))
        prompt_t2 = prompt_t1 + new_turn_toks

        delta_2, voff_2 = engine._prepare_kv_for_prompt(
            ctx_ptr, kv_state, prompt_t2, max_keep=32768, use_shelf_bank=True
        )
        self.assertEqual(delta_2, 48)
        self.assertEqual(voff_2, 0)
        self.assertEqual(len(engine.kv_lib.decode_calls), 1)
        decoded_toks, start_pos, seq_id, logits_last = engine.kv_lib.decode_calls[0]
        self.assertEqual(decoded_toks, new_turn_toks)
        self.assertEqual(start_pos, 24000)
        self.assertEqual(seq_id, 0)
        self.assertTrue(logits_last)
        self.assertEqual(len(kv_state.active_tokens), 24048)

    def test_eviction_and_window_slide_exports_middle_to_kv_store(self):
        engine = _make_orchestration_engine(chunk_size=64, kv_recall_band=0)
        ctx_ptr = engine.llm.ctx
        kv_state = ActiveKVState()

        # sys_end = 128, max_keep = 512
        pinned_sys = [100] * 128
        pinned_sys[32] = _MockLlama.IM_END_ID
        pinned_sys[127] = _MockLlama.IM_END_ID
        turn_1 = pinned_sys + list(range(1000, 1280))  # 128 + 280 = 408 <= 512

        engine._prepare_kv_for_prompt(
            ctx_ptr, kv_state, turn_1, max_keep=512, use_shelf_bank=True
        )
        self.assertEqual(kv_state.evictions_count, 0)

        # Turn 2 adds 200 tokens -> 408 + 200 = 608 > max_keep (512) -> coarse block eviction
        turn_2 = turn_1 + list(range(2000, 2200))
        delta_2, voff_2 = engine._prepare_kv_for_prompt(
            ctx_ptr, kv_state, turn_2, max_keep=512, use_shelf_bank=True
        )
        self.assertEqual(delta_2, 200)
        self.assertGreaterEqual(kv_state.evictions_count, 2)
        self.assertEqual(voff_2, kv_state.evictions_count * 64)
        self.assertLessEqual(len(kv_state.active_tokens), 512)

        # Coarse block eviction: exports each 64-token chunk sequentially and issues a single window_slide
        self.assertEqual(len(engine.kv_lib.export_calls), kv_state.evictions_count)
        self.assertEqual(len(engine.kv_lib.slide_calls), 1)
        expected_evict_p1 = 128 + kv_state.evictions_count * 64
        self.assertEqual(engine.kv_lib.slide_calls[0], (0, 128, expected_evict_p1))
        for idx, (seq_id, p0, p1) in enumerate(engine.kv_lib.export_calls):
            self.assertEqual(seq_id, 0)
            self.assertEqual(p0, 128 + idx * 64)
            self.assertEqual(p1, 128 + (idx + 1) * 64)

        # Verify KVShelfStore received the evicted KV blobs with orig_p0 == exported c_p0
        self.assertEqual(len(engine.kv_store), kv_state.evictions_count)
        for idx, (shelf_id, orig_p0, orig_p1) in enumerate(kv_state.evicted_ranges):
            self.assertEqual(orig_p0, 128 + idx * 64)
            self.assertEqual(orig_p1, 128 + (idx + 1) * 64)
            entry = engine.kv_store.get(shelf_id)
            self.assertIsNotNone(entry)
            self.assertEqual(entry[0], engine.kv_lib.exported_payload)
            self.assertEqual(entry[1:], (orig_p0, orig_p1, 64))

    def test_recall_uses_import_range_with_rope_shift_and_falls_back_when_evicted(self):
        engine = _make_orchestration_engine(chunk_size=64, kv_recall_band=256)
        ctx_ptr = engine.llm.ctx

        # Populate two shelves in ExternalShelfBank:
        #   shelf 0: has a cached KV blob in KVShelfStore (orig_p0=512)
        #   shelf 1: has NO cached KV blob in KVShelfStore (text-prefill fallback)
        toks_0 = torch.arange(5000, 5064, dtype=torch.long).unsqueeze(0)
        toks_1 = torch.arange(6000, 6064, dtype=torch.long).unsqueeze(0)
        key_0 = compute_chunk_landmarks(toks_0, vocab_size=32000, d_key=64)
        key_1 = compute_chunk_landmarks(toks_1, vocab_size=32000, d_key=64)

        sid_0 = engine.shelf_bank.add_shelves(key_0, toks_0)
        sid_1 = engine.shelf_bank.add_shelves(key_1, toks_1)
        engine.kv_store.put(
            shelf_id=sid_0,
            kv_bytes=b"CACHED_KV_BLOB_0" * 16,
            orig_p0=512,
            orig_p1=576,
            n_tokens=64,
            landmark_key=key_0[0],
        )

        kv_state = ActiveKVState(
            active_tokens=[100] * 128 + list(range(7000, 7256)),
            sys_end=128,
            recall_len=0,
        )

        # Force _select_recall_shelves to return [sid_0, sid_1] deterministically
        engine._select_recall_shelves = lambda q_toks, cap, session_id=None: [sid_0, sid_1]

        changed = engine._page_recall_shelves(
            ctx_ptr,
            kv_state,
            query_tokens=list(range(5000, 5032)),
            max_keep=1024,
            use_shelf_bank=True,
        )
        self.assertTrue(changed)
        self.assertEqual(kv_state.recall_len, 128)
        self.assertEqual(kv_state.recall_shelf_ids, [sid_0, sid_1])
        self.assertEqual(kv_state.last_kv_hits, 1)
        self.assertEqual(kv_state.last_text_fallbacks, 1)
        self.assertEqual(kv_state.kv_shelves_paged, 1)

        # Tail-injected recall: no seq_add shifting on the existing history prefix
        self.assertEqual(engine.kv_lib.seq_add_calls, [])

        # Shelf 0 uses import_range at tail dst_p0=384 (128 + 256) with rope_shift = 384 - 512 = -128
        # Shelf 1 (missing KV blob) decodes directly onto seq_id=0 at dst_p0=448 (384 + 64)
        self.assertEqual(len(engine.kv_lib.import_calls), 1)
        seq_id, dst_p0, data, rope_shift = engine.kv_lib.import_calls[0]
        self.assertEqual(seq_id, 0)
        self.assertEqual(dst_p0, 384)
        self.assertEqual(data, b"CACHED_KV_BLOB_0" * 16)
        self.assertEqual(rope_shift, 384 - 512)

        self.assertEqual(len(engine.kv_lib.decode_calls), 1)
        dec_toks, start_pos, dec_seq, logits_last = engine.kv_lib.decode_calls[0]
        self.assertEqual(dec_toks, list(range(6000, 6064)))
        self.assertEqual(start_pos, 448)
        self.assertEqual(dec_seq, 0)
        self.assertFalse(logits_last)

    def test_session_isolation_and_can_pair_neighbor(self):
        bank = ExternalShelfBank(
            max_shelves=32, d_key=64, chunk_size=64, key_quant="none", token_dtype="int32"
        )
        store = KVShelfStore(max_kv_ram_mb=16, compress=False, shelf_bank=bank)

        # Legacy checkpoint shelves (session_id="") + sess_A (group 1) + sess_B (group 1) + sess_A (group 2)
        t_legacy = torch.arange(100, 100 + 128, dtype=torch.long).reshape(2, 64)
        k_legacy = compute_chunk_landmarks(t_legacy, vocab_size=32000, d_key=64)
        s_leg = bank.add_shelves(k_legacy, t_legacy, session_id="", chunk_group_id=0)

        t_a1 = torch.arange(1000, 1000 + 128, dtype=torch.long).reshape(2, 64)
        k_a1 = compute_chunk_landmarks(t_a1, vocab_size=32000, d_key=64)
        s_a1 = bank.add_shelves(k_a1, t_a1, session_id="sess_A", chunk_group_id=1)

        t_b1 = torch.arange(2000, 2000 + 64, dtype=torch.long).reshape(1, 64)
        k_b1 = compute_chunk_landmarks(t_b1, vocab_size=32000, d_key=64)
        s_b1 = bank.add_shelves(k_b1, t_b1, session_id="sess_B", chunk_group_id=1)

        t_a2 = torch.arange(3000, 3000 + 64, dtype=torch.long).reshape(1, 64)
        k_a2 = compute_chunk_landmarks(t_a2, vocab_size=32000, d_key=64)
        s_a2 = bank.add_shelves(k_a2, t_a2, session_id="sess_A", chunk_group_id=2)

        # Session masks isolate each session strictly
        mask_a = bank.get_session_mask("sess_A").tolist()
        self.assertEqual(mask_a, [False, False, True, True, False, True])
        mask_b = bank.get_session_mask("sess_B").tolist()
        self.assertEqual(mask_b, [False, False, False, False, True, False])
        mask_leg = bank.get_session_mask("").tolist()
        self.assertEqual(mask_leg, [True, True, False, False, False, False])

        # Neighbor pairing respects both session_id and chunk_group_id boundaries
        self.assertTrue(bank.can_pair_neighbor(s_leg, s_leg + 1))
        self.assertFalse(bank.can_pair_neighbor(s_leg + 1, s_a1))  # "" -> sess_A
        self.assertTrue(bank.can_pair_neighbor(s_a1, s_a1 + 1))    # sess_A group 1
        self.assertFalse(bank.can_pair_neighbor(s_a1 + 1, s_b1))   # sess_A -> sess_B
        self.assertFalse(bank.can_pair_neighbor(s_b1, s_a2))       # sess_B -> sess_A
        self.assertFalse(bank.can_pair_neighbor(s_a1 + 1, s_a2))   # sess_A group 1 -> group 2

        # KVShelfStore.clear_session removes only target session
        store.put(s_a1, b"blob-a1", 128, 192, 64, session_id="sess_A", chunk_group_id=1)
        store.put(s_b1, b"blob-b1", 128, 192, 64, session_id="sess_B", chunk_group_id=1)
        removed = store.clear_session("sess_A")
        self.assertEqual(removed, 1)
        self.assertIsNone(store.get(s_a1))
        self.assertIsNotNone(store.get(s_b1))

    def test_query_block_keys_include_global_filtering(self):
        bank = ExternalShelfBank(
            max_shelves=16,
            d_key=64,
            chunk_size=64,
            key_quant="none",
            token_dtype="int32",
            n_layer=2,
            n_head_kv=2,
            d_head_k=4,
            block_key_quant="float16",
        )
        toks = torch.arange(100, 164, dtype=torch.long).unsqueeze(0)
        keys = compute_chunk_landmarks(toks, vocab_size=32000, d_key=64)

        s_global = bank.add_shelves(keys, toks, session_id="", chunk_group_id=0)
        s_a = bank.add_shelves(keys, toks, session_id="sess_A", chunk_group_id=1)
        s_b = bank.add_shelves(keys, toks, session_id="sess_B", chunk_group_id=1)

        k_global = torch.full((2, 2, 4), 10.0)
        k_a = torch.full((2, 2, 4), 5.0)
        k_b = torch.full((2, 2, 4), 20.0)
        bank.write_block_keys(s_global, k_global, k_global)
        bank.write_block_keys(s_a, k_a, k_a)
        bank.write_block_keys(s_b, k_b, k_b)

        q = torch.ones((2, 2, 4), dtype=torch.float32)

        # Default (include_global=False): only sess_A
        res_a_default = bank.query_block_keys(q, top_k=10, session_id="sess_A")
        self.assertEqual([sid for sid, _ in res_a_default], [s_a])

        res_a_no_global = bank.query_block_keys(q, top_k=10, session_id="sess_A", include_global=False)
        self.assertEqual([sid for sid, _ in res_a_no_global], [s_a])

        # include_global=True: sess_A + global "", excluding sess_B
        res_a_with_global = bank.query_block_keys(q, top_k=10, session_id="sess_A", include_global=True)
        self.assertEqual([sid for sid, _ in res_a_with_global], [s_global, s_a])

        # sess_B with include_global=False: only sess_B
        res_b_no_global = bank.query_block_keys(q, top_k=10, session_id="sess_B", include_global=False)
        self.assertEqual([sid for sid, _ in res_b_no_global], [s_b])

        # session_id=None: all shelves
        res_all = bank.query_block_keys(q, top_k=10, session_id=None)
        self.assertEqual([sid for sid, _ in res_all], [s_b, s_global, s_a])

    def test_coarse_block_eviction_stores_orig_p0_equal_to_evict_p0(self):
        engine = _make_orchestration_engine(
            chunk_size=64, kv_recall_band=0, kv_evict_block=192
        )
        ctx_ptr = engine.llm.ctx
        kv_state = ActiveKVState()

        pinned_sys = [100] * 128
        pinned_sys[32] = _MockLlama.IM_END_ID
        pinned_sys[127] = _MockLlama.IM_END_ID

        # Turn 1: 128 + 384 = 512 (fits in max_keep=512)
        turn_1 = pinned_sys + list(range(1000, 1384))
        engine._prepare_kv_for_prompt(ctx_ptr, kv_state, turn_1, max_keep=512, use_shelf_bank=True)
        self.assertEqual(kv_state.evictions_count, 0)

        # Turn 2: +192 tokens -> triggers 1 coarse block eviction of 192 tokens (3 chunks of 64)
        turn_2 = turn_1 + list(range(2000, 2192))
        engine._prepare_kv_for_prompt(ctx_ptr, kv_state, turn_2, max_keep=512, use_shelf_bank=True)
        self.assertEqual(kv_state.evictions_count, 3)
        self.assertEqual(len(engine.kv_lib.slide_calls), 1)
        self.assertEqual(engine.kv_lib.slide_calls[0], (0, 128, 128 + 192))

        # Turn 3: +192 tokens -> virtual_pos_offset is now 192, yet orig_p0 must STILL be evict_p0 (128..320), NOT 128 + 192
        engine.kv_lib.export_calls.clear()
        engine.kv_lib.slide_calls.clear()
        turn_3 = turn_2 + list(range(3000, 3192))
        engine._prepare_kv_for_prompt(ctx_ptr, kv_state, turn_3, max_keep=512, use_shelf_bank=True)
        self.assertEqual(len(engine.kv_lib.slide_calls), 1)
        self.assertEqual(engine.kv_lib.slide_calls[0], (0, 128, 128 + 192))
        for idx, (sid, orig_p0, orig_p1) in enumerate(kv_state.evicted_ranges[-3:]):
            self.assertEqual(orig_p0, 128 + idx * 64)
            self.assertEqual(orig_p1, 128 + (idx + 1) * 64)
            stored = engine.kv_store.get(sid)
            self.assertIsNotNone(stored)
            self.assertEqual(stored[1], orig_p0)

    def test_tail_injected_recall_preserves_stable_history_without_seq_add(self):
        engine = _make_orchestration_engine(
            chunk_size=64, kv_recall_band=64, kv_evict_block=64
        )
        ctx_ptr = engine.llm.ctx
        kv_state = ActiveKVState()

        # Populate two shelves in bank
        t0 = torch.arange(5000, 5064, dtype=torch.long).unsqueeze(0)
        t1 = torch.arange(6000, 6064, dtype=torch.long).unsqueeze(0)
        k0 = compute_chunk_landmarks(t0, vocab_size=32000, d_key=64)
        k1 = compute_chunk_landmarks(t1, vocab_size=32000, d_key=64)
        s0 = engine.shelf_bank.add_shelves(k0, t0, session_id="s1", chunk_group_id=0)
        s1 = engine.shelf_bank.add_shelves(k1, t1, session_id="s1", chunk_group_id=0)
        engine.kv_store.put(s0, b"BLOB0" * 16, 128, 192, 64, session_id="s1")
        engine.kv_store.put(s1, b"BLOB1" * 16, 192, 256, 64, session_id="s1")

        # Mark ephemeral tail using [Ephemeral Turn Context]
        eph_marker = [8800, 8801, 8802]
        engine.llm.detokenize = lambda toks: (
            "[Ephemeral Turn Context] turn1"
            if 8800 in toks
            else " ".join(f"t{int(t)}" for t in toks)
        ).encode("utf-8")

        pinned_sys = [100] * 128
        pinned_sys[32] = _MockLlama.IM_END_ID
        pinned_sys[127] = _MockLlama.IM_END_ID
        stable_hist = list(range(1000, 1448))  # 448 tokens -> forces eviction under max_keep=512

        # Turn 1: initial decode with s0 recalled (evicts middle chunks, leaving virtual_pos_offset > 0)
        engine._select_recall_shelves = lambda q, cap, session_id=None: [s0]
        p1 = pinned_sys + stable_hist + eph_marker
        engine._prepare_kv_for_prompt(ctx_ptr, kv_state, p1, max_keep=512, use_shelf_bank=True)
        self.assertGreater(kv_state.virtual_pos_offset, 0)
        kept_hist_len = kv_state.history_len
        history_end = 128 + kept_hist_len

        # Turn 2: same stable_hist, different recall [s1], new ephemeral tail
        engine.kv_lib.seq_rm_calls.clear()
        engine.kv_lib.seq_add_calls.clear()
        engine.kv_lib.import_calls.clear()
        engine.kv_lib.decode_calls.clear()
        engine._select_recall_shelves = lambda q, cap, session_id=None: [s1]
        eph_marker_2 = [8900, 8901, 8902]
        engine.llm.detokenize = lambda toks: (
            "[Ephemeral Turn Context] turn2"
            if 8900 in toks
            else " ".join(f"t{int(t)}" for t in toks)
        ).encode("utf-8")
        p2 = pinned_sys + stable_hist + eph_marker_2
        engine._prepare_kv_for_prompt(ctx_ptr, kv_state, p2, max_keep=520, use_shelf_bank=True)

        # Stable history [128..history_end) was NEVER removed or shifted via seq_add
        self.assertEqual(engine.kv_lib.seq_add_calls, [])
        self.assertEqual(engine.kv_lib.seq_rm_calls, [(0, history_end, -1)])
        self.assertEqual(kv_state.history_len, kept_hist_len)
        self.assertEqual(kv_state.recall_shelf_ids, [s1])
        self.assertEqual(engine.kv_lib.import_calls[0][1], history_end)
        # Only ephemeral tail decoded after new recall band (history_end + 64)
        self.assertEqual(len(engine.kv_lib.decode_calls), 1)
        self.assertEqual(engine.kv_lib.decode_calls[0][0], eph_marker_2)
        self.assertEqual(engine.kv_lib.decode_calls[0][1], history_end + 64)

    def test_set_embeddings_toggle_during_prefill(self):
        engine = _make_orchestration_engine(chunk_size=64, kv_recall_band=0)
        ctx_ptr = engine.llm.ctx
        kv_state = ActiveKVState()

        # Enable self_weights so need_final_embeddings=True
        engine.self_weights = types.SimpleNamespace(enabled=True)
        pinned_sys = [100] * 128
        pinned_sys[32] = _MockLlama.IM_END_ID
        pinned_sys[127] = _MockLlama.IM_END_ID
        prompt = pinned_sys + list(range(1000, 1064))

        engine._prepare_kv_for_prompt(ctx_ptr, kv_state, prompt, max_keep=1024, use_shelf_bank=True)
        # Prefill head uses False, final token uses True, then resets to False
        self.assertEqual(engine.kv_lib.set_embeddings_calls, [False, True, False])

        # When self_weights is disabled, True is never passed
        engine.kv_lib.set_embeddings_calls.clear()
        engine.self_weights = None
        kv_state2 = ActiveKVState()
        engine._prepare_kv_for_prompt(ctx_ptr, kv_state2, prompt, max_keep=1024, use_shelf_bank=True)
        self.assertNotIn(True, engine.kv_lib.set_embeddings_calls)

    def test_train_weights_step_invalidates_kv_states(self):
        engine = _make_orchestration_engine(chunk_size=64, kv_recall_band=0)
        engine.args.self_weights = "weights.pt"
        engine.llm.reset = MagicMock()
        engine.llm.eval = MagicMock()
        engine.llm._ctx = types.SimpleNamespace(ctx=engine.llm.ctx)
        engine._get_live_hidden_state = lambda: [0.1] * 16
        engine.self_weights = types.SimpleNamespace(
            enabled=True,
            kl_weight=0.1,
            l2_weight=1e-3,
            step_count=0,
            train_step=lambda **kwargs: {"loss": 0.5, "ce_loss": 0.4, "kl_loss": 0.05, "l2_loss": 0.05},
            save=lambda path=None: path or "weights.pt",
        )
        engine._kv_states["sess-1"] = ActiveKVState(session_id="sess-1")
        engine._active_kv_session_id = "sess-1"

        res = engine.train_weights_step(prompt="hello world", correction="fixed")
        self.assertTrue(res["ok"])
        engine.llm.reset.assert_called_once()
        self.assertEqual(engine._kv_states, {})
        self.assertIsNone(engine._active_kv_session_id)

    def test_select_recall_shelves_honors_kv_recall_band_above_1280(self):
        engine = _make_orchestration_engine(chunk_size=64, kv_recall_band=4096)
        t_other = torch.arange(1000, 1000 + 15 * 64, dtype=torch.long).reshape(15, 64)
        k_other = compute_chunk_landmarks(t_other, vocab_size=32000, d_key=64)
        engine.shelf_bank.add_shelves(k_other, t_other, session_id="other-sess", chunk_group_id=0)

        t_target = torch.arange(2000, 2000 + 25 * 64, dtype=torch.long).reshape(25, 64)
        t_target[:, 0] = 5555
        t_target[:, 1] = 5556
        k_target = compute_chunk_landmarks(t_target, vocab_size=32000, d_key=64)
        engine.shelf_bank.add_shelves(k_target, t_target, session_id="target-sess", chunk_group_id=1)

        sel = engine._select_recall_shelves(
            [5555, 5556, 2002, 2003], max_recall_tokens=4096, session_id="target-sess"
        )
        self.assertEqual(len(sel), 25)
        self.assertGreater(len(sel) * 64, 1280)
        self.assertTrue(all(engine.shelf_bank.shelf_sessions[i] == "target-sess" for i in sel))

    def test_query_memory_shelves_empty_query_or_empty_bank(self):
        engine = _make_orchestration_engine(chunk_size=64)
        self.assertEqual(
            engine.query_memory_shelves("sess-a", "", top_k=4, include_global=False),
            {"ok": True, "matches": [], "summary_text": ""},
        )
        self.assertEqual(
            engine.query_memory_shelves("sess-a", "   ", top_k=4, include_global=False),
            {"ok": True, "matches": [], "summary_text": ""},
        )
        self.assertEqual(
            engine.query_memory_shelves("sess-a", "anything here", top_k=4, include_global=False),
            {"ok": True, "matches": [], "summary_text": ""},
        )
        self.assertEqual(
            engine.query_memory_shelves(None, "anything here", top_k=4, include_global=False),
            {"ok": True, "matches": [], "summary_text": ""},
        )

    def test_query_memory_shelves_isolation_neighbor_and_tag_stripping(self):
        engine = _make_orchestration_engine(chunk_size=64)
        tok_text = {
            7001: "<|im_start|>user\n<think>hidden thought</think> ",
            7002: "alpha_secret ",
            7003: "beta_token ",
            7004: "<tool_call>ignore_me</tool_call> primary_fact",
            7005: " neighbor_continuation",
            8001: "other_session_fact ",
        }
        engine.llm.tokenize = lambda b, add_bos=False, special=False: (
            [7002, 7003] if b"alpha_secret" in b else [9101, 9102]
        )
        engine.llm.detokenize = lambda toks: (
            "".join(tok_text.get(int(t), "") for t in toks)
        ).encode("utf-8")

        # Add 10 background shelves in sess-a so df=1 <= max(4, n_rows//10)
        t_bg = torch.arange(1000, 1000 + 10 * 64, dtype=torch.long).reshape(10, 64)
        k_bg = compute_chunk_landmarks(t_bg, vocab_size=32000, d_key=64)
        engine.shelf_bank.add_shelves(k_bg, t_bg, session_id="sess-a", chunk_group_id=0)

        # Add 2 contiguous shelves in sess-a (same chunk_group_id=1) for neighbor pairing
        t_a = torch.full((2, 64), 3000, dtype=torch.long)
        t_a[0, 0] = 7001
        t_a[0, 1] = 7002
        t_a[0, 2] = 7003
        t_a[0, 3] = 7004
        t_a[1, 0] = 7005
        k_a = compute_chunk_landmarks(t_a, vocab_size=32000, d_key=64)
        engine.shelf_bank.add_shelves(k_a, t_a, session_id="sess-a", chunk_group_id=1)

        # Add 1 shelf in sess-b with same rare tokens
        t_b = torch.full((1, 64), 4000, dtype=torch.long)
        t_b[0, 0] = 7002
        t_b[0, 1] = 7003
        t_b[0, 2] = 8001
        k_b = compute_chunk_landmarks(t_b, vocab_size=32000, d_key=64)
        engine.shelf_bank.add_shelves(k_b, t_b, session_id="sess-b", chunk_group_id=2)

        # Session-isolated query (include_global=False)
        res_iso = engine.query_memory_shelves("sess-a", "alpha_secret beta_token", top_k=4, include_global=False)
        self.assertTrue(res_iso["ok"])
        self.assertEqual(len(res_iso["matches"]), 1)
        self.assertEqual(res_iso["matches"][0]["session_id"], "sess-a")
        text = res_iso["matches"][0]["text"]
        self.assertIn("primary_fact", text)
        self.assertIn("neighbor_continuation", text)
        self.assertNotIn("<tool_call>", text)
        self.assertNotIn("<think>", text)
        self.assertNotIn("<|im_start|>", text)
        self.assertNotIn("other_session_fact", res_iso["summary_text"])

        # Global query (include_global=True) includes sess-b
        res_glob = engine.query_memory_shelves("sess-a", "alpha_secret beta_token", top_k=4, include_global=True)
        self.assertTrue(res_glob["ok"])
        sessions_found = {m["session_id"] for m in res_glob["matches"]}
        self.assertEqual(sessions_found, {"sess-a", "sess-b"})
        self.assertIn("other_session_fact", res_glob["summary_text"])

    def test_external_shelf_bank_include_global_mask_and_search_isolation(self):
        bank = ExternalShelfBank(
            max_shelves=32, d_key=64, chunk_size=64, key_quant="none", token_dtype="int32"
        )

        # Global shelf (""), sess_A shelf, and sess_B shelf with identical tokens so search ranking
        # depends solely on session_id + include_global filtering.
        shared_toks = torch.arange(5000, 5064, dtype=torch.long).unsqueeze(0)
        shared_key = compute_chunk_landmarks(shared_toks, vocab_size=32000, d_key=64)

        s_global = bank.add_shelves(shared_key, shared_toks, session_id="", chunk_group_id=0)
        s_a = bank.add_shelves(shared_key, shared_toks, session_id="sess_A", chunk_group_id=1)
        s_b = bank.add_shelves(shared_key, shared_toks, session_id="sess_B", chunk_group_id=2)

        # get_session_mask checks
        self.assertEqual(
            bank.get_session_mask("sess_A", include_global=False).tolist(),
            [False, True, False],
        )
        self.assertEqual(
            bank.get_session_mask("sess_A", include_global=True).tolist(),
            [True, True, False],
        )

        # search checks
        q = shared_key.unsqueeze(1)  # [1, 1, 64]
        _, idx_iso, _ = bank.search(
            q, top_k=4, gpu_chunk_transfer=False, session_id="sess_A", include_global=False
        )
        found_iso = [int(i) for i in idx_iso[0, 0].tolist()]
        self.assertEqual(found_iso, [s_a])

        _, idx_glob, _ = bank.search(
            q, top_k=4, gpu_chunk_transfer=False, session_id="sess_A", include_global=True
        )
        found_glob = set(int(i) for i in idx_glob[0, 0].tolist())
        self.assertEqual(found_glob, {s_global, s_a})
        self.assertNotIn(s_b, found_glob)

    def test_empty_state_prepare_kv_global_shelf_injection_text_fallback_order(self):
        engine = _make_orchestration_engine(chunk_size=64, kv_recall_band=256)
        ctx_ptr = engine.llm.ctx

        # Round-trip tokenize/detokenize so _select_recall_shelves and _split_stable_and_ephemeral
        # operate on real token IDs without collapsing them.
        def _tok(text_bytes: bytes, add_bos: bool = False, special: bool = False):
            if text_bytes == b"<|im_end|>":
                return [_MockLlama.IM_END_ID]
            if text_bytes in (b"<|im_start|>user", b"<|im_start|>assistant"):
                return []
            txt = text_bytes.decode("utf-8", errors="ignore")
            out = [int(w[1:]) for w in txt.split() if w.startswith("t") and w[1:].isdigit()]
            return out

        def _detok(toks):
            if 8800 in toks:
                parts = []
                for t in toks:
                    if int(t) == 8800:
                        parts.append("[Ephemeral Turn Context]")
                    else:
                        parts.append(f"t{int(t)}")
                return " ".join(parts).encode("utf-8")
            return " ".join(f"t{int(t)}" for t in toks).encode("utf-8")

        engine.llm.tokenize = _tok
        engine.llm.detokenize = _detok

        # Populate ExternalShelfBank with a global shelf ("") matching stable_history,
        # and no KVShelfStore blob (forcing text-prefill fallback). Also add a shelf
        # in "other_sess" with identical tokens to verify it is NOT injected.
        global_toks = torch.arange(5000, 5064, dtype=torch.long).unsqueeze(0)
        global_key = compute_chunk_landmarks(global_toks, vocab_size=32000, d_key=64)
        sid_global = engine.shelf_bank.add_shelves(global_key, global_toks, session_id="", chunk_group_id=0)
        sid_other = engine.shelf_bank.add_shelves(global_key, global_toks, session_id="other_sess", chunk_group_id=1)

        pinned_sys = [100] * 128
        pinned_sys[32] = _MockLlama.IM_END_ID
        pinned_sys[127] = _MockLlama.IM_END_ID
        stable_history = list(range(5000, 5064))
        ephemeral_tail = [8800, 8801, 8802]
        full_toks = pinned_sys + stable_history + ephemeral_tail

        # Arm A (default): recall_on_short=False on short prompt (len < max_keep=1024)
        # should NOT inject global shelves on an empty ActiveKVState.
        kv_state_default = ActiveKVState(session_id="fresh_sess_default")
        engine._prepare_kv_for_prompt(
            ctx_ptr,
            kv_state_default,
            full_toks,
            max_keep=1024,
            use_shelf_bank=True,
            include_global=True,
        )
        self.assertEqual(kv_state_default.recall_len, 0)
        self.assertEqual(kv_state_default.recall_shelf_ids, [])
        self.assertEqual(kv_state_default.last_text_fallbacks, 0)
        self.assertEqual(len(engine.kv_lib.decode_calls), 2)
        self.assertEqual(engine.kv_lib.decode_calls[0][0], pinned_sys + stable_history)
        self.assertEqual(engine.kv_lib.decode_calls[0][1], 0)
        self.assertEqual(engine.kv_lib.decode_calls[1][0], ephemeral_tail)
        self.assertEqual(engine.kv_lib.decode_calls[1][1], len(pinned_sys) + len(stable_history))

        # Arm B: use_shelf_bank=True, include_global=True, recall_on_short=True on empty ActiveKVState
        engine.kv_lib.decode_calls.clear()
        kv_state = ActiveKVState(session_id="fresh_sess")
        engine._prepare_kv_for_prompt(
            ctx_ptr,
            kv_state,
            full_toks,
            max_keep=1024,
            use_shelf_bank=True,
            include_global=True,
            recall_on_short=True,
        )

        self.assertGreater(kv_state.recall_len, 0)
        self.assertEqual(kv_state.recall_len, 64)
        self.assertGreaterEqual(kv_state.last_text_fallbacks, 1)
        self.assertEqual(kv_state.last_kv_hits, 0)
        self.assertIn(sid_global, kv_state.recall_shelf_ids)
        self.assertNotIn(sid_other, kv_state.recall_shelf_ids)

        # Verify strict positional decode order: sys_and_hist -> recall_band -> ephemeral_tail
        self.assertEqual(len(engine.kv_lib.decode_calls), 3)
        call_sys_hist, call_recall, call_eph = engine.kv_lib.decode_calls
        self.assertEqual(call_sys_hist[0], pinned_sys + stable_history)
        self.assertEqual(call_sys_hist[1], 0)
        self.assertEqual(call_recall[0], list(range(5000, 5064)))
        self.assertEqual(call_recall[1], len(pinned_sys) + len(stable_history))
        self.assertEqual(call_eph[0], ephemeral_tail)
        self.assertEqual(call_eph[1], len(pinned_sys) + len(stable_history) + 64)

        # Control: use_shelf_bank=False on empty ActiveKVState
        engine.kv_lib.decode_calls.clear()
        kv_state_ctrl = ActiveKVState(session_id="fresh_sess_ctrl")
        engine._prepare_kv_for_prompt(
            ctx_ptr,
            kv_state_ctrl,
            full_toks,
            max_keep=1024,
            use_shelf_bank=False,
            include_global=True,
        )
        self.assertEqual(kv_state_ctrl.recall_len, 0)
        self.assertEqual(kv_state_ctrl.recall_shelf_ids, [])
        self.assertEqual(len(engine.kv_lib.decode_calls), 2)
        self.assertEqual(engine.kv_lib.decode_calls[0][1], 0)
        self.assertEqual(engine.kv_lib.decode_calls[1][1], len(pinned_sys) + len(stable_history))

    def test_find_sys_end_past_18k_tokens(self):
        engine = _make_orchestration_engine(chunk_size=64, kv_recall_band=256)
        tokens = [100] * 30000
        tokens[29000] = _MockLlama.IM_END_ID
        self.assertEqual(engine._find_sys_end(tokens, max_keep=122880), 29001)


class BlockKeyRoutingTests(unittest.TestCase):
    def test_external_shelf_bank_block_keys_int8_and_float16_and_8m_capacity(self):
        import numpy as np

        # 8M-token capacity metadata: max_shelves = 131072 * chunk_size = 64 -> 8,388,608 tokens
        # Use a lightweight bank with n_layer=2, n_head_kv=2, d_head_k=4 for fast unit testing
        for quant in ("int8", "float16"):
            bank = ExternalShelfBank(
                max_shelves=16,
                d_key=32,
                chunk_size=64,
                key_quant="int8",
                token_dtype="int32",
                n_layer=2,
                n_head_kv=2,
                d_head_k=4,
                block_key_quant=quant,
            )
            self.assertTrue(bank.has_block_keys)
            self.assertEqual(bank.block_key_quant, quant)
            if quant == "int8":
                self.assertEqual(bank.block_k_min.dtype, torch.int8)
                self.assertIsNotNone(bank.block_k_scales)
            else:
                self.assertEqual(bank.block_k_min.dtype, torch.float16)
                self.assertIsNone(bank.block_k_scales)

            # Write 2 shelves with distinct block keys
            t0 = torch.arange(100, 164, dtype=torch.long).unsqueeze(0)
            t1 = torch.arange(200, 264, dtype=torch.long).unsqueeze(0)
            l0 = compute_chunk_landmarks(t0, vocab_size=32000, d_key=32)
            l1 = compute_chunk_landmarks(t1, vocab_size=32000, d_key=32)
            s0 = bank.add_shelves(l0, t0, session_id="sess-1", chunk_group_id=0)
            s1 = bank.add_shelves(l1, t1, session_id="sess-2", chunk_group_id=1)

            k_min_0 = np.full((2, 2, 4), -0.5, dtype=np.float32)
            k_max_0 = np.full((2, 2, 4), 0.5, dtype=np.float32)
            k_rep_0 = np.zeros((2, 2, 4), dtype=np.float32)
            bank.write_block_keys(s0, k_min_0, k_max_0, k_rep_0, orig_p0=128)

            k_min_1 = np.full((2, 2, 4), 1.5, dtype=np.float32)
            k_max_1 = np.full((2, 2, 4), 2.5, dtype=np.float32)
            k_rep_1 = np.full((2, 2, 4), 2.0, dtype=np.float32)
            bank.write_block_keys(s1, k_min_1, k_max_1, k_rep_1, orig_p0=192)

            ptrs = bank.get_block_key_bank_ptrs()
            self.assertNotEqual(ptrs[0], 0)
            self.assertNotEqual(ptrs[1], 0)
            self.assertEqual(ptrs[5], 2)
            self.assertEqual(ptrs[6], quant == "int8")

            # Query with GQA n_head=4 (2x n_head_kv=2): shelf 1 should score higher than shelf 0
            q_gqa = torch.ones((2, 4, 4), dtype=torch.float32)
            top = bank.query_block_keys(q_gqa, top_k=2)
            self.assertEqual(len(top), 2)
            self.assertEqual(top[0][0], s1)
            self.assertGreater(top[0][1], top[1][1])

            # Session-filtered query returns only matching session
            top_s1 = bank.query_block_keys(q_gqa, top_k=2, session_id="sess-1")
            self.assertEqual([sid for sid, _ in top_s1], [s0])

        # Verify 8M-token capacity metadata calculation (131072 * 64 == 8388608)
        bank_8m_meta = ExternalShelfBank(max_shelves=131072, d_key=16, chunk_size=64, key_quant="int8")
        self.assertEqual(bank_8m_meta.max_shelves, 131072)
        self.assertEqual(bank_8m_meta.max_shelves * bank_8m_meta.chunk_size, 8388608)
        fp = bank_8m_meta.memory_footprint_bytes()
        self.assertIn("host_block_keys_bytes", fp)
        self.assertIn("host_total_bytes", fp)

    def test_kv_shelf_lib_block_routing_bindings_and_fallback(self):
        # 1. Graceful fallback when block-routing symbols are absent
        fake_lib = types.SimpleNamespace(
            llama_kv_shelf_get_size=MagicMock(),
            llama_kv_shelf_export_range=MagicMock(),
            llama_kv_shelf_import_range=MagicMock(),
            llama_kv_window_slide=MagicMock(),
            llama_memory_seq_rm=MagicMock(),
            llama_memory_seq_add=MagicMock(),
            llama_get_memory=MagicMock(),
            llama_decode=MagicMock(),
            llama_batch_init=MagicMock(),
            llama_batch_free=MagicMock(),
            llama_set_embeddings=MagicMock(),
        )
        kv_absent = KVShelfLib.__new__(KVShelfLib)
        kv_absent._lib = fake_lib
        kv_absent._has_kv_shelf = True
        kv_absent._has_block_routing = False
        kv_absent._block_router_pull_cb_ref = None
        self.assertFalse(kv_absent.has_block_routing)
        self.assertFalse(kv_absent.has_block_routing_api())
        with self.assertRaises(RuntimeError):
            kv_absent.configure_block_routing(ctypes.c_void_p(0x1))
        with self.assertRaises(RuntimeError):
            kv_absent.export_block_keys(ctypes.c_void_p(0x1), 0, 0, 64)
        with self.assertRaises(RuntimeError):
            kv_absent.set_block_router_bank(ctypes.c_void_p(0x1), 0, 0, 0, 1, 1, 1, 4, True)
        with self.assertRaises(RuntimeError):
            kv_absent.score_and_select_blocks(ctypes.c_void_p(0x1), [1.0, 0.0], 0, 1, 4)
        with self.assertRaises(RuntimeError):
            kv_absent.get_last_block_selection(ctypes.c_void_p(0x1), 4)

        # 2. Real DLL binding check if bin/llama.dll is present
        dll_path = os.path.join(_THIS_DIR, "bin", "llama.dll")
        if os.path.isfile(dll_path):
            kv_real = KVShelfLib(lib_path=dll_path)
            self.assertTrue(kv_real.has_block_routing)
            self.assertTrue(kv_real.has_block_routing_api())
            self.assertIsNotNone(kv_real._llama_kv_block_routing_configure)
            self.assertIsNotNone(kv_real._llama_kv_shelf_export_block_keys)
            self.assertIsNotNone(kv_real._llama_kv_block_router_set_bank)
            self.assertIsNotNone(kv_real._llama_kv_block_router_score_and_select)
            self.assertIsNotNone(kv_real._llama_kv_block_router_get_last_selection)

    def test_evict_middle_exports_block_keys_and_pull_cb_recalls_shelves(self):
        import numpy as np

        engine = _make_orchestration_engine(chunk_size=64, kv_recall_band=256)
        engine.kv_block_routing = True
        engine.kv_lib.has_block_routing = True
        engine.kv_lib.export_block_keys = lambda ctx, seq, p0, p1: (
            np.full((2, 2, 4), -0.25, dtype=np.float16),
            np.full((2, 2, 4), 0.75, dtype=np.float16),
            np.full((2, 2, 4), 0.25, dtype=np.float16),
            2,
            2,
            4,
        )
        engine.shelf_bank = ExternalShelfBank(
            max_shelves=32,
            d_key=64,
            chunk_size=64,
            key_quant="none",
            token_dtype="int32",
            n_layer=2,
            n_head_kv=2,
            d_head_k=4,
            block_key_quant="int8",
        )
        engine.kv_store = KVShelfStore(
            max_kv_ram_mb=16.0, compress=True, shelf_bank=engine.shelf_bank
        )

        kv_state = ActiveKVState(
            active_tokens=[100] * 128 + list(range(1000, 1256)),
            sys_end=128,
            session_id="sess-br",
        )
        engine._kv_states["sess-br"] = kv_state
        engine._active_kv_session_id = "sess-br"
        engine.llm._ctx = types.SimpleNamespace(ctx=engine.llm.ctx)
        reg_calls = []
        engine.kv_lib.set_block_router_bank = lambda **kw: (reg_calls.append(kw), True)[1]

        ok = engine._evict_middle_kv_chunk(
            engine.llm.ctx, kv_state, max_keep=512, use_shelf_bank=True
        )
        self.assertTrue(ok)
        self.assertEqual(engine.shelf_bank.num_shelves, 2)
        self.assertEqual(int(engine.shelf_bank.block_orig_p0[0]), 128)
        self.assertEqual(int(engine.shelf_bank.block_orig_p0[1]), 192)
        self.assertEqual(len(reg_calls), 1)
        self.assertEqual(reg_calls[0]["n_shelves"], 2)

        shelf_ids_arr = (ctypes.c_int32 * 1)(0)
        pulled = engine._on_block_router_pull(None, 0, shelf_ids_arr, 1, 320)
        self.assertTrue(pulled)
        self.assertEqual(kv_state.recall_shelf_ids, [0])
        self.assertEqual(kv_state.recall_len, 64)
        self.assertEqual(kv_state.kv_shelves_paged, 1)
        self.assertEqual(len(engine.kv_lib.import_calls), 1)
        self.assertEqual(engine.kv_lib.import_calls[0][1], 320)
        self.assertEqual(engine.kv_lib.import_calls[0][3], 320 - 128)


if __name__ == "__main__":
    unittest.main()
