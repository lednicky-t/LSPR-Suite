"""The decoded-plane cache (dataset/plane_cache.py): limited in planes and in bytes, never below its floor, a drop-in for the lru_cache it replaced."""

from __future__ import annotations

import unittest

import numpy as np

from lspr_imaging_app.dataset import io as dataset_io
from lspr_imaging_app.dataset.plane_cache import (
    BUDGET_CEILING_BYTES,
    BUDGET_FLOOR_BYTES,
    ENV_BUDGET_MB,
    PlaneCache,
    default_budget_bytes,
    mark_read_ahead_thread,
)

_MB = 1024 * 1024


class _Loader:
    def __init__(self, nbytes: int) -> None:
        self.nbytes = nbytes
        self.reads: list[str] = []

    def __call__(self, path: str) -> np.ndarray:
        self.reads.append(path)
        return np.broadcast_to(np.float32(0.0), (self.nbytes // 4,))  # the full size in nbytes, no memory


class PlaneCacheTests(unittest.TestCase):
    def test_a_hit_returns_the_same_array_without_a_read(self) -> None:
        load = _Loader(4 * _MB)
        cache = PlaneCache(load, budget_bytes=100 * _MB)
        first = cache("a")
        self.assertIs(cache("a"), first)
        self.assertEqual(load.reads, ["a"])
        info = cache.cache_info()
        self.assertEqual((info.hits, info.misses, info.currsize, info.nbytes), (1, 1, 1, 4 * _MB))

    def test_small_planes_are_limited_by_count_as_before(self) -> None:
        cache = PlaneCache(_Loader(1 * _MB), max_planes=5, min_planes=2, budget_bytes=10_000 * _MB)
        for i in range(8):
            cache(str(i))
        self.assertEqual(cache.cache_info().currsize, 5)

    def test_large_planes_are_limited_by_bytes_least_recently_used_first(self) -> None:
        load = _Loader(10 * _MB)
        cache = PlaneCache(load, max_planes=160, min_planes=2, budget_bytes=35 * _MB)
        for path in ("a", "b", "c"):
            cache(path)
        cache("a")  # used again: "b" is now the oldest
        cache("d")
        self.assertEqual(cache.cache_info().currsize, 3)
        self.assertLessEqual(cache.cache_info().nbytes, 35 * _MB)
        load.reads.clear()
        cache("a"), cache("c"), cache("d")
        self.assertEqual(load.reads, [], "the recently used planes stayed")
        cache("b")
        self.assertEqual(load.reads, ["b"], "the least recently used plane was the one dropped")

    def test_never_fewer_than_the_floor_even_over_budget(self) -> None:
        cache = PlaneCache(_Loader(100 * _MB), max_planes=160, min_planes=4, budget_bytes=50 * _MB)
        for i in range(10):
            cache(str(i))
        self.assertEqual(cache.cache_info().currsize, 4)

    def test_lowering_the_budget_drops_planes_at_once(self) -> None:
        cache = PlaneCache(_Loader(10 * _MB), min_planes=1, budget_bytes=100 * _MB)
        for i in range(6):
            cache(str(i))
        cache.set_budget_bytes(25 * _MB)
        self.assertEqual(cache.cache_info().currsize, 2)

    def test_clear_empties_and_resets_the_counts(self) -> None:
        cache = PlaneCache(_Loader(_MB), budget_bytes=100 * _MB)
        cache("a"), cache("a")
        cache.cache_clear()
        info = cache.cache_info()
        self.assertEqual((info.hits, info.misses, info.currsize, info.nbytes), (0, 0, 0, 0))

    def test_the_default_budget_is_asked_for_once_at_the_first_read(self) -> None:
        asked = []
        cache = PlaneCache(_Loader(_MB), ram_bytes=lambda: asked.append(1) or 16 * 1024 * _MB)
        self.assertEqual(asked, [])
        cache("a"), cache("b")
        self.assertEqual(asked, [1])
        self.assertEqual(cache.cache_info().budget_bytes, default_budget_bytes(16 * 1024 * _MB, environ={}))

    def test_an_unreadable_memory_size_falls_back_to_the_floor(self) -> None:
        def broken() -> int:
            raise OSError("no psutil")

        cache = PlaneCache(_Loader(_MB), ram_bytes=broken)
        cache("a")
        self.assertEqual(cache.cache_info().budget_bytes, BUDGET_FLOOR_BYTES)


class ReadAheadTests(unittest.TestCase):
    """Planes read by a read-ahead thread are guesses: dropped before planes that were used, but never so many that the read-ahead has no room."""

    def _read_ahead(self, cache: PlaneCache, *paths: str) -> None:
        mark_read_ahead_thread(True)
        try:
            for path in paths:
                cache(path)
        finally:
            mark_read_ahead_thread(False)

    def test_used_planes_outlive_unused_read_ahead(self) -> None:
        load = _Loader(_MB)
        cache = PlaneCache(load, max_planes=10, min_planes=1, budget_bytes=10_000 * _MB, probation_reserve=4)
        cache("shown")  # used: protected
        self._read_ahead(cache, *(f"guess{i}" for i in range(9)))  # fills the cache: 1 used + 9 guesses
        self._read_ahead(cache, "guess9")  # one over: a guess goes, not the used plane
        load.reads.clear()
        cache("shown")
        self.assertEqual(load.reads, [])
        cache("guess0")
        self.assertEqual(load.reads, ["guess0"], "the oldest guess was the one dropped")

    def test_the_reserve_keeps_room_for_read_ahead(self) -> None:
        cache = PlaneCache(_Loader(_MB), max_planes=10, min_planes=1, budget_bytes=10_000 * _MB, probation_reserve=4)
        for i in range(10):
            cache(f"shown{i}")  # all used: more than capacity - reserve = 6
        self._read_ahead(cache, "g0", "g1", "g2", "g3")
        info = cache.cache_info()
        self.assertEqual(info.currsize, 10)
        self.assertEqual(len(cache._protected), 6, "used planes may fill the cache less the reserve")  # noqa: SLF001
        self.assertIn("g3", cache._probation)  # noqa: SLF001

    def test_using_a_guess_makes_it_kept(self) -> None:
        cache = PlaneCache(_Loader(_MB), max_planes=10, min_planes=1, budget_bytes=10_000 * _MB, probation_reserve=4)
        self._read_ahead(cache, "g0")
        cache("g0")
        self.assertIn("g0", cache._protected)  # noqa: SLF001
        self.assertEqual(cache.cache_info().hits, 1)

    def test_a_cache_no_bigger_than_the_reserve_is_plain_least_recently_used(self) -> None:
        plain = PlaneCache(_Loader(_MB), max_planes=5, min_planes=1, budget_bytes=10_000 * _MB, read_ahead_first=False)
        split = PlaneCache(_Loader(_MB), max_planes=5, min_planes=1, budget_bytes=10_000 * _MB, probation_reserve=5)
        for cache in (plain, split):
            for step, path in enumerate("abcadefbgahb"):
                if step % 3 == 0:
                    self._read_ahead(cache, path)
                else:
                    cache(path)
        self.assertEqual(set(split._probation) | set(split._protected), set(plain._protected))  # noqa: SLF001

    def test_another_thread_is_not_a_read_ahead_thread(self) -> None:
        import threading

        cache = PlaneCache(_Loader(_MB), budget_bytes=100 * _MB)
        mark_read_ahead_thread(True)
        try:
            worker = threading.Thread(target=cache, args=("x",))
            worker.start()
            worker.join()
        finally:
            mark_read_ahead_thread(False)
        self.assertIn("x", cache._protected)  # noqa: SLF001


class DefaultBudgetTests(unittest.TestCase):
    def test_a_share_of_the_installed_memory_within_floor_and_ceiling(self) -> None:
        gib = 1024 * _MB
        self.assertEqual(default_budget_bytes(16 * gib, environ={}), int(0.10 * 16 * gib))
        self.assertEqual(default_budget_bytes(4 * gib, environ={}), BUDGET_FLOOR_BYTES)
        self.assertEqual(default_budget_bytes(256 * gib, environ={}), BUDGET_CEILING_BYTES)
        self.assertEqual(default_budget_bytes(0, environ={}), BUDGET_FLOOR_BYTES)

    def test_the_environment_overrides_and_bad_values_are_ignored(self) -> None:
        gib = 1024 * _MB
        self.assertEqual(default_budget_bytes(16 * gib, environ={ENV_BUDGET_MB: "500"}), 500 * _MB)
        self.assertEqual(default_budget_bytes(16 * gib, environ={ENV_BUDGET_MB: "0"}), 0)
        with self.assertLogs("lspr_imaging_app.dataset.plane_cache", level="WARNING"):
            self.assertEqual(default_budget_bytes(16 * gib, environ={ENV_BUDGET_MB: "lots"}), default_budget_bytes(16 * gib, environ={}))


class AppCacheTests(unittest.TestCase):
    def test_the_app_reader_uses_the_plane_cache(self) -> None:
        self.assertIsInstance(dataset_io._load_image_array_cached, PlaneCache)


if __name__ == "__main__":
    unittest.main()
