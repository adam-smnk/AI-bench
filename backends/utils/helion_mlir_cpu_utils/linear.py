"""Linear helpers with optional deployment-style weight prepacking, and
:class:`PrepackedLinear`, the bf16 linear handle of vLLM's ``onednn_mm``."""

from __future__ import annotations

from collections import OrderedDict
import math
import os
import sys
import threading
from typing import TYPE_CHECKING
from typing import Callable
from typing import NamedTuple
import warnings

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from .kernels import l2_bytes
from .kernels import omp_threads
from .matmul import _HALF_TILE_ROWS
from .matmul import _MIN_SHARED_ROWS
from .matmul import BLOCK_M
from .matmul import _prepacked_tile_m
from .matmul import _round_up
from .matmul import even_panel
from .matmul import identity_epilogue
from .matmul import matmul
from .matmul import matmul_prepacked_b
from .matmul import pack_b_blocked_t
from .matmul import pack_b_vnni_t
from .matmul import pad_2d
from .matmul import paired_panel_rows
from .matmul import prepacked_b_call
from .matmul import prepacked_rows_kernel
from .matmul import shared_k_pairs
from .matmul import shared_panel_rows
from .matmul import shared_rows_from
from .matmul import stage_rows_kernel
from .matmul import vnni_panel
from .matmul import whole_row_tiles
from .vllm_prepared import PRIME_ROWS
from .vllm_prepared import REFUSED
from .vllm_prepared import Entry
from .vllm_prepared import Prepared
from .vllm_prepared import as_dense
from .vllm_prepared import constant
from .vllm_prepared import require

if TYPE_CHECKING:
    from torch import Tensor
    from torch import nn

CACHE_PREPACKED_WEIGHTS_ENV = "HELION_MLIR_CACHE_PREPACKED_WEIGHTS"


def cache_prepacked_weights() -> bool:
    """Whether constant weights are packed once and reused (the default);
    ``HELION_MLIR_CACHE_PREPACKED_WEIGHTS=0`` packs them on every call."""
    value = os.environ.get(CACHE_PREPACKED_WEIGHTS_ENV)
    return value is None or value.strip().lower() not in ("0", "false", "no")


class _StorageRef(StorageWeakRef):
    """A weak reference to a storage: it doesn't keep the data, only the address that
    identifies the storage from being given to another one."""

    __slots__ = ()

    def __deepcopy__(self, memo: dict) -> _StorageRef:
        return self

    def __reduce__(self) -> tuple:
        return type(None), ()


def _storage_refs(*parameters: Tensor | None) -> tuple[_StorageRef, ...]:
    """What a cache holds next to the :func:`_parameter_key` of ``parameters``: it
    tells them from later ones while these live. Warns, once per layer, if their key
    can't be reused."""
    unseen = [p for p in parameters if p is not None and p.is_inference()]
    if unseen and not any(getattr(p, "_warned_repacking", False) for p in unseen):
        for p in unseen:
            p._warned_repacking = True
        if cache_prepacked_weights():
            warnings.warn(
                "The weights of a layer are packed on every call: its parameters were "
                "created or converted under torch.inference_mode(), where changes of "
                "them can't be tracked. Create and convert the model outside of it; "
                "calls inside keep the packed weights.",
                stacklevel=3,
            )
    return tuple(_StorageRef(p.untyped_storage()) for p in parameters if p is not None)


class LinearCache(NamedTuple):
    key: tuple
    packed_weight: Tensor
    bias: Tensor | None
    out_features: int
    call: tuple | None = None
    """``(epilogue, OMP_NUM_THREADS, prepacked_b_call(...))`` of the last call."""
    sources: tuple[_StorageRef, ...] = ()


class AffineLinearCache(NamedTuple):
    key: tuple
    packed_weight: Tensor
    bias: Tensor | None
    post_scale: Tensor
    post_bias: Tensor | None
    out_features: int
    call: tuple | None = None
    """``(epilogue, OMP_NUM_THREADS, prepacked_b_call(...))`` of the last call."""
    sources: tuple[_StorageRef, ...] = ()


# Not equal to its copy, nor to one unpickled elsewhere: addresses mean nothing there.
_HERE = object()


def _parameter_key(parameter: Tensor | None) -> object:
    """Changes with the parameter's storage, also when a replacement gets the freed
    data's address, with its view of it (a square weight may be transposed) and with
    in-place ops. The cache holds :func:`_storage_refs`. The key of an inference tensor
    equals no other: its in-place ops can't be seen."""
    if parameter is None:
        return None
    if parameter.is_inference():
        return object()
    return (
        _HERE,
        parameter.untyped_storage()._cdata,
        parameter.data_ptr(),
        parameter._version,
        parameter.shape,
        parameter.stride(),
        parameter.dtype,
    )


def _combine_biases(biases: tuple[Tensor, ...], x: Tensor) -> Tensor | None:
    if not biases:
        return None
    bias = biases[0].to(dtype=x.dtype, device=x.device)
    for extra_bias in biases[1:]:
        bias = bias + extra_bias.to(dtype=x.dtype, device=x.device)
    return bias


def _pack_weight(weight: Tensor, rows: int, panel: int | None = None) -> Tensor:
    """``[N, K]`` weight packed for :func:`matmul_prepacked_b` of ``rows`` rows:
    AMX's VNNI panels for bf16 (``panel`` columns wide, else
    :func:`vnni_panel`'s choice; an odd K gets a zero column), else 32x32
    blocks."""
    if weight.dtype == torch.bfloat16:
        n, k = map(int, weight.shape)
        if k % 2:
            # A zero K column: the activation gets one too (copied per call
            # by the prepared call), so AMX takes whole K pairs.
            weight = pad_2d(weight.contiguous(), n, k + 1)
            k += 1
        if panel is None:
            panel = vnni_panel(rows, n, k)
        return pack_b_vnni_t(weight, panel)
    return pack_b_blocked_t(weight)


def _whole_row_tiles(
    x: Tensor, layer: nn.Linear, whole_rows: bool, panel: int | None
) -> tuple[int, int] | None:
    """:func:`~.matmul.whole_row_tiles` of a bf16 layer if ``whole_rows``."""
    if not whole_rows or x.dtype != torch.bfloat16 or layer.in_features % 2:
        return None
    return whole_row_tiles(int(x.shape[0]), int(layer.out_features), panel)


def linear(
    x: Tensor,
    layer: nn.Linear,
    epilogue: Callable[[Tensor], Tensor] = identity_epilogue,
    cache: LinearCache | None = None,
    biases: tuple[Tensor, ...] | None = None,
    panel: int | None = None,
    whole_rows: bool = False,
) -> tuple[Tensor, LinearCache | None]:
    """Run a linear layer, by default with its constant weight packed once and
    reused until the source parameters, input dtype, or device change;
    ``HELION_MLIR_CACHE_PREPACKED_WEIGHTS=0`` packs it on every call.
    ``panel`` overrides the columns of a bf16 weight's VNNI panels, which set
    the output tile's width (a multiple of 32; default :func:`vnni_panel`).

    The cache, and the prepared call in it, is keyed by the parameters' storages
    and ``_version``: new parameters, in-place ops and ``load_state_dict`` are
    seen, but a change through ``.data`` (``p.data.mul_(2)``) changes
    neither, so the packed weight goes stale; pass ``cache=None`` after one.
    Parameters created or converted under ``torch.inference_mode()`` are packed on
    every call, with a warning; calls under it don't matter.

    ``whole_rows``: each thread computes whole rows of the output where
    :func:`~.matmul.whole_row_tiles` allows it (bf16, cached weights), so each
    row of ``x`` is read by one core; for an ``x`` rewritten by a later kernel.
    It sets the tile's rows, and its columns unless ``panel`` does. The panel
    stays as packed if ``OMP_NUM_THREADS`` changes later; tiles it cannot
    serve within the accumulator limit take the default rows.
    """
    if biases is None:
        bias = layer.bias  # (a module attribute lookup: once per call)
        source_biases = () if bias is None else (bias,)
    else:
        source_biases = biases
    if not cache_prepacked_weights():
        weight = layer.weight.to(dtype=x.dtype, device=x.device)
        return (
            matmul(
                x,
                weight,
                trans_b=True,
                bias=_combine_biases(source_biases, x),
                epilogue=epilogue,
            ),
            None,
        )

    key = (
        _parameter_key(layer.weight),
        tuple(map(_parameter_key, source_biases)),
        x.dtype,
        x.device,
        x.shape[0],
        panel,
        whole_rows,
    )
    if cache is None or cache.key != key:
        weight = layer.weight.detach().to(dtype=x.dtype, device=x.device)
        bias = _combine_biases(source_biases, x)
        tiles = _whole_row_tiles(x, layer, whole_rows, panel)
        cache = LinearCache(
            key,
            _pack_weight(weight, int(x.shape[0]), tiles[1] if tiles else panel),
            bias,
            int(layer.out_features),
            sources=_storage_refs(layer.weight, *source_biases),
        )
    # The call's host work (views, tile choice, kernel lookup) is done once:
    # per call it costs about as much as a small layer's kernel.
    threads = os.environ.get("OMP_NUM_THREADS")
    prepared = cache.call
    if prepared is None or prepared[0] is not epilogue or prepared[1] != threads:
        tiles = _whole_row_tiles(
            x, layer, whole_rows, int(cache.packed_weight.shape[2])
        )
        call = prepacked_b_call(
            x,
            cache.packed_weight,
            cache.out_features,
            cache.bias,
            epilogue,
            tile_m=tiles and tiles[0],
        )
        cache = cache._replace(call=(epilogue, threads, call))
    else:
        call = prepared[2]
    return call(x), cache


def linear_affine(
    x: Tensor,
    layer: nn.Linear,
    post_scale: Tensor,
    post_bias: Tensor | None = None,
    epilogue: Callable[[Tensor], Tensor] = identity_epilogue,
    cache: AffineLinearCache | None = None,
) -> tuple[Tensor, AffineLinearCache | None]:
    """Run ``epilogue((linear(x)) * post_scale + post_bias)``; ``post_scale`` and
    ``post_bias`` are ``[1]`` or ``[out_features]``. Cached like :func:`linear`
    (changes through ``.data`` are not seen either)."""
    use_cache = cache_prepacked_weights()
    if x.dtype == torch.bfloat16 and not use_cache:
        bias = None if layer.bias is None else layer.bias.to(dtype=x.dtype)
        result = matmul(
            x,
            layer.weight.to(dtype=x.dtype, device=x.device),
            trans_b=True,
            bias=bias,
            epilogue=epilogue,
            scale=post_scale,
            shift=post_bias,
        )
        return result, None
    key = (
        _parameter_key(layer.weight),
        _parameter_key(layer.bias),
        _parameter_key(post_scale),
        _parameter_key(post_bias),
        x.dtype,
        x.device,
        x.shape[0],
    )
    if not use_cache or cache is None or cache.key != key:
        weight = layer.weight.detach().to(dtype=x.dtype, device=x.device)
        bias = (
            None
            if layer.bias is None
            else layer.bias.detach().to(dtype=x.dtype, device=x.device)
        )
        cache = AffineLinearCache(
            key,
            _pack_weight(weight, int(x.shape[0])),
            bias,
            post_scale.detach().to(dtype=x.dtype, device=x.device),
            None
            if post_bias is None
            else post_bias.detach().to(dtype=x.dtype, device=x.device),
            int(layer.out_features),
            sources=_storage_refs(layer.weight, layer.bias, post_scale, post_bias),
        )

    if not use_cache:
        result = matmul_prepacked_b(
            x,
            cache.packed_weight,
            cache.out_features,
            cache.bias,
            epilogue,
            cache.post_scale,
            cache.post_bias,
        )
        return result, None
    # The call's host work is done once, as in linear().
    threads = os.environ.get("OMP_NUM_THREADS")
    prepared = cache.call
    if prepared is None or prepared[0] is not epilogue or prepared[1] != threads:
        call = prepacked_b_call(
            x,
            cache.packed_weight,
            cache.out_features,
            cache.bias,
            epilogue,
            cache.post_scale,
            cache.post_bias,
        )
        cache = cache._replace(call=(epilogue, threads, call))
    else:
        call = prepared[2]
    return call(x), cache


def row_bucket(rows: int) -> int:
    """The top row count of ``rows``' bucket in :class:`PrepackedLinear`:
    2 to 31 rows (fewer than two AMX tile registers of rows) a bucket each,
    run as one tile of exactly their rows, as the static prepared call runs
    them (a partial tile of a runtime row count is computed whole, as a
    slower version of the tile); one row in the bucket of one tile register
    of rows (``_HALF_TILE_ROWS``: a single row is a rank-reduced product kept
    off AMX); from 32 rows the next power of 2. A bucket's panel is chosen
    for its top row count, its tiles' rows for :func:`tile_rows`; tiles that
    agree share one compile."""
    if 1 < rows < 2 * _HALF_TILE_ROWS:
        return rows
    return max(_HALF_TILE_ROWS, 1 << (rows - 1).bit_length())


# Steps per octave of row counts at which a bucket above _MIN_SHARED_ROWS rows
# chooses its tiles' rows (:func:`tile_rows`).
_TILE_ROW_STEPS = 8


def tile_rows(rows: int) -> int:
    """The row count whose tiles a call of ``rows`` rows runs: its bucket's top
    (:func:`row_bucket`) up to ``_MIN_SHARED_ROWS``, above it ``rows`` rounded
    up to an eighth of the bucket's octave (e.g. 513 to 640 rows: 640). The
    bucket's top sets the panel (the packed weight); these rows set the
    tile's rows, so a call just above a power of 2 doesn't run tiles of twice
    its rows: tiles sized for the top leave the busiest thread the same rows
    as at the top (514 rows on 256-row tiles: 3 rounds of 256 rows, against 3
    of 160 for 640). Fewer rows keep the top's tiles: their tiles of whole
    rows stream each panel once, and tiles sized for fewer rows split them."""
    top = row_bucket(rows)
    if rows <= _MIN_SHARED_ROWS:
        return top
    step = top // _TILE_ROW_STEPS
    return -(-rows // step) * step


class _Tiles(NamedTuple):
    """A bucket's tile config: the packed weight of its panel width and the
    runtime-rows kernel of its tiles."""

    key: tuple
    packed: Tensor
    kernel: object
    consts: tuple
    panels: int
    panel: int
    tile_m: int


# Bytes of x up to which the calling thread copies it into a staging buffer;
# larger x take the stage kernel: below a page the kernel's parallel region
# costs more than the copy, above it the GEMM's threads read a stage that one
# core wrote.
_THREAD_STAGE_BYTES = 4 << 10


class _SharedRows(NamedTuple):
    """The key of the tiles for ``rows`` rows (whole register tiles) that two
    threads share; other tiles have their :func:`tile_rows` as key."""

    rows: int


def _panel_of(n: int, k_even: int, top: int) -> int:
    """:meth:`PrepackedLinear._panel_of` of a ``[n, k_even]`` weight."""
    return even_panel(n) or vnni_panel(top, n, k_even)


def _row_tiles(
    n: int, k_even: int, tiles_key: int | _SharedRows
) -> tuple[int, int, int | None]:
    """The panel, the tile's rows and, for tiles of two panels, the K pairs per
    chunk of :class:`PrepackedLinear`'s calls whose tiles key is ``tiles_key``
    for a ``[n, k_even]`` weight. Tiles of two panels that two threads share
    where :func:`~.matmul.shared_panel_rows` has them, tiles of two panels of
    a thread's own where :func:`~.matmul.paired_panel_rows` has them, else one
    panel."""
    shares = isinstance(tiles_key, _SharedRows)
    rows = tiles_key.rows if shares else tiles_key
    top = row_bucket(rows)
    panel = _panel_of(n, k_even, top)
    panels = -(-n // panel)
    tile_m = (
        top
        if top < 2 * _HALF_TILE_ROWS
        else _prepacked_tile_m(tile_rows(rows), panels, panel)
    )
    if shares and (tiles_of_two := shared_panel_rows(rows, k_even, panel)):
        return panel, *tiles_of_two
    if not shares and (paired := paired_panel_rows(rows, n, k_even, panel)):
        return panel, paired, shared_k_pairs(k_even, panel)
    return panel, tile_m, None


class _HeldInputs:
    """The memory of the last large inputs of :class:`PrepackedLinear`, kept from
    reuse for a while.

    Many threads read each row of ``x``, and the caches keep track of those
    readers: whoever writes that memory next waits for all of them to give the
    lines up, for the next kernel's output several times the cost of the write
    itself. Allocators hand out the memory freed last, so without this the
    next large output lands there. Once other data has pushed the lines out of
    the caches, writing them costs the same as any memory.

    Only storages are kept (no autograd graph), the last ones up to
    ``max_bytes`` together (default :func:`_held_bytes`): more would leave the
    last level cache to memory nobody reads. What is lost on one write grows
    with its bytes, the cost of keeping it does not, so inputs below
    ``min_bytes`` are left alone: the few rows of a decode step."""

    def __init__(self, min_bytes: int, max_bytes: int | None = None) -> None:
        self.min_bytes, self.max_bytes = min_bytes, max_bytes
        # By StorageImpl address (theirs while held): the storage and its size then.
        self._held: OrderedDict[int, tuple[torch.UntypedStorage, int]] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def hold(self, x: Tensor) -> None:
        storage = x.untyped_storage()
        size = storage.nbytes()
        if self.max_bytes is None:  # at the first call: the threads are set by then
            self.max_bytes = _held_bytes()
        if not self.min_bytes <= size <= self.max_bytes:
            return
        dropped = []  # freed after the lock
        with self._lock:
            key = storage._cdata
            if key in self._held:
                self._held.move_to_end(key)
                return
            self._held[key] = (storage, size)
            self._bytes += size
            while self._bytes > self.max_bytes:
                _, (oldest, freed) = self._held.popitem(last=False)
                self._bytes -= freed
                dropped.append(oldest)

    def clear(self) -> None:
        """Gives all of them back."""
        with self._lock:
            held, self._held = self._held, OrderedDict()
            self._bytes = 0
        held.clear()  # freed after the lock


def _held_bytes() -> int:
    """What the held inputs may take together: as much as the L2 caches of the
    kernels' threads.

    That it is the L2 caches is inferred, from one machine (64 threads with 2
    MiB each): this limit and twice it did the same, half of it did less."""
    return l2_bytes() * omp_threads()


_HELD_INPUTS = _HeldInputs(min_bytes=1 << 20)


def drop_held_inputs() -> None:
    """Frees the inputs that :class:`PrepackedLinear` keeps from reuse."""
    _HELD_INPUTS.clear()


def _checked_softcap(softcap: float | None) -> float | None:
    if softcap is not None:
        softcap = float(softcap)
        require(
            math.isfinite(softcap) and softcap > 0,
            "PrepackedLinear",
            f"softcap must be finite and above 0, got {softcap}",
        )
    return softcap


class PrepackedLinear:
    """A constant ``[N, K]`` weight packed for AMX, called as ``h(x, bias=None)``
    for ``x @ weight.T + bias``: the form of vLLM's ``create_onednn_mm`` handle
    and ``onednn_mm`` op, with the bias given per call.

    The weight is packed at construction, as vLLM packs it at creation: later
    changes of the caller's tensor are not seen, and every path uses the same
    values (a weight of another dtype is converted to bf16 for bf16 ``x``). A
    bf16 weight is kept only packed, as vLLM keeps it: a panel width that no
    pack has yet is repacked from an existing one (the same values), and
    :meth:`unpacked_weight` unpacks a copy.

    ``x`` is ``[M, K]`` with the weight's K. bf16 ``x`` of any M runs one
    compile per tile config with M a runtime size, as a prepared native call
    (without native calls, the same kernel through Helion); a strided ``x`` is
    copied first. The tiles are chosen at the thread count of their first call
    (whether two threads share rows, at the construction's):
    one panel width for every M that the threads share evenly
    (:func:`~.matmul.even_panel`), or where N has too few columns for that the
    static rule's (:func:`~.matmul.vnni_panel`) at the top row count of M's
    bucket (:func:`row_bucket`); the tile's rows
    (:func:`~.matmul._prepacked_tile_m`) at :func:`tile_rows` of M (above 256
    rows up to eight per bucket). From :func:`~.matmul.shared_rows_from` rows
    two threads share the rows of two panels
    (:func:`~.matmul.shared_panel_rows`), on the same pack. Other dtypes take
    :func:`matmul` with the weight converted per call. An odd K is copied per
    call into a buffer with a zero K column (the weight is packed with one). No
    rows: an empty ``[0, N]`` result.

    ``bias`` is ``None`` or ``[N]`` of ``x``'s dtype (a broadcast ``[1]`` or
    another dtype is refused); its current values are used. Where N is whole
    panels, the first contiguous bias a bucket's tiles see is read in place
    by a prepared call of its own, which keeps a reference to it; that path
    is taken when the same tensor object comes again with the same storage
    (after ``bias.data = t`` or ``set_`` the bias takes the copy below).
    Other biases (a ragged N, another tensor, a strided one) are copied per
    call into a zero-padded buffer of a second prepared call. Calls that
    share a buffer (the bias buffer, an odd K's staging buffer) are
    serialized per prepared call; first calls of a bucket hold a handle-wide
    lock while they pack, later calls take no handle-wide lock.

    Memory: one packed copy, or with too few columns for an even share one per
    panel width the buckets choose (and the construction's pack until a
    bucket's width replaces it unused), a copy of a weight of another dtype than
    bf16, per tile config up to three prepared calls (no bias, a bias in place, a
    copied bias), and for an odd K a staging buffer per prepared call of up to
    twice the largest M. All handles together also keep the memory of their last
    large inputs from reuse (:class:`_HeldInputs`). The result is ``[M, N]``,
    fresh per call (a view of ``[M, N_pad]`` for a ragged N).

    ``softcap`` (a final logit softcap, as vLLM applies after an LM head;
    ``None``: none) caps the result as ``softcap * tanh(r / softcap)``: on bf16 ``x`` in the
    GEMM's f32 result before its one rounding, on other dtypes by
    :func:`~.vllm_sampling_ops.softcap` after the GEMM. :meth:`with_softcap`
    makes a capped handle of an existing one on the same packs."""

    def __init__(self, weight: Tensor, softcap: float | None = None) -> None:
        require(
            weight.dim() == 2,
            "PrepackedLinear",
            f"weight must be [N, K], got {tuple(weight.shape)}",
        )
        self.softcap = _checked_softcap(softcap)
        self.n, self.k = map(int, weight.shape)
        self.k_even = self.k + self.k % 2
        # A weight of another dtype is kept for x of its dtype; bf16 only packed.
        self._source: Tensor | None = None
        with torch.inference_mode(False):
            if weight.dtype != torch.bfloat16:
                self._source = weight.detach().clone()
            # The decode buckets' width: few-row calls come first and always.
            panel = self._panel_of(_HALF_TILE_ROWS)
            self._packed: dict[int, Tensor] = {
                panel: _pack_weight(weight.detach().to(torch.bfloat16), 1, panel)
            }
        self._tiles: dict[int | _SharedRows, _Tiles] = {}  # by tile_rows() or shared
        self._calls = Prepared()  # by (tiles key, bias mode)
        self._direct: dict[tuple, tuple] = {}  # tiles key -> (bias, data_ptr, entry)
        self._plain: dict[int | _SharedRows, Entry] = {}  # as _tiles: without bias
        self._dense = (self.k, 1)  # x's strides that the prepared calls take
        # Rows from which two threads share two panels, each half of the rows.
        width = even_panel(self.n)
        self._shared_from = (
            shared_rows_from(self.n, self.k_even, width, omp_threads())
            if width
            else sys.maxsize
        )
        self._lock = threading.Lock()

    def with_softcap(self, softcap: float) -> PrepackedLinear:
        """A handle of this weight whose results are capped by ``softcap``
        (see the class), on this handle's packs: nothing is packed again, and
        its tiles and prepared calls are its own."""
        capped = object.__new__(PrepackedLinear)
        with self._lock:
            capped.__dict__.update(self.__dict__)
            capped._packed = dict(self._packed)
        capped.softcap = _checked_softcap(softcap)
        capped._tiles = {}
        capped._calls = Prepared()
        capped._direct = {}
        capped._plain = {}
        capped._lock = threading.Lock()
        return capped

    def _panel_of(self, top: int) -> int:
        """The panel width of the bucket of up to ``top`` rows: one for every
        bucket, unless N has too few columns for the threads."""
        return _panel_of(self.n, self.k_even, top)

    def _tiles_of(self, tiles_key: int | _SharedRows) -> _Tiles:
        """The tiles of calls whose :func:`tile_rows` are ``tiles_key``: the panel
        of their bucket's top, the tile's rows of those rows. For
        :class:`_SharedRows` tiles of two panels that two threads share, where
        those split the rows evenly; for plain row counts tiles of two panels
        of a thread's own, where :func:`~.matmul.paired_panel_rows` has them
        (:func:`_row_tiles`)."""
        with self._lock:
            tiles = self._tiles.get(tiles_key)
            if tiles is None:
                shares = isinstance(tiles_key, _SharedRows)
                top = row_bucket(tiles_key.rows if shares else tiles_key)
                panel, tile_m, shared = _row_tiles(self.n, self.k_even, tiles_key)
                panels = -(-self.n // panel)
                kernel, consts = prepacked_rows_kernel(
                    panel, self.k_even, tile_m, shared, self.softcap or 0.0
                )
                packed = self._packed.get(panel)
                if packed is None:
                    packed = _pack_weight(self._unpacked(), top, panel)
                    # The construction's pack goes if no tiles took it.
                    used = {t.panel for t in self._tiles.values()}
                    self._packed = {p: t for p, t in self._packed.items() if p in used}
                    self._packed[panel] = packed
                key = (panel, tile_m, shared, *(c.value for c in consts))
                tiles = self._tiles[tiles_key] = _Tiles(
                    key, packed, kernel, consts, panels, panel, tile_m
                )
            return tiles

    def _unpacked(self) -> Tensor:
        """The bf16 ``[N, K]`` weight from a pack (a new tensor)."""
        packed = next(iter(self._packed.values()))
        panels, pairs, panel, vnni = map(int, packed.shape)
        rows = packed.permute(0, 2, 1, 3).reshape(panels * panel, pairs * vnni)
        return rows[: self.n, : self.k].contiguous()

    def unpacked_weight(self) -> Tensor:
        """The ``[N, K]`` weight as constructed: for bf16 a new tensor unpacked
        from a pack per call (no attribute holds it: a copy kept or made on
        access would undo the memory saved)."""
        if self._source is not None:
            return self._source
        with self._lock:
            return self._unpacked()

    def _entry(self, tiles: _Tiles, mode: str, bias: Tensor | None = None) -> Entry:
        """The prepared call of ``tiles`` for a bias ``mode``: ``none`` (zeros),
        ``direct`` (``bias`` read in place) or ``copy`` (the entry's buffer,
        ``entry.consts[0]``)."""
        key = (tiles.key, mode)
        entry = self._calls.get(key)
        if entry is not None:
            return entry
        n_pad = tiles.panels * tiles.panel
        if mode == "none":
            vector = constant(
                ("linear-zero-bias", n_pad),
                lambda: torch.zeros(n_pad, dtype=torch.bfloat16),
            )
        elif mode == "copy":
            # Written per call in and out of inference mode.
            with torch.inference_mode(False):
                vector = torch.zeros(n_pad, dtype=torch.bfloat16)
        else:
            vector = bias
        k = self.k_even

        # The staging buffer (see _run). Zeros: column K of an odd K stays the
        # zero column the packed weight has.
        def make(rows: int) -> tuple[Tensor, ...]:
            return (torch.zeros(rows, k, dtype=torch.bfloat16),)

        with torch.inference_mode(False):
            prime = torch.zeros(PRIME_ROWS, k // 2, 2, dtype=torch.bfloat16)
        return self._calls.prepare(
            key,
            tiles.kernel,
            (prime,),
            (tiles.packed, vector.view(tiles.panels, tiles.panel), *tiles.consts),
            views=[(-1, k)],
            result_shape=(-1, n_pad),
            make=make,
            shared=mode == "copy",
            consts=(vector,),
        )

    def _direct_entry(self, tiles: _Tiles, bias: Tensor) -> Entry | None:
        """The in-place call for ``bias`` if no other bias took it first."""
        with self._lock:
            direct = self._direct.get(tiles.key)
            if direct is None:
                entry = self._entry(tiles, "direct", bias)
                direct = self._direct[tiles.key] = (bias, bias.data_ptr(), entry)
        return direct[2] if direct[0] is bias else None

    def _stage(self, x: Tensor, stage: Tensor) -> None:
        """``x`` copied into the first K columns of ``stage`` (of x's rows): by
        this thread for an even K (contiguous rows: one copy) or up to
        ``_THREAD_STAGE_BYTES``, else by a kernel of parallel tiles, as the
        GEMM after it reads them (one thread's strided copy leaves the stage
        in that core's cache); as the static prepared call stages."""
        if self.k % 2 == 0 or x.numel() * 2 <= _THREAD_STAGE_BYTES:
            stage[:, : self.k].copy_(x)
            return
        entry = self._calls.get(("stage",))
        if entry is None:
            with torch.inference_mode(False):
                prime = (
                    torch.zeros(PRIME_ROWS, self.k, dtype=torch.bfloat16),
                    torch.zeros(PRIME_ROWS, self.k_even, dtype=torch.bfloat16),
                )
            entry = self._calls.prepare(("stage",), stage_rows_kernel, prime)
        entry.run(x, stage)

    def _staged_rows(self, m: int) -> int:
        """Rows a call of ``m`` rows runs on staged (copied into the entry's
        buffer: an odd K, whose buffer has the zero K column), or 0 for x
        read in place."""
        return m if self.k % 2 else 0

    def _run(self, entry: Entry, x: Tensor, staged: int) -> Tensor:
        """The entry's call of dense bf16 ``x`` on ``staged`` rows of its
        buffer (0: x in place; under ``entry.lock``)."""
        m = int(x.shape[0])
        if staged:
            (stage,) = entry.rows(staged)
            self._stage(x, entry.rows(m)[0])
            x = stage
        out = entry.call(x)
        if out is REFUSED:  # no native call: the same kernel through Helion
            rows = int(x.shape[0])
            out = entry.kernel(x.view(rows, self.k_even // 2, 2), *entry.bound)
            out = out.view(rows, -1)
        return out[:m] if staged > m else out

    def form(self, rows: int):
        """The :class:`~.vllm_prepared.Form` of bf16 calls of ``rows`` rows
        without a bias: args ``("x",)``, a new ``[rows, N]`` result. None
        before a call of these rows compiled it; a
        :class:`~.vllm_prepared.Never` where such a call takes another path
        (staged or held inputs, rows that two threads share, padded columns:
        the native call's result has the panels' columns)."""
        from .vllm_prepared import Form
        from .vllm_prepared import Never

        if self.k % 2:
            return Never("a staged odd K")
        if rows >= self._shared_from:
            return Never("rows that two threads share")
        if rows * self.k * 2 >= _HELD_INPUTS.min_bytes:
            return Never("held inputs")
        if rows <= 0:
            return None
        entry = self._plain.get(tile_rows(rows))
        if entry is None or not entry.native:
            return None
        tiles = self._tiles.get(tile_rows(rows))
        if tiles is None:
            return None
        if tiles.panels * tiles.panel != self.n:
            return Never("padded columns")
        return Form(("linear", rows, id(entry)), entry.call, ("x",), (), self)

    def form_rows(self) -> int:
        """The most rows :meth:`form` may give a form for: below the rows that
        two threads share and the inputs that are held."""
        held = -(-_HELD_INPUTS.min_bytes // (2 * self.k)) - 1
        return min(self._shared_from - 1, held)

    def __call__(self, x: Tensor, bias: Tensor | None = None) -> Tensor:
        # The messages only on a refusal: formatting them costs per call.
        if x.dim() != 2 or x.shape[1] != self.k:
            require(
                False,
                "PrepackedLinear",
                f"x must be [M, {self.k}] for a [{self.n}, {self.k}] weight, got {tuple(x.shape)}",
            )
        if bias is not None and (
            bias.shape != (self.n,) or bias.dtype != x.dtype or bias.device != x.device
        ):
            require(
                False,
                "PrepackedLinear",
                f"bias must be [{self.n}] of {x.dtype} on {x.device}, got "
                f"{tuple(bias.shape)} of {bias.dtype} on {bias.device}",
            )
        if x.dtype != torch.bfloat16:
            weight = self.unpacked_weight().to(dtype=x.dtype, device=x.device)
            out = matmul(x, weight, trans_b=True, bias=bias)
            if self.softcap is None or out.numel() == 0:
                return out
            from .vllm_sampling_ops import softcap

            return softcap(out, self.softcap)
        m = int(x.shape[0])
        if m == 0:
            return torch.empty(0, self.n, dtype=x.dtype, device=x.device)
        if x.stride() != self._dense:
            x = as_dense(x)
        if m * self.k * 2 >= _HELD_INPUTS.min_bytes:
            _HELD_INPUTS.hold(x)
        if m < self._shared_from:
            tiles_key = tile_rows(m)
        else:
            tiles_key = _SharedRows(_round_up(m, BLOCK_M))
        if bias is None:
            entry = self._plain.get(tiles_key)
            if entry is None:
                tiles = self._tiles.get(tiles_key) or self._tiles_of(tiles_key)
                entry = self._plain[tiles_key] = self._entry(tiles, "none")
            staged = self._staged_rows(m)
            if not staged:
                out = entry.call(x)
                if out is REFUSED:
                    out = self._run(entry, x, 0)
            else:
                with entry.lock:
                    out = self._run(entry, x, staged)
            return out if int(out.shape[1]) == self.n else out[:, : self.n]
        tiles = self._tiles.get(tiles_key) or self._tiles_of(tiles_key)
        direct = self._direct.get(tiles.key)
        entry = None
        if direct is not None:
            if bias is direct[0] and bias.data_ptr() == direct[1]:
                entry = direct[2]
        elif tiles.panels * tiles.panel == self.n and bias.is_contiguous():
            entry = self._direct_entry(tiles, bias)
        copy = entry is None
        if copy:
            entry = self._calls.get((tiles.key, "copy")) or self._entry(tiles, "copy")
        staged = self._staged_rows(m)
        if not staged and not copy:
            out = self._run(entry, x, 0)
        else:
            with entry.lock:
                if copy:
                    entry.consts[0][: self.n].copy_(bias)
                out = self._run(entry, x, staged)
        return out if int(out.shape[1]) == self.n else out[:, : self.n]
