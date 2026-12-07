"""Linear helpers with optional deployment-style weight prepacking."""

from __future__ import annotations

import os
import threading
from typing import TYPE_CHECKING
from typing import Callable
from typing import NamedTuple
import warnings

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from .matmul import identity_epilogue
from .matmul import matmul
from .matmul import matmul_prepacked_b
from .matmul import pack_b_blocked_t
from .matmul import pack_b_vnni_t
from .matmul import pad_2d
from .matmul import prepacked_b_call
from .matmul import vnni_panel
from .matmul import whole_row_tiles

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


class _HandleCalls:
    """The prepared calls of one row count and bias/no-bias of a
    :class:`PrepackedLinear`, made when first needed: ``plain`` (without
    bias, or with the padded bias buffer), ``direct`` (a bias read in place).
    ``whole``: N is whole panels, so a bias can be read in place."""

    __slots__ = (
        "bias_view",
        "direct",
        "direct_bias",
        "direct_ptr",
        "lock",
        "packed",
        "plain",
        "whole",
    )

    def __init__(self, packed: Tensor, n: int) -> None:
        self.packed = packed
        self.whole = int(packed.shape[0]) * int(packed.shape[2]) == n
        self.plain = self.direct = self.direct_bias = self.direct_ptr = None
        self.bias_view = None
        self.lock = threading.Lock()


class PrepackedLinear:
    """A constant ``[N, K]`` weight packed for AMX, called as ``h(x, bias=None)``
    for ``x @ weight.T + bias``: the form of vLLM's ``create_onednn_mm`` handle
    and ``onednn_mm`` op, with the bias given per call.

    The weight is copied at construction, as vLLM packs it at creation: later
    changes of the caller's tensor are not seen, and every path (packed calls
    of any row count, the fallback) uses the same values. Memory: that copy,
    plus one packed copy per VNNI panel width the row counts choose
    (:func:`vnni_panel`), plus per row count and bias/no-bias up to two
    prepared calls (below), each staged one with an activation buffer of at
    most 256 KiB. Nothing is evicted: a handle is meant for a fixed set of
    row counts, as a model layer's batch sizes.

    ``x`` is ``[M, K]`` with the weight's K. bf16 runs the packed calls;
    other dtypes take :func:`matmul` with the weight converted per call.
    ``bias`` is ``None`` or ``[N]`` of ``x``'s dtype (a broadcast ``[1]`` or
    another dtype is refused); its current values are used. Where N is whole
    panels, the first contiguous bias a row count sees is read in place by a
    prepared call of its own, which keeps a reference to it; that path is
    taken when the same tensor object comes again with the same storage
    (in-place changes are seen; after ``bias.data = t`` or ``set_`` the bias
    takes the copy below). Other biases (a ragged N, another tensor, a
    strided one) are copied, per call, into a zero-padded buffer of a second
    prepared call, made when first needed. First calls of a row count hold a
    handle-wide lock while they pack and compile; later calls don't take it. The result is
    ``[M, N]``: a view of the first M rows and N columns of a padded result
    where rows are staged or N isn't a whole panel, keeping that result
    alive. Calls from several threads on one handle are serialized per
    prepared call."""

    def __init__(self, weight: Tensor) -> None:
        if weight.dim() != 2:
            raise ValueError(f"weight must be [N, K], got {tuple(weight.shape)}")
        with torch.inference_mode(False):
            self.weight = weight.detach().clone()
        self.n, self.k = map(int, weight.shape)
        self._packed: dict[int, Tensor] = {}
        self._calls: dict[tuple, _HandleCalls] = {}
        self._prepare_lock = threading.Lock()

    def _entry(self, x: Tensor, key: tuple) -> _HandleCalls:
        with self._prepare_lock:
            if (entry := self._calls.get(key)) is not None:
                return entry
            rows = int(x.shape[0])
            panel = vnni_panel(rows, self.n, self.k + self.k % 2)
            packed = self._packed.get(panel)
            if packed is None:
                packed = self._packed[panel] = _pack_weight(
                    self.weight.to(dtype=x.dtype, device=x.device), rows, panel
                )
            entry = self._calls[key] = _HandleCalls(packed, self.n)
            return entry

    def _plain(self, entry: _HandleCalls, x: Tensor, has_bias: bool) -> Callable:
        """The entry's call without bias, or with its padded bias buffer."""
        with self._prepare_lock:
            if entry.plain is None:
                n_pad = int(entry.packed.shape[0]) * int(entry.packed.shape[2])
                bias_buf = None
                if has_bias:
                    # A normal tensor: written per call in and out of
                    # inference mode. The prepared call reads it through a
                    # view (N is padded to whole panels here).
                    with torch.inference_mode(False):
                        bias_buf = torch.zeros(n_pad, dtype=x.dtype, device=x.device)
                        entry.bias_view = bias_buf[: self.n]
                entry.plain = prepacked_b_call(
                    x.contiguous(), entry.packed, n_pad, bias_buf
                )
            return entry.plain

    def _direct(self, entry: _HandleCalls, x: Tensor, bias: Tensor) -> Callable | None:
        """The entry's call reading ``bias`` (contiguous, N whole panels) in
        place, if no other bias took the in-place call first, else ``None``.
        Called only while ``entry.direct`` is unset: the steady calls never
        take the handle-wide lock, which first calls hold while they pack and
        compile."""
        with self._prepare_lock:
            if entry.direct is None:
                entry.direct = prepacked_b_call(
                    x.contiguous(), entry.packed, self.n, bias
                )
                entry.direct_ptr = bias.data_ptr()
                entry.direct_bias = bias
            return entry.direct if bias is entry.direct_bias else None

    def __call__(self, x: Tensor, bias: Tensor | None = None) -> Tensor:
        if x.dim() != 2 or int(x.shape[1]) != self.k:
            raise ValueError(
                f"x must be [M, {self.k}] for a [{self.n}, {self.k}] weight, "
                f"got {tuple(x.shape)}"
            )
        if bias is not None and (
            bias.shape != (self.n,) or bias.dtype != x.dtype or bias.device != x.device
        ):
            raise ValueError(
                f"bias must be [{self.n}] of {x.dtype} on {x.device}, got "
                f"{tuple(bias.shape)} of {bias.dtype} on {bias.device}"
            )
        if x.dtype != torch.bfloat16:
            weight = self.weight.to(dtype=x.dtype, device=x.device)
            return matmul(x, weight, trans_b=True, bias=bias)
        key = (int(x.shape[0]), x.dtype, x.device, bias is not None)
        entry = self._calls.get(key) or self._entry(x, key)
        if bias is None:
            out = (entry.plain or self._plain(entry, x, False))(x)
        elif bias is entry.direct_bias and bias.data_ptr() == entry.direct_ptr:
            out = entry.direct(x)
        elif (
            entry.direct is None
            and entry.whole
            and bias.is_contiguous()
            and (direct := self._direct(entry, x, bias)) is not None
        ):
            out = direct(x)
        else:
            call = entry.plain or self._plain(entry, x, True)
            with entry.lock:  # the bias buffer is shared by the entry's calls
                entry.bias_view.copy_(bias)
                out = call(x)
        return out if int(out.shape[1]) == self.n else out[:, : self.n]
