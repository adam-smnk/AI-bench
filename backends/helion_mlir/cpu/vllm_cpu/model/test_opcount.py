"""opcount's scoring on a fake profile (no torch, no model): torch ops inside
one of our ops are fallbacks, the allowed ones are not.

    python3 test_opcount.py        (or pytest test_opcount.py)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hmd_vllm import opcount  # noqa: E402


class Ev:
    """A profiler event: its name, its parent on the CPU and its inputs' dtypes."""

    def __init__(self, name, parent=None, dtypes=()):
        self.name, self.cpu_parent = name, parent
        self.input_dtypes = list(dtypes)


def tree(spec, parent=None, out=None):
    """Events of ``spec``: ``(name, [children])`` pairs, or ``(name, [children],
    dtypes)``, depth first."""
    out = [] if out is None else out
    for name, children, *dtypes in spec:
        e = Ev(name, parent, *dtypes)
        out.append(e)
        tree(children, e, out)
    return out


def score(body, top=()):
    """One decode step: ``body`` inside our layer op, ``top`` beside it."""
    spec = [
        (
            "opcount|step|0",
            [("hmd::decoder_layer", body), *top, ("hmd::linear", [])],
        )
    ]
    return opcount._count(tree(spec), [("decode", 1, 1)])["decode"]


def test_vllm_eager_code_inside_ours_is_a_fallback():
    # What Gemma4RotaryEmbedding.forward_native runs, inside our layer op.
    r = score(
        [
            ("aten::index_select", []),
            ("aten::mul", []),
            ("aten::cat", [("aten::copy_", [])]),
            ("aten::neg", []),
        ]
    )
    layer = r["families"]["layer"]
    assert layer["ours"] == 1
    assert layer["fallback"] == 4  # cat's own copy_ isn't counted again
    assert set(layer["fallback_ops"]) == {
        "hmd::decoder_layer>aten::index_select",
        "hmd::decoder_layer>aten::mul",
        "hmd::decoder_layer>aten::cat",
        "hmd::decoder_layer>aten::neg",
    }
    assert r["all_ours"] is False


def test_family_ops_inside_ours_count_once_in_their_family():
    r = score([("aten::einsum", [("aten::bmm", [("aten::empty", [])])])])
    assert r["families"]["linear"]["fallback"] == 1
    assert r["families"]["linear"]["fallback_ops"] == {
        "hmd::decoder_layer>aten::einsum": 1
    }
    assert r["families"]["layer"]["fallback"] == 0
    assert r["all_ours"] is False


def test_allowed_ops_inside_ours_are_not_fallbacks():
    r = score(
        [
            ("aten::empty", []),
            ("aten::view", []),
            ("aten::to", []),  # to its own dtype: nothing runs
            ("aten::contiguous", [("aten::clone", [("aten::copy_", [])])]),
            ("aten::copy_", []),
            ("aten::zeros", [("aten::zero_", [("aten::fill_", [])])]),
            ("hmd::linear", [("aten::empty", [])]),  # ours inside ours
        ]
    )
    assert r["families"]["layer"] == {"ours": 1, "fallback": 0, "fallback_ops": {}}
    assert r["families"]["linear"]["ours"] == 1  # only the one beside the layer
    assert r["all_ours"] is True


def test_a_cast_inside_ours_is_a_fallback():
    r = score([("aten::to", [("aten::_to_copy", [("aten::copy_", [])])])])
    assert r["families"]["layer"]["fallback_ops"] == {
        "hmd::decoder_layer>aten::_to_copy": 1
    }


def test_our_profiler_ranges_are_transparent():
    # stats.OpScope's range (HMD_VLLM_PROFILE=1) is ours; what runs in it counts.
    r = score([("hmd_scope::layer", [("aten::empty", []), ("aten::mul", [])])])
    assert r["families"]["layer"]["fallback_ops"] == {"hmd::decoder_layer>aten::mul": 1}


def test_planner_inside_ours_is_not_counted():
    r = score(
        [
            (
                "opcount|wrapper|_step_arrays",
                [
                    ("aten::arange", []),
                    ("aten::repeat_interleave", []),
                    ("aten::cat", []),
                ],
            )
        ]
    )
    assert r["families"]["layer"]["fallback"] == 0
    assert r["all_ours"] is True


def test_other_ops_outside_ours_stay_other():
    r = score([], top=[("aten::index_select", []), ("aten::argmax", [])])
    assert r["other"] == {"aten::argmax": 1, "aten::index_select": 1}
    assert r["all_ours"] is True


def test_zeroing_inside_ours_counts_unless_zeros_runs_it():
    r = score(
        [
            ("aten::zeros", [("aten::zero_", [("aten::fill_", [])])]),
            ("aten::zero_", [("aten::fill_", [])]),
            ("aten::fill_", []),
        ]
    )
    assert r["families"]["layer"]["fallback_ops"] == {
        "hmd::decoder_layer>aten::zero_": 1,
        "hmd::decoder_layer>aten::fill_": 1,
    }
    assert r["all_ours"] is False


def test_a_copy_that_casts_inside_ours_is_a_fallback():
    same = ("c10::BFloat16", "c10::BFloat16", "")
    r = score([("aten::copy_", [], same)])
    assert r["all_ours"] is True
    r = score([("aten::copy_", [], ("float", "c10::BFloat16", ""))])
    assert r["families"]["layer"]["fallback_ops"] == {
        "hmd::decoder_layer>aten::copy_": 1
    }


def test_the_mlps_staging_pads_with_zeros_a_loose_zero_counts():
    staged = [("aten::copy_", []), ("aten::zero_", [("aten::fill_", [])])]
    r = score([("opcount|wrapper|_staged", staged)])
    assert r["all_ours"] is True
    r = score([("opcount|wrapper|_staged", staged), ("aten::zero_", [])])
    assert r["families"]["layer"]["fallback_ops"] == {
        "hmd::decoder_layer>aten::zero_": 1
    }


def test_compute_outside_ours_is_a_fallback():
    r = score([], top=[("aten::tanh", []), ("aten::_to_copy", [])])
    assert r["families"]["unmapped"]["fallback_ops"] == {"aten::tanh": 1}
    assert r["other"] == {"aten::_to_copy": 1}
    assert r["all_ours"] is False


def test_a_softcap_in_the_logits_processor_is_an_lm_head_fallback():
    # vLLM's LogitsProcessor.forward with Gemma 4's final logit softcap.
    softcap = [
        ("hmd::linear", []),
        ("aten::div", []),
        ("aten::tanh", []),
        ("aten::mul", []),
        ("aten::_to_copy", []),
    ]
    r = score([], top=[("opcount|scope|lm_head", softcap)])
    assert r["families"]["lm_head"]["fallback_ops"] == {
        "aten::div": 1,
        "aten::tanh": 1,
        "aten::mul": 1,
    }
    assert r["other"] == {"aten::_to_copy": 1}
    assert "lm_head 3/step" in opcount.verdict({"op_counts": {"c": {"decode": r}}})


def test_vllm_and_region_ops():
    # A vLLM C++ op and an Inductor kernel inside a region of ours.
    spec = [
        (
            "opcount|step|0",
            [
                (
                    "opcount|ours|attn",
                    [
                        ("_C::onednn_mm", []),
                        ("opcount|inductor|cast:cpp_fused__to_copy_0", []),
                    ],
                )
            ],
        )
    ]
    r = opcount._count(tree(spec), [("decode", 1, 1)])["decode"]
    assert r["families"]["linear"]["fallback_ops"] == {"attn>_C::onednn_mm": 1}
    assert r["families"]["attn"]["fallback_ops"] == {
        "attn>cpp_fused__to_copy [cast]": 1
    }


def test_moe_ops_count_in_their_families():
    # Our router's top-k and experts beside the layer op (the per-op path).
    r = score([], top=[("hmd::moe_topk", []), ("hmd::moe_experts", [])])
    assert r["families"]["moe_router"]["ours"] == 1
    assert r["families"]["moe"]["ours"] == 1
    assert r["all_ours"] is True
    # vLLM's experts and its routing in torch ops are fallbacks of those families.
    r = score(
        [],
        top=[
            ("_C::cpu_fused_moe", []),
            ("aten::softmax", []),
            ("aten::topk", []),
            ("_C::weight_packed_linear", []),
        ],
    )
    assert r["families"]["moe"]["fallback_ops"] == {"_C::cpu_fused_moe": 1}
    assert r["families"]["moe_router"]["fallback_ops"] == {
        "aten::softmax": 1,
        "aten::topk": 1,
    }
    assert r["families"]["linear"]["fallback_ops"] == {"_C::weight_packed_linear": 1}
    assert r["all_ours"] is False


def test_the_gemma4_moe_layer_op_is_a_layer_of_ours():
    spec = [("opcount|step|0", [("hmd::gemma4_moe_layer", [("aten::empty", [])])])]
    r = opcount._count(tree(spec), [("decode", 1, 1)])["decode"]
    assert r["families"]["layer"] == {"ours": 1, "fallback": 0, "fallback_ops": {}}
    assert r["all_ours"] is True


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} passed")
