"""gsm8k.py's refusals (no model)."""

import gsm8k


def test_the_rope_check_refuses_wrong_tables_and_none_checked():
    assert gsm8k.rope_refusal({"0:RotaryEmbedding[64, 8]": 0}, []) is None
    assert "is wrong" in gsm8k.rope_refusal({"0:RotaryEmbedding[64, 8]": 3}, [])
    # No table checked isn't a wrong table: its own refusal.
    why = gsm8k.rope_refusal({}, ["0:Scaled[64, 8]"])
    assert "no RoPE table checked" in why and "0:Scaled[64, 8]" in why
