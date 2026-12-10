#!/usr/bin/env python3
"""gguf-py/gguf/scripts/gguf_dflash2_pack.py on a synthetic Strata DFlash2 pack (numpy only, no model files).

  - pack -> GGUF: every tensor's bytes unchanged under its llama.cpp name, the shapes the DFlash2 loader creates, the
    metadata of the HF converter (target layers + 1, M-RoPE sections, causal, sliding window, mask token, tokenizer of
    the donor) and the tap flag
  - GGUF -> pack gives the original pack byte for byte, and that pack converts to the same GGUF byte for byte
  - a config that disagrees with the pack, or a donor with another vocabulary, is refused
"""
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gguf-py"))

import gguf  # noqa: E402
from gguf.scripts import gguf_dflash2_pack as dp  # noqa: E402

HIDDEN, LAYERS, HEADS, KV_HEADS, HEAD_DIM, INTER = 64, 2, 2, 1, 32, 96
VOCAB, RANK, BLOCK, CONV_K, CONV_G, TOP_K, MASK = 96, 32, 4, 2, 16, 4, 95
TAPS = [1, 2]


def q_bytes(rng, dtype, rows, cols):
    return rng.integers(0, 256, size=dp.expected_nbytes(dtype, rows, cols), dtype=np.uint8).tobytes()


def f32_bytes(rng, n):
    return rng.standard_normal(n).astype(np.float32).tobytes()


def make_pack(path, source="RadixArk/Qwen4-test-Dflash2", selector="q4_0"):
    rng = np.random.default_rng(7)
    cfg = [("hidden", str(HIDDEN)), ("layers", str(LAYERS)), ("heads", str(HEADS)), ("kv_heads", str(KV_HEADS)),
           ("head_dim", str(HEAD_DIM)), ("inter", str(INTER)), ("window", "128"), ("rope_theta", "10000000"),
           ("eps", "1e-06"), ("block", str(BLOCK)), ("conv_group", str(CONV_G)), ("conv_kernel", str(CONV_K)),
           ("mask_token", str(MASK)), ("rank", str(RANK)), ("top_k", str(TOP_K)), ("taps", ",".join(map(str, TAPS))),
           ("vocab", str(VOCAB))] + ([("source", source)] if source is not None else [])
    t = []

    def mat(name, rows, cols, dtype="q4_0"):
        t.append((name, dtype, rows, cols, q_bytes(rng, dtype, rows, cols)))

    def vec(name, rows, cols=1):
        t.append((name, "f32", rows, cols, f32_bytes(rng, rows * cols)))

    proj = 2 * CONV_K * (HIDDEN // CONV_G)
    mat("fc.weight", HIDDEN, HIDDEN * len(TAPS))
    vec("hidden_norm.weight", HIDDEN)
    vec("norm.weight", HIDDEN)
    for il in range(LAYERS):
        p = f"layers.{il}."
        mat(p + "self_attn.q_proj.weight", HEADS * HEAD_DIM, HIDDEN)
        mat(p + "self_attn.k_proj.weight", KV_HEADS * HEAD_DIM, HIDDEN)
        mat(p + "self_attn.v_proj.weight", KV_HEADS * HEAD_DIM, HIDDEN, "q8_0")
        mat(p + "self_attn.o_proj.weight", HIDDEN, HEADS * HEAD_DIM)
        mat(p + "mlp.gate_proj.weight", INTER, HIDDEN)
        mat(p + "mlp.up_proj.weight", INTER, HIDDEN)
        mat(p + "mlp.down_proj.weight", HIDDEN, INTER)
        mat(p + "attention_conv.kernel_projection.weight", proj, HIDDEN)
        mat(p + "mlp_conv.kernel_projection.weight", proj, HIDDEN)
        vec(p + "input_layernorm.weight", HIDDEN)
        vec(p + "post_attention_layernorm.weight", HIDDEN)
        vec(p + "self_attn.q_norm.weight", HEAD_DIM)
        vec(p + "self_attn.k_norm.weight", HEAD_DIM)
        vec(p + "attention_conv.base_kernel", 2 * CONV_K, HIDDEN)
        vec(p + "mlp_conv.base_kernel", 2 * CONV_K, HIDDEN)
    mat("candidate_selector.hidden_projection.weight", RANK, HIDDEN)
    mat("candidate_selector.predecessor_codebook", VOCAB, RANK, selector)
    mat("candidate_selector.successor_codebook", VOCAB, RANK, selector)
    dp.write_pack(path, cfg, t)
    return {name: (dtype, rows, cols, data) for name, dtype, rows, cols, data in t}


def make_config(path, **over):
    cfg = {
        "hidden_size": HIDDEN, "num_hidden_layers": LAYERS, "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM, "intermediate_size": INTER, "vocab_size": VOCAB, "rms_norm_eps": 1e-6,
        "max_position_embeddings": 4096, "is_causal": True, "use_sliding_window": True, "sliding_window": 128,
        "layer_types": ["sliding_attention"] * LAYERS, "rope_is_neox_style": True,
        "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 1.0, "rope_type": "default"},
        "dflash_config": {"block_size": BLOCK, "target_layer_ids": TAPS, "mask_token_id": MASK, "conv_kernel_size": CONV_K,
                          "conv_group_size": CONV_G, "selector_rank": RANK, "selector_top_k": TOP_K, "output_multiplier": 1.0},
    }
    cfg.update(over)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh)


def make_donor(path, n_vocab=VOCAB):
    w = gguf.GGUFWriter(path, "qwen4exp")
    w.add_rope_dimension_sections([11, 11, 10, 0])
    w.add_tokenizer_model("gpt2")
    w.add_token_list([f"t{i}" for i in range(n_vocab)])
    w.add_token_types([1] * n_vocab)
    w.add_eos_token_id(3)
    w.add_tensor("token_embd.weight", np.zeros((n_vocab, 4), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class TestDFlash2Pack(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.pack, self.config, self.donor = d / "d.pack", d / "config.json", d / "donor.gguf"
        self.out, self.back, self.out2 = d / "d.gguf", d / "back.pack", d / "d2.gguf"
        self.tensors = make_pack(self.pack)
        make_config(self.config)
        make_donor(self.donor)

    def tearDown(self):
        self.tmp.cleanup()

    def test_pack_to_gguf(self):
        dp.convert_pack_to_gguf(self.pack, self.config, self.donor, self.out)
        r = gguf.GGUFReader(self.out)
        f = {k: v for k, v in r.fields.items()}
        self.assertEqual(f["general.architecture"].contents(), "dflash")
        self.assertEqual(f["dflash.target_layers"].contents(), [t + 1 for t in TAPS])
        self.assertEqual(f["dflash.rope.dimension_sections"].contents(), [HEAD_DIM // 2, 0, 0, 0])
        self.assertEqual(f["dflash.rope.dimension_count"].contents(), HEAD_DIM)
        self.assertTrue(f["dflash.attention.causal"].contents())
        self.assertEqual(f["dflash.attention.sliding_window"].contents(), 128)
        self.assertEqual(f["dflash.attention.sliding_window_pattern"].contents(), [True] * LAYERS)
        self.assertEqual(f["dflash.block_size"].contents(), BLOCK)
        self.assertEqual(f["dflash.selector_rank"].contents(), RANK)
        self.assertTrue(f["dflash.tap_block_input"].contents())
        self.assertEqual(f["tokenizer.ggml.mask_token_id"].contents(), MASK)
        self.assertEqual(f["tokenizer.ggml.tokens"].contents()[:3], ["t0", "t1", "t2"])
        self.assertEqual(f["tokenizer.ggml.eos_token_id"].contents(), 3)

        names = {t.name: t for t in r.tensors}
        self.assertEqual(len(names), len(self.tensors))
        for pname, (dtype, rows, cols, data) in self.tensors.items():
            t = names[dp.pack_to_gguf_name(pname)]
            self.assertEqual(dp.GGUF_DTYPES[gguf.GGMLQuantizationType(t.tensor_type)], dtype, pname)
            self.assertEqual(t.data.tobytes(), data, pname)
        # the shapes the loader creates (ggml order)
        self.assertEqual([int(x) for x in names["fc.weight"].shape], [HIDDEN * len(TAPS), HIDDEN])
        self.assertEqual([int(x) for x in names["blk.0.attn_conv_base"].shape], [HIDDEN, CONV_K, 2])
        self.assertEqual([int(x) for x in names["blk.1.attn_q.weight"].shape], [HIDDEN, HEADS * HEAD_DIM])
        self.assertEqual([int(x) for x in names["selector_predecessor.weight"].shape], [RANK, VOCAB])
        self.assertEqual([int(x) for x in names["enc.output_norm.weight"].shape], [HIDDEN])

    def test_round_trip(self):
        dp.convert_pack_to_gguf(self.pack, self.config, self.donor, self.out)
        dp.convert_gguf_to_pack(self.out, self.back)
        self.assertEqual(sha(self.back), sha(self.pack))
        dp.convert_pack_to_gguf(self.back, self.config, self.donor, self.out2)
        self.assertEqual(sha(self.out2), sha(self.out))

    def test_bf16_selector_and_output_tap(self):
        # Strata writes a cfg value's spaces as underscores
        self.tensors = make_pack(self.pack, source="incoai/test-DFlash2_a1", selector="bf16")
        dp.convert_pack_to_gguf(self.pack, self.config, self.donor, self.out)
        r = gguf.GGUFReader(self.out)
        self.assertFalse(r.fields["dflash.tap_block_input"].contents())
        sel = [t for t in r.tensors if t.name == "selector_successor.weight"][0]
        self.assertEqual(sel.tensor_type, gguf.GGMLQuantizationType.BF16)
        dp.convert_gguf_to_pack(self.out, self.back)
        self.assertEqual(sha(self.back), sha(self.pack))

    def test_refusals(self):
        make_config(self.config, hidden_size=HIDDEN * 2)
        with self.assertRaises(ValueError):
            dp.convert_pack_to_gguf(self.pack, self.config, self.donor, self.out)
        # what the HF converter would write but this one does not: refused, not dropped
        for over in ({"rope_parameters": {"rope_theta": 10000000, "rope_type": "yarn", "factor": 4.0}},
                     {"use_bidirectional_attention": True}, {"input_embedding_scale": 2.0}):
            make_config(self.config, **over)
            with self.assertRaises(ValueError, msg=str(over)):
                dp.convert_pack_to_gguf(self.pack, self.config, self.donor, self.out)
        make_config(self.config)
        # --tap auto needs a source to decide from; an explicit --tap does not
        make_pack(self.pack, source=None)
        with self.assertRaises(ValueError):
            dp.convert_pack_to_gguf(self.pack, self.config, self.donor, self.out)
        dp.convert_pack_to_gguf(self.pack, self.config, self.donor, self.out, tap="block-input")
        self.assertTrue(gguf.GGUFReader(self.out).fields["dflash.tap_block_input"].contents())
        self.tensors = make_pack(self.pack)
        make_donor(self.donor, n_vocab=VOCAB + 1)
        with self.assertRaises(ValueError):
            dp.convert_pack_to_gguf(self.pack, self.config, self.donor, self.out)
        with open(self.pack, "r+b") as fh:
            fh.write(b"XXXX")
        with self.assertRaises(ValueError):
            dp.Pack(self.pack)


if __name__ == "__main__":
    unittest.main()
