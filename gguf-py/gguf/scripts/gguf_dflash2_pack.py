#!/usr/bin/env python3
"""Convert a Strata DFlash2 drafter pack (DF2P) to the llama.cpp DFlash2 GGUF layout, and back.

Strata (MIT, github.com/Niko1221/Strata and its forks) ships DFlash2 drafters as a runtime pack written by its
terminal/tools/dflash2_pack.py, e.g. dflash2-q4_0-sel4.pack for RadixArk/Qwen4-35B-A3B-Dflash2. The pack holds ggml
blocks (Q4_0 / Q8_0 rows in plain row order, f32 norms and conv kernels, bf16 or Q4_0 selector codebooks), so the
conversion copies every tensor's bytes unchanged: nothing is dequantized or requantized.

Pack format (little endian): b"DF2P", u32 version (1), u32 index_len, a text index padded with spaces so that the data
starts on a multiple of 4096, then the tensors, each at a 256-byte aligned offset from the end of the index. Index
lines: "cfg <key> <value>", "t <name> <dtype> <rows> <cols> <offset> <bytes>" (a matrix [out][in] is rows x cols, a
vector or a stack of rows has its leading dims folded into rows), "end".

The pack does not record everything the GGUF needs (causal attention, the sliding-window layers, the context length,
the rotary width), so the drafter's config.json (the HF checkpoint's, a few KB) is required; every value the pack
does record is checked against it. The tokenizer comes from a donor GGUF, the target model the drafter belongs to (its
first split is enough), as in gguf_dspark_to_dflash.py. The drafter has no token embeddings or output head: it borrows
the target's.

The GGUF matches what convert_hf_to_gguf.py writes for the same checkpoint (conversion/qwen.py, DFlashModel), plus:
  dflash.tap_block_input   true when the drafter reads the hyper-connection block input of the target layers (the
                           layer's attention input after its hc mix, the tap of the RadixArk Qwen4 DFlash2 and of
                           SGLang); --tap chooses, auto = true for a RadixArk Qwen4 pack
  dflash.pack_cfg          the pack's cfg lines, verbatim, so that --to-pack rebuilds the pack byte for byte

usage:
  gguf-dflash2-pack PACK CONFIG_JSON DONOR_GGUF OUT_GGUF [--tap auto|block-input|output]
  gguf-dflash2-pack --to-pack GGUF OUT_PACK
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import struct
import sys
from pathlib import Path

import numpy as np

if "NO_LOCAL_GGUF" not in os.environ and (Path(__file__).parent.parent.parent.parent / "gguf-py").exists():
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import gguf  # noqa: E402

logger = logging.getLogger("gguf_dflash2_pack")

PACK_MAGIC = b"DF2P"
PACK_VERSION = 1
ARCH = "dflash"

PACK_DTYPES = {
    "q4_0": gguf.GGMLQuantizationType.Q4_0,
    "q8_0": gguf.GGMLQuantizationType.Q8_0,
    "bf16": gguf.GGMLQuantizationType.BF16,
    "f32":  gguf.GGMLQuantizationType.F32,
}
GGUF_DTYPES = {v: k for k, v in PACK_DTYPES.items()}

# pack name -> GGUF name; {i} is the layer
TOP_NAMES = {
    "fc.weight":                                   "fc.weight",
    "hidden_norm.weight":                          "enc.output_norm.weight",
    "norm.weight":                                 "output_norm.weight",
    "candidate_selector.hidden_projection.weight": "selector_hidden.weight",
    "candidate_selector.predecessor_codebook":     "selector_predecessor.weight",
    "candidate_selector.successor_codebook":       "selector_successor.weight",
}
LAYER_NAMES = {
    "self_attn.q_proj.weight":                 "attn_q.weight",
    "self_attn.k_proj.weight":                 "attn_k.weight",
    "self_attn.v_proj.weight":                 "attn_v.weight",
    "self_attn.o_proj.weight":                 "attn_output.weight",
    "mlp.gate_proj.weight":                    "ffn_gate.weight",
    "mlp.up_proj.weight":                      "ffn_up.weight",
    "mlp.down_proj.weight":                    "ffn_down.weight",
    "attention_conv.kernel_projection.weight": "attn_conv_proj.weight",
    "mlp_conv.kernel_projection.weight":       "ffn_conv_proj.weight",
    "input_layernorm.weight":                  "attn_norm.weight",
    "post_attention_layernorm.weight":         "ffn_norm.weight",
    "self_attn.q_norm.weight":                 "attn_q_norm.weight",
    "self_attn.k_norm.weight":                 "attn_k_norm.weight",
    "attention_conv.base_kernel":              "attn_conv_base",
    "mlp_conv.base_kernel":                    "ffn_conv_base",
}


def pack_to_gguf_name(name: str) -> str:
    if name in TOP_NAMES:
        return TOP_NAMES[name]
    if name.startswith("layers."):
        rest = name[len("layers."):]
        layer, _, sub = rest.partition(".")
        if layer.isdigit() and sub in LAYER_NAMES:
            return f"blk.{int(layer)}.{LAYER_NAMES[sub]}"
    raise ValueError(f"pack tensor {name!r} has no GGUF name")


def gguf_to_pack_name(name: str) -> str:
    for k, v in TOP_NAMES.items():
        if v == name:
            return k
    if name.startswith("blk."):
        layer, _, sub = name[len("blk."):].partition(".")
        for k, v in LAYER_NAMES.items():
            if v == sub and layer.isdigit():
                return f"layers.{int(layer)}.{k}"
    raise ValueError(f"GGUF tensor {name!r} has no pack name")


class PackTensor:
    def __init__(self, name: str, dtype: str, rows: int, cols: int, offset: int, nbytes: int):
        self.name, self.dtype, self.rows, self.cols, self.offset, self.nbytes = name, dtype, rows, cols, offset, nbytes


class Pack:
    """A DF2P file: cfg (ordered (key, value) strings), tensors (in file order) and their bytes."""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        with open(self.path, "rb") as fh:
            if fh.read(4) != PACK_MAGIC:
                raise ValueError(f"{path}: not a DFlash2 pack (no DF2P magic)")
            version, n_index = struct.unpack("<II", fh.read(8))
            if version != PACK_VERSION:
                raise ValueError(f"{path}: pack version {version}, this tool reads version {PACK_VERSION}")
            index = fh.read(n_index).decode("utf-8")
        self.base = 12 + n_index
        self.cfg: list[tuple[str, str]] = []
        self.tensors: list[PackTensor] = []
        ended = False
        for line in index.split("\n"):
            line = line.strip()
            if not line:
                continue
            parts = line.split(" ")
            if parts[0] == "cfg" and len(parts) == 3:
                self.cfg.append((parts[1], parts[2]))
            elif parts[0] == "t" and len(parts) == 7:
                rows, cols, off, nb = (int(x) for x in parts[3:7])
                if parts[2] not in PACK_DTYPES:
                    raise ValueError(f"{path}: tensor {parts[1]} has the unknown dtype {parts[2]!r}")
                self.tensors.append(PackTensor(parts[1], parts[2], rows, cols, off, nb))
            elif parts[0] == "end":
                ended = True
                break
            else:
                raise ValueError(f"{path}: cannot read the index line {line!r}")
        if not ended:
            raise ValueError(f"{path}: the index has no 'end' line")
        size = self.path.stat().st_size
        for t in self.tensors:
            if t.nbytes != expected_nbytes(t.dtype, t.rows, t.cols):
                raise ValueError(f"{path}: {t.name}: {t.nbytes} bytes, {t.dtype} {t.rows} x {t.cols} takes {expected_nbytes(t.dtype, t.rows, t.cols)}")
            if self.base + t.offset + t.nbytes > size:
                raise ValueError(f"{path}: {t.name} is truncated")
        self._mm = np.memmap(self.path, dtype=np.uint8, mode="r")

    def cfg_dict(self) -> dict[str, str]:
        return dict(self.cfg)

    def data(self, t: PackTensor) -> np.ndarray:
        return self._mm[self.base + t.offset: self.base + t.offset + t.nbytes]


def expected_nbytes(dtype: str, rows: int, cols: int) -> int:
    qt = PACK_DTYPES[dtype]
    block, size = gguf.GGML_QUANT_SIZES[qt]
    if cols % block != 0:
        raise ValueError(f"{dtype} rows of {cols} values are not whole blocks of {block}")
    return rows * (cols // block) * size


def write_pack(path: str | os.PathLike, cfg: list[tuple[str, str]], tensors: list[tuple[str, str, int, int, bytes]]) -> int:
    """Write a DF2P pack exactly as Strata's dflash2_pack.py lays it out. tensors: (name, dtype, rows, cols, data)."""
    off = 0
    entries = []
    for name, dtype, rows, cols, data in tensors:
        off = (off + 255) & ~255
        entries.append((name, dtype, rows, cols, off, data))
        off += len(data)
    for k, v in cfg:
        if " " in k or " " in v or not v:
            raise ValueError(f"cfg {k!r} = {v!r}: keys and values are single words (Strata writes spaces as '_')")
    lines = [f"cfg {k} {v}" for k, v in cfg]
    for name, dtype, rows, cols, o, data in entries:
        lines.append(f"t {name} {dtype} {rows} {cols} {o} {len(data)}")
    lines.append("end")
    js = ("\n".join(lines) + "\n").encode()
    js += b" " * ((-(len(js) + 12)) % 4096)
    with open(path, "wb") as fh:
        fh.write(PACK_MAGIC + struct.pack("<II", PACK_VERSION, len(js)) + js)
        base = fh.tell()
        for name, dtype, rows, cols, o, data in entries:
            fh.seek(base + o)
            fh.write(data)
        fh.truncate(base + off)
    return base + off


def _cfg_int(cfg: dict[str, str], key: str) -> int:
    if key not in cfg:
        raise ValueError(f"the pack has no cfg {key}")
    return int(cfg[key])


def _check(what: str, pack_value, config_value) -> None:
    if isinstance(pack_value, float) or isinstance(config_value, float):
        ok = abs(float(pack_value) - float(config_value)) <= 1e-9 * max(1.0, abs(float(config_value)))
    else:
        ok = pack_value == config_value
    if not ok:
        raise ValueError(f"the pack and config.json disagree on {what}: {pack_value} vs {config_value}")


def _donor_fields(donor: gguf.GGUFReader) -> dict[str, gguf.ReaderField]:
    return {f.name: f for f in donor.fields.values()}


def _copy_field(writer: gguf.GGUFWriter, field: gguf.ReaderField) -> None:
    vtype = field.types[0]
    sub = field.types[-1] if vtype == gguf.GGUFValueType.ARRAY and len(field.types) > 1 else None
    writer.add_key_value(field.name, field.contents(), vtype, sub_type=sub)


def gguf_tensor_shape(pack_name: str, t: PackTensor, kernel: int) -> tuple[int, ...]:
    """The numpy (row-major) shape of a pack tensor in the GGUF: the HF checkpoint's shape."""
    if t.cols == 1:
        return (t.rows,)                       # a vector: the pack writes [n] as n x 1
    if pack_name.endswith("conv.base_kernel"):
        if t.rows != 2 * kernel:
            raise ValueError(f"{pack_name}: {t.rows} rows, expected 2 x conv kernel {kernel}")
        return (2, kernel, t.cols)             # the loader's {n_embd, kernel, 2}
    return (t.rows, t.cols)


def convert_pack_to_gguf(pack_path: str | os.PathLike, config_path: str | os.PathLike, donor_path: str | os.PathLike,
                         out_path: str | os.PathLike, tap: str = "auto") -> None:
    pack = Pack(pack_path)
    cfg = pack.cfg_dict()
    with open(config_path, encoding="utf-8") as fh:
        config = json.load(fh)
    dc = config.get("dflash_config", {})

    hidden    = _cfg_int(cfg, "hidden")
    layers    = _cfg_int(cfg, "layers")
    heads     = _cfg_int(cfg, "heads")
    kv_heads  = _cfg_int(cfg, "kv_heads")
    head_dim  = _cfg_int(cfg, "head_dim")
    inter     = _cfg_int(cfg, "inter")
    block     = _cfg_int(cfg, "block")
    conv_grp  = _cfg_int(cfg, "conv_group")
    conv_k    = _cfg_int(cfg, "conv_kernel")
    mask_tok  = _cfg_int(cfg, "mask_token")
    rank      = _cfg_int(cfg, "rank")
    top_k     = _cfg_int(cfg, "top_k")
    vocab     = _cfg_int(cfg, "vocab")
    taps      = [int(x) for x in cfg["taps"].split(",")]
    source    = cfg.get("source", "")

    # every value the pack records must be the config's
    _check("hidden_size", hidden, config["hidden_size"])
    _check("num_hidden_layers", layers, config["num_hidden_layers"])
    _check("num_attention_heads", heads, config["num_attention_heads"])
    _check("num_key_value_heads", kv_heads, config["num_key_value_heads"])
    _check("head_dim", head_dim, config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"])
    _check("intermediate_size", inter, config["intermediate_size"])
    _check("rms_norm_eps", float(cfg["eps"]), float(config["rms_norm_eps"]))
    rope = config.get("rope_parameters") or config.get("rope_scaling") or {}
    rope_theta = float(rope.get("rope_theta", config.get("rope_theta")))
    _check("rope_theta", float(cfg["rope_theta"]), rope_theta)
    _check("block_size", block, dc.get("block_size", config.get("block_size")))
    _check("conv_group_size", conv_grp, dc["conv_group_size"])
    _check("conv_kernel_size", conv_k, dc["conv_kernel_size"])
    _check("mask_token_id", mask_tok, dc["mask_token_id"])
    _check("selector_rank", rank, dc["selector_rank"])
    _check("selector_top_k", top_k, dc["selector_top_k"])
    _check("target_layer_ids", taps, dc["target_layer_ids"])
    _check("vocab_size", vocab, config["vocab_size"])
    if "window" in cfg and config.get("sliding_window") is not None:
        _check("sliding_window", _cfg_int(cfg, "window"), config["sliding_window"])
    if not config.get("rope_is_neox_style", True):
        # the HF converter permutes q/k rows for interleaved RoPE; not needed by any pack seen so far
        raise ValueError("config.json has rope_is_neox_style = false: the q/k rows would need permuting, not supported")
    if config.get("has_embed_tokens", False):
        raise ValueError("config.json has has_embed_tokens = true, but a pack carries no embeddings")
    # what convert_hf_to_gguf.py would also write but no pack seen so far needs: refused rather than dropped
    rope_type = rope.get("rope_type", rope.get("type", "default"))
    if rope_type not in (None, "default") or rope.get("use_fope"):
        raise ValueError(f"config.json has RoPE scaling ({rope_type!r}, fope {rope.get('use_fope')}), not supported by this converter")
    if dc.get("input_embedding_scale", config.get("input_embedding_scale")) is not None:
        raise ValueError("config.json has input_embedding_scale, not supported by this converter")
    if config.get("use_bidirectional_attention"):
        raise ValueError("config.json has use_bidirectional_attention, not supported by this converter")

    if tap == "auto":
        if not source:
            raise ValueError("the pack names no source: say which tap the drafter reads with --tap block-input|output")
        tap_block = source.startswith("RadixArk/Qwen4")
        logger.info(f"--tap auto: {'block-input' if tap_block else 'output'} for the pack source {source!r}")
    else:
        tap_block = tap == "block-input"

    donor = gguf.GGUFReader(donor_path)
    fields = _donor_fields(donor)
    tok_field = fields.get("tokenizer.ggml.tokens")
    if tok_field is None:
        raise ValueError(f"{donor_path}: the donor GGUF has no tokenizer")
    n_tokens = len(tok_field.data)
    if n_tokens != vocab:
        raise ValueError(f"the donor's tokenizer has {n_tokens} tokens, the drafter's vocabulary is {vocab}")
    target_arch = fields["general.architecture"].contents()
    mrope = f"{target_arch}.rope.dimension_sections" in fields

    writer = gguf.GGUFWriter(out_path, ARCH)

    writer.add_type(gguf.GGUFType.MODEL)
    writer.add_name(f"{source.split('/')[-1]}" if "/" in source else "DFlash2 drafter")
    if source.count("/") == 1 and " " not in source and "_" not in source:
        writer.add_source_url(f"https://huggingface.co/{source}")
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_Q4_0 if any(t.dtype == "q4_0" for t in pack.tensors) else gguf.LlamaFileType.MOSTLY_Q8_0)
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)

    # the model hparams, as conversion/qwen.py's DFlashModel (on top of Qwen3Model) writes them
    writer.add_block_count(layers)
    if config.get("max_position_embeddings") is not None:
        writer.add_context_length(int(config["max_position_embeddings"]))
    writer.add_embedding_length(hidden)
    writer.add_feed_forward_length(inter)
    writer.add_head_count(heads)
    writer.add_head_count_kv(kv_heads)
    writer.add_rope_freq_base(rope_theta)
    writer.add_layer_norm_rms_eps(float(config["rms_norm_eps"]))
    writer.add_key_length(head_dim)
    writer.add_value_length(head_dim)
    if (prf := rope.get("partial_rotary_factor", config.get("partial_rotary_factor"))) is not None:
        writer.add_rope_dimension_count(int(head_dim * float(prf)))
    if (value_scale := dc.get("attention_value_scale")) is not None:
        writer.add_attn_value_scale(float(value_scale))
    writer.add_block_size(block)
    writer.add_conv_kernel_size(conv_k)
    writer.add_conv_group_size(conv_grp)
    writer.add_selector_rank(rank)
    writer.add_selector_top_k(top_k)
    softcap_mode = dc.get("selector_softcap_mode", "before_correction")
    if softcap_mode not in ("before_correction", "after_correction"):
        raise ValueError(f"unknown selector_softcap_mode {softcap_mode!r}")
    if softcap_mode == "after_correction":
        writer.add_selector_softcap_after_correction(True)
    if (mult := dc.get("output_multiplier", config.get("output_multiplier"))) is not None:
        writer.add_logit_scale(float(mult))
    if (softcap := dc.get("final_logit_softcapping", config.get("final_logit_softcapping"))) is not None and float(softcap) > 0:
        writer.add_final_logit_softcapping(float(softcap))
    # the runtime taps a layer's input: target_layer_ids k (HF hidden_states[k + 1]) is the input of layer k + 1
    writer.add_target_layers([t + 1 for t in taps])
    use_swa = config.get("use_sliding_window", False) or dc.get("use_swa", False)
    window = dc.get("swa_window_size") or config.get("sliding_window")
    if use_swa and window:
        layer_types = config.get("layer_types") or []
        is_swa = [True] * layers if dc.get("use_swa", False) else [lt == "sliding_attention" for lt in layer_types]
        writer.add_sliding_window(int(window))
        writer.add_sliding_window_pattern(is_swa)
    causal = config.get("is_causal")
    if causal is None:
        causal = dc.get("causal")
    if causal is not None:
        writer.add_causal_attention(bool(causal))
    if mrope:
        # an M-RoPE target: the draft ropes on the temporal dim only
        writer.add_rope_dimension_sections([head_dim // 2, 0, 0, 0])
    writer.add_bool(f"{ARCH}.tap_block_input", tap_block)
    writer.add_array(f"{ARCH}.pack_cfg", [f"{k} {v}" for k, v in pack.cfg])
    writer.add_string(f"{ARCH}.pack_source", source)

    # the tokenizer of the target, then the drafter's mask token
    for name, field in fields.items():
        if name.startswith("tokenizer.") and name != "tokenizer.ggml.mask_token_id":
            _copy_field(writer, field)
    writer.add_mask_token_id(mask_tok)

    for t in pack.tensors:
        gname = pack_to_gguf_name(t.name)
        data = pack.data(t)
        qt = PACK_DTYPES[t.dtype]
        if t.dtype == "f32":
            arr = np.frombuffer(data.tobytes(), dtype=np.float32).reshape(gguf_tensor_shape(t.name, t, conv_k))
            writer.add_tensor(gname, arr)
        else:
            shape = gguf_tensor_shape(t.name, t, conv_k)
            if len(shape) != 2:
                raise ValueError(f"{t.name}: a {t.dtype} tensor must be a matrix")
            row_bytes = t.nbytes // t.rows
            writer.add_tensor(gname, np.frombuffer(data.tobytes(), dtype=np.uint8).reshape(t.rows, row_bytes), raw_dtype=qt)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    logger.info(f"wrote {out_path}: {len(pack.tensors)} tensors from {pack_path} (tap: {'block input' if tap_block else 'layer output'})")


def convert_gguf_to_pack(gguf_path: str | os.PathLike, out_path: str | os.PathLike) -> int:
    reader = gguf.GGUFReader(gguf_path)
    fields = _donor_fields(reader)
    f_cfg = fields.get(f"{ARCH}.pack_cfg")
    if f_cfg is None:
        raise ValueError(f"{gguf_path}: no {ARCH}.pack_cfg: the file was not converted from a pack")
    cfg = []
    for line in f_cfg.contents():
        k, _, v = line.partition(" ")
        cfg.append((k, v))
    kernel = int(dict(cfg)["conv_kernel"])
    tensors = []
    for t in reader.tensors:
        dtype = GGUF_DTYPES.get(gguf.GGMLQuantizationType(t.tensor_type))
        if dtype is None:
            raise ValueError(f"{t.name}: {t.tensor_type.name} has no pack dtype")
        ne = [int(x) for x in t.shape]          # ggml order: ne[0] first
        cols = ne[0]
        rows = int(np.prod(ne[1:])) if len(ne) > 1 else 1
        if len(ne) == 1:
            rows, cols = ne[0], 1                # a vector: n x 1, as the pack writes it
        if t.name.endswith("conv_base") and ne[1:] != [kernel, 2]:
            raise ValueError(f"{t.name}: shape {ne}, expected [n_embd, {kernel}, 2]")
        tensors.append((gguf_to_pack_name(t.name), dtype, rows, cols, bytes(t.data.tobytes())))
    return write_pack(out_path, cfg, tensors)


def main() -> None:
    parser = argparse.ArgumentParser(description="Strata DFlash2 pack <-> llama.cpp DFlash2 GGUF (tensor bytes unchanged)")
    parser.add_argument("--to-pack", action="store_true", help="convert a GGUF made by this tool back to the pack")
    parser.add_argument("--tap", choices=("auto", "block-input", "output"), default="auto",
                        help="what the drafter reads from the target layers (default auto: block-input for a RadixArk Qwen4 pack)")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    if args.to_pack:
        if len(args.paths) != 2:
            parser.error("--to-pack GGUF OUT_PACK")
        n = convert_gguf_to_pack(args.paths[0], args.paths[1])
        logger.info(f"wrote {args.paths[1]}: {n} bytes")
        return
    if len(args.paths) != 4:
        parser.error("PACK CONFIG_JSON DONOR_GGUF OUT_GGUF")
    convert_pack_to_gguf(*args.paths, tap=args.tap)


if __name__ == "__main__":
    main()
