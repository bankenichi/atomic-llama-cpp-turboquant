import pytest
from utils import *
import base64
import os
import re
import requests
import tempfile

# A context with an image in it, filled to the end: the context shift that keeps the image, and the draft size near
# the end of the context. small-test is a Qwen3.5 based VLM with an MTP head: its memory is hybrid (recurrent + KV), so
# it cannot shift in place and every context shift is the transactional reprefill that replays the kept tokens and
# images; and it uses M-RoPE, where an image takes fewer positions than tokens (cache cells).

server: ServerProcess

N_CTX = 512


def get_image_part(name: str) -> dict:
    response = requests.get(f"https://huggingface.co/ggml-org-dev/small-test/resolve/main/test/{name}.png")
    response.raise_for_status()
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(response.content).decode("utf-8")}}


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.small_test()
    server.n_ctx = N_CTX
    server.n_slots = 1
    server.n_predict = -1
    yield
    server.stop()


SHIFT = re.compile(r"slot context shift, n_keep = (-?\d+), n_left = (\d+), n_discard = (\d+), mode = (\w+)")
MEDIA_REENCODED = re.compile(r"context shift reprefill: media chunk re-encoded at token (\d+) \((\d+) tokens\)")


def server_log() -> str:
    # read after server.stop(): the server's output to a file is only complete once it has exited
    with open(server.log_path, encoding="utf-8", errors="replace") as f:
        return f.read()


def image_request(n_predict: int, n_keep: int) -> dict:
    return {
        "max_tokens": n_predict,
        "n_keep": n_keep,
        "ignore_eos": True,
        "messages": [{"role": "user", "content": [
            get_image_part("hello_world"),
            {"type": "text", "text": "What is written in this image? Then count from 1 to 500."},
        ]}],
        "temperature": 0.0,
        "top_k": 1,
    }


# a reprefill re-encodes the kept image from the replayed tokens: the media batch finds a chunk by its address, and
# encoding the task's own chunk instead of the replayed one failed every such shift ("context shift reprefill failed")
@pytest.mark.parametrize("spec_type", [None, "draft-mtp", "draft-simple"])
def test_ctx_shift_reprefill_keeps_image(spec_type: str | None, monkeypatch):
    global server
    # info-level log in the server's log file: the reprefill's re-encoded media chunks are counted below
    monkeypatch.setenv("LLAMA_ARG_LOG_VERBOSITY", "3")
    server.enable_ctx_shift = True
    server.spec_type = spec_type
    if spec_type is not None:
        server.spec_draft_n_max = 4
    if spec_type == "draft-simple":
        # the model as its own draft model: a private draft context and position domain, rebuilt by the reprefill
        server.model_draft_hf_repo = server.model_hf_repo
    server.log_path = os.path.join(tempfile.gettempdir(), f"test-ctx-shift-vision-{spec_type or 'none'}-{os.getpid()}.log")
    server.start()
    n_predict = 2 * N_CTX
    res = server.make_request("POST", "/v1/chat/completions", data=image_request(n_predict, -1))
    assert res.status_code == 200, res.body
    timings = res.body["timings"]
    # the whole prompt (with the image) is kept and generation goes on past the end of the context
    assert timings["predicted_n"] == n_predict
    if spec_type is not None:
        assert timings["draft_n"] > 0
    server.stop()
    log = server_log()
    # a shift happened, and every shift rebuilt the context (hybrid memory: no in-place shift) keeping the whole
    # prompt: n_keep is the prompt's length in tokens, the image's tokens included
    shifts = SHIFT.findall(log)
    assert len(shifts) >= 1, "no context shift in the server log"
    assert all(mode == "reprefill" for _, _, _, mode in shifts), shifts
    assert all(int(n_keep) == timings["prompt_n"] for n_keep, _, _, _ in shifts), (shifts, timings["prompt_n"])
    # the image survived each shift: each reprefill re-encoded the kept image chunk into the rebuilt context (one chunk
    # per shift, inside the kept prompt), so the context holds the image's embeddings, not a hole where its chunk was
    media = MEDIA_REENCODED.findall(log)
    assert len(media) == len(shifts), f"{len(media)} media chunks re-encoded in {len(shifts)} shift(s)"
    assert all(int(at) + int(n) <= timings["prompt_n"] and int(n) > 1 for at, n in media), media
    os.remove(server.log_path)


# near the end of the context the draft must fit the free cache cells: one cell per token, and with M-RoPE the image's
# tokens outnumber its positions, so a limit taken from the next position let the verify batch overflow the cache
def test_draft_fits_free_cells_with_image():
    global server
    server.enable_ctx_shift = False
    server.spec_type = "draft-mtp"
    server.spec_draft_n_max = 4
    server.start()
    res = server.make_request("POST", "/v1/chat/completions", data=image_request(2 * N_CTX, 0))
    assert res.status_code == 200, res.body
    timings = res.body["timings"]
    # generation ran up to the end of the context (no shift) and was cut there
    assert timings["prompt_n"] + timings["predicted_n"] >= N_CTX - 2
    assert res.body["choices"][0]["finish_reason"] == "length"
    assert timings["draft_n"] > 0
    # the server is still serving drafts afterwards (a failed verify batch would have disabled speculation)
    res = server.make_request("POST", "/v1/chat/completions", data={
        "max_tokens": 32,
        "messages": [{"role": "user", "content": "Count from 1 to 20."}],
        "temperature": 0.0,
        "top_k": 1,
    })
    assert res.status_code == 200, res.body
    assert res.body["timings"]["draft_n"] > 0
