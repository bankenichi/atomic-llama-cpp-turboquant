import pytest
from utils import *

# We use a F16 MOE gguf as main model, and q4_0 as draft model

server = ServerPreset.stories15m_moe()

MODEL_DRAFT_FILE_URL = "https://huggingface.co/ggml-org-dev/tiny-llamas/resolve/main/stories15M-q4_0.gguf"

def create_server():
    global server
    server = ServerPreset.stories15m_moe()
    # set default values
    server.model_draft = download_file(MODEL_DRAFT_FILE_URL)
    server.spec_type = "draft-simple"
    server.spec_draft_n_min = 4
    server.spec_draft_n_max = 8
    server.fa = "off"


@pytest.fixture(autouse=True)
def fixture_create_server():
    return create_server()


def test_with_and_without_draft():
    global server
    request = {
        "prompt": "I believe the meaning of life is",
        "temperature": 0.2,
        "top_k": 5,
        "seed": 4242,
        "n_predict": 16,
        "return_tokens": True,
    }

    server.model_draft = None  # disable draft model
    server.spec_type = None
    server.start()
    res = server.make_request("POST", "/completion", data=request)
    assert res.status_code == 200
    tokens_no_draft = res.body["tokens"]
    server.stop()

    # create new server with draft model
    create_server()
    server.start()
    res = server.make_request("POST", "/completion", data=request)
    assert res.status_code == 200
    assert res.body["timings"]["draft_n"] > 0
    tokens_draft = res.body["tokens"]

    assert tokens_no_draft == tokens_draft

    server.stop()
    create_server()
    assert server.spec_draft_n_max is not None
    server.spec_synth_rates = [0.0] * server.spec_draft_n_max
    server.start()
    res = server.make_request("POST", "/completion", data=request)

    assert res.status_code == 200
    assert res.body["timings"]["draft_n"] > 0
    assert res.body["timings"]["draft_n_accepted"] == 0
    assert res.body["tokens"] == tokens_no_draft


def test_draft_acceptance_floor():
    # The other tests check that drafting happens, not that drafts are accepted.
    # This drafter/target pair is mismatched on purpose, so accept is only 15-17%.
    global server
    server.start()
    for prompt in [
        "I believe the meaning of life is",
        "Once upon a time there was a little girl who",
    ]:
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt,
            "temperature": 0.0,
            "top_k": 1,
            "n_predict": 64,
        })
        assert res.status_code == 200
        draft_n = res.body["timings"]["draft_n"]
        draft_n_accepted = res.body["timings"]["draft_n_accepted"]
        assert draft_n > 0, f"nothing was drafted for {prompt!r}"
        accept_rate = draft_n_accepted / draft_n
        assert accept_rate > 0.05, (
            f"draft acceptance collapsed to {100 * accept_rate:.2f}% "
            f"({draft_n_accepted}/{draft_n}) for {prompt!r}"
        )


def test_different_draft_min_draft_max():
    global server
    test_values = [
        (1, 2),
        (1, 4),
        (4, 8),
        (4, 12),
        (8, 16),
    ]
    last_content = None
    for draft_min, draft_max in test_values:
        server.stop()
        server.spec_draft_n_min = draft_min
        server.spec_draft_n_max = draft_max
        server.start()
        res = server.make_request("POST", "/completion", data={
            "prompt": "I believe the meaning of life is",
            "temperature": 0.0,
            "top_k": 1,
            "n_predict": 16,
        })
        assert res.status_code == 200
        if last_content is not None:
            assert last_content == res.body["content"]
        last_content = res.body["content"]


def test_synth_is_deterministic():
    global server
    assert server.spec_draft_n_max is not None
    server.spec_synth_rates = [0.75 ** (i + 1) for i in range(server.spec_draft_n_max)]
    server.start()

    request = {
        "prompt": "I believe the meaning of life is",
        "temperature": 0.2,
        "top_k": 5,
        "seed": 4242,
        "n_predict": 32,
    }
    responses = [server.make_request("POST", "/completion", data=request) for _ in range(2)]

    for res in responses:
        assert res.status_code == 200
        assert res.body["timings"]["draft_n"] > 0
    assert responses[0].body["timings"]["draft_n"] == responses[1].body["timings"]["draft_n"]
    assert responses[0].body["timings"]["draft_n_accepted"] == responses[1].body["timings"]["draft_n_accepted"]


def test_synth_ignores_target_tokens():
    global server
    assert server.spec_draft_n_max is not None
    server.spec_synth_rates = [1.0] * server.spec_draft_n_max
    server.start()

    res = server.make_request("POST", "/completion", data={
        "prompt": "I believe the meaning of life is",
        "temperature": 0.0,
        "seed": 4242,
        "n_predict": 32,
    })

    assert res.status_code == 200
    assert res.body["timings"]["draft_n"] > 0
    assert res.body["timings"]["draft_n_accepted"] == res.body["timings"]["draft_n"]

    res = server.make_request("POST", "/completion", data={
        "prompt": "I believe the meaning of life is",
        "temperature": 0.0,
        "seed": 4242,
        "n_predict": 6,
        "grammar": 'root ::= "a"{5,5}',
    })
    assert res.status_code == 200, res.body

    res = server.make_request("POST", "/completion", data={
        "prompt": "Respond with only: OK",
        "temperature": 0.0,
        "seed": 4242,
        "n_predict": 64,
        "ignore_eos": True,
    })
    assert res.status_code == 200, res.body
    assert res.body["tokens_predicted"] == 64
    assert res.body["stop_type"] == "limit"


def test_draft_n_ubatch_smaller_than_target():
    global server
    request = {
        "prompt": "I believe the meaning of life is",
        "temperature": 0.0,
        "top_k": 1,
        "n_predict": 16,
    }

    # draft with the default ubatch size of the draft context
    server.start()
    res_default = server.make_request("POST", "/completion", data=request)
    server.stop()
    assert res_default.status_code == 200
    assert res_default.body["timings"]["draft_n"] > 0

    # a smaller draft ubatch splits the draft batches into more ubatches, but must not change the result
    server.spec_draft_n_ubatch = 8
    server.start()
    res_small = server.make_request("POST", "/completion", data=request)
    server.stop()
    assert res_small.status_code == 200
    assert res_small.body["timings"]["draft_n"] > 0
    assert res_small.body["tokens"] == res_default.body["tokens"]


def test_draft_window_keeps_output():
    # a 64-row draft window with a longer prompt: every batch trims the draft context (the trim path),
    # drafting goes on, and the greedy output is the same as without the window
    global server
    request = {
        "prompt": "Once upon a time there was a little girl named Lily. " * 12,
        "temperature": 0.0,
        "top_k": 1,
        "n_predict": 32,
        "return_tokens": True,
    }
    server.start()
    res = server.make_request("POST", "/completion", data=request)
    assert res.status_code == 200
    tokens_full = res.body["tokens"]
    server.stop()

    server.spec_draft_window = 64
    server.start()
    res = server.make_request("POST", "/completion", data=request)
    assert res.status_code == 200
    assert res.body["timings"]["draft_n"] > 0
    assert res.body["tokens"] == tokens_full


def _auto_lines(log_path: str) -> list[str]:
    with open(log_path, encoding="utf-8", errors="replace") as f:
        return [line for line in f if "spec auto: windows by draft length:" in line]


def _wait_log(log_path: str, text: str, count: int, timeout: float = 15.0) -> None:
    # the server's log is written by a thread of its own, behind the responses; stop() ends the process at once, so
    # wait for the lines first (on a loaded machine the thread can lag by several requests)
    import time
    t_end = time.time() + timeout
    while time.time() < t_end:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            if sum(text in line for line in f) >= count:
                return
        time.sleep(0.05)


@pytest.mark.parametrize("temperature,top_k", [(0.0, 1), (0.2, 5)])
def test_draft_auto_keeps_output(temperature: float, top_k: int):
    # --spec-draft-auto picks the draft length of every window (0 to 6 here: --spec-draft-auto-max 6 below n-max 8,
    # with shadow drafts one token past it); whatever it picks, the output is the target's own: greedy, and seeded
    # sample-and-match. The per-request log line shows that the controller ran and tried more than one length.
    import os
    import tempfile
    global server
    prompts = [
        "I believe the meaning of life is",
        "Once upon a time there was a little girl who",
        "The little dog ran to the park and",
    ]

    def request(prompt: str) -> dict:
        return {"prompt": prompt, "temperature": temperature, "top_k": top_k, "seed": 4242, "n_predict": 48,
                "return_tokens": True}

    server.model_draft = None  # the reference: no draft
    server.spec_type = None
    server.start()
    reference = []
    for prompt in prompts:
        res = server.make_request("POST", "/completion", data=request(prompt))
        assert res.status_code == 200
        reference.append(res.body["tokens"])
    server.stop()

    create_server()
    server.spec_draft_n_min = None  # the controller may also stop drafting (length 0)
    server.spec_draft_auto = True
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    server.start()
    drafted = 0
    for _ in range(3):  # later requests start from the slot's estimates
        for prompt, tokens in zip(prompts, reference):
            res = server.make_request("POST", "/completion", data=request(prompt))
            assert res.status_code == 200
            assert res.body["tokens"] == tokens
            drafted += res.body["timings"].get("draft_n", 0)
    assert drafted > 0
    _wait_log(server.log_path, "spec auto: windows by draft length:", 3 * len(prompts))
    server.stop()

    lines = _auto_lines(server.log_path)
    os.remove(server.log_path)
    assert len(lines) == 3 * len(prompts), lines
    lengths = set()
    for line in lines:
        hist = line.split("windows by draft length:")[1].split(";")[0]
        lengths |= {int(item.split(":")[0]) for item in hist.split()}
    assert len(lengths) >= 2 and max(lengths) <= 6, lengths


def _lag_counts(line: str) -> tuple[int, int]:
    # "... draft model not fed in N windows, caught up M times (T tokens)": this request's own counts
    tail = line.split("draft model not fed in ")[1]
    return int(tail.split()[0]), int(tail.split("caught up ")[1].split()[0])


def test_draft_auto_lags_draft_model():
    # --spec-draft-auto with a separate draft model that pays little here (this pair accepts ~15 %, and its draft step
    # costs about half a target step): the slot stops drafting and quits, its windows without a draft call are not fed
    # to the draft model, which catches up at once before the slot drafts again (a burst, a shadow draft; the burst
    # schedule runs across requests). The output stays the target's own; the per-request log line counts this
    # request's windows not fed and its catch-ups (a request's end feeds nothing: the next one catches up only what it
    # reuses)
    import os
    import tempfile
    global server
    prompts = [
        "I believe the meaning of life is",
        "Once upon a time there was a little girl who",
    ]

    def request(prompt: str) -> dict:
        return {"prompt": prompt, "temperature": 0.0, "top_k": 1, "n_predict": 400, "ignore_eos": True,
                "return_tokens": True}

    server.model_draft = None  # the reference: no draft
    server.spec_type = None
    server.start()
    reference = []
    for prompt in prompts:
        res = server.make_request("POST", "/completion", data=request(prompt))
        assert res.status_code == 200
        reference.append(res.body["tokens"])
    server.stop()

    create_server()
    server.spec_draft_n_min = None
    server.spec_draft_auto = True
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    server.start()
    for _ in range(2):
        for prompt, tokens in zip(prompts, reference):
            res = server.make_request("POST", "/completion", data=request(prompt))
            assert res.status_code == 200
            assert res.body["tokens"] == tokens
    _wait_log(server.log_path, "spec auto: windows by draft length:", 2 * len(prompts))
    server.stop()

    lines = _auto_lines(server.log_path)
    os.remove(server.log_path)
    assert len(lines) == 2 * len(prompts), lines
    counts = [_lag_counts(line) for line in lines]
    assert counts[0][0] > 0, lines                 # the first request already left the draft model behind
    assert sum(c for _, c in counts) > 0, lines    # ... and a later draft call caught it up within a request


@pytest.mark.parametrize("gate", [True, False])
def test_draft_auto_gate_trace(gate: bool):
    # --spec-draft-auto's confidence gate (on by default; --no-spec-draft-auto-gate) cuts each draft where the drafter's
    # confidence per token no longer pays; it never changes the output (greedy: the target's own tokens). With
    # LLAMA_SPEC_AUTO_TRACE every window is a JSON line: the draft's confidences (the drafted tokens, then any the gate
    # computed and left out), the outcome and the times; the per-request log line counts the gate's windows
    import json
    import os
    import tempfile
    global server
    prompts = [
        "I believe the meaning of life is",
        "Once upon a time there was a little girl who",
    ]

    def request(prompt: str) -> dict:
        return {"prompt": prompt, "temperature": 0.0, "top_k": 1, "n_predict": 160, "return_tokens": True}

    server.model_draft = None  # the reference: no draft
    server.spec_type = None
    server.start()
    reference = []
    for prompt in prompts:
        res = server.make_request("POST", "/completion", data=request(prompt))
        assert res.status_code == 200
        reference.append(res.body["tokens"])
    server.stop()

    create_server()
    server.spec_draft_n_min = None
    server.spec_draft_auto = True
    server.spec_draft_auto_gate = gate
    fd, trace = tempfile.mkstemp(suffix=".jsonl")
    os.close(fd)
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    os.environ["LLAMA_SPEC_AUTO_TRACE"] = trace
    try:
        server.start()
        for _ in range(2):
            for prompt, tokens in zip(prompts, reference):
                res = server.make_request("POST", "/completion", data=request(prompt))
                assert res.status_code == 200
                assert res.body["tokens"] == tokens
        _wait_log(server.log_path, "spec auto: windows by draft length:", 2 * len(prompts))
        server.stop()
    finally:
        del os.environ["LLAMA_SPEC_AUTO_TRACE"]
    import re
    with open(trace, encoding="utf-8") as f:
        windows = [json.loads(line) for line in f if line.strip()]
    with open(server.log_path, encoding="utf-8", errors="replace") as f:
        log_text = f.read()
    os.remove(trace)
    os.remove(server.log_path)
    # the gate's windows per request (the controller's description: "gate G of N windows with confidences")
    n_gated = sum(int(g) for g in re.findall(r" gate (\d+) of \d+ windows with confidences", log_text))
    assert len(windows) > 50, len(windows)
    drafted = [w for w in windows if w["drafted"] > 0]
    assert drafted, "no window drafted"
    for w in windows:
        assert 0 <= w["accepted"] <= w["verified"] <= w["n_verify"] <= w["n_req"], w
        assert w["drafted"] <= w["n_req"], w
        assert all(0.0 <= c <= 1.0 for c in w["conf"]), w
        # every drafted token has its confidence (draft-simple's top probability)
        assert len(w["conf"]) >= min(w["drafted"], 16), w
        assert w["excl"] in (-1, 0, 1) and w["shadow"] in (-1, 0, 1), w
        if not gate:
            assert w["excl"] == -1, w  # nothing is left out without the gate
    if not gate:
        assert n_gated == 0, n_gated
    elif n_gated == 0:
        # the gate needs a skilful confidence and measured costs (two verify widths, three switch-penalty episodes):
        # on this model and this many tokens it may not get there; say so rather than pass on nothing
        pytest.xfail("the confidence gate did not engage in %d windows" % len(windows))
    else:
        # it engaged: some draft was cut below its request (a token left out, or the draft stopped short)
        cut = [w for w in windows if w["excl"] != -1 or w["drafted"] < w["n_req"]]
        assert cut, "the gate engaged in %d windows but cut nothing" % n_gated


def test_draft_auto_continued_prompt():
    # a request that continues the last one (its prompt is the last prompt and answer, then more): the draft context
    # left behind at the last request's end catches up the reused positions when this one starts; the output is the
    # target's own
    global server
    first = {"prompt": "Once upon a time there was a little girl who", "temperature": 0.0, "top_k": 1,
             "n_predict": 160, "ignore_eos": True}

    import os
    import tempfile

    def run(log: bool) -> list:
        if log:
            fd, server.log_path = tempfile.mkstemp(suffix=".log")
            os.close(fd)
        server.start()
        res = server.make_request("POST", "/completion", data=first)
        assert res.status_code == 200
        res = server.make_request("POST", "/completion", data={
            "prompt": first["prompt"] + res.body["content"] + " Then", "temperature": 0.0, "top_k": 1,
            "n_predict": 60, "ignore_eos": True, "return_tokens": True})
        assert res.status_code == 200
        assert res.body["timings"]["prompt_n"] < 60  # most of the last prompt and answer (~170 tokens) reused
        if log:
            _wait_log(server.log_path, "spec auto: windows by draft length:", 2)
        server.stop()
        return res.body["tokens"]

    server.model_draft = None
    server.spec_type = None
    reference = run(False)
    create_server()
    server.spec_draft_n_min = None
    server.spec_draft_auto = True
    assert run(True) == reference
    with open(server.log_path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    os.remove(server.log_path)
    lines = [line for line in text.splitlines() if "spec auto: windows by draft length:" in line]
    assert len(lines) == 2, lines
    assert _lag_counts(lines[0])[0] > 0, lines   # the first request ended with the draft model left behind
    assert _lag_counts(lines[1])[1] > 0, lines   # ... and the second caught up what it reused
    assert "catch-up failed" not in text


def test_draft_auto_parallel_slots():
    # two slots generating at once share their batches: a slot left behind catches up before its rows are fed with
    # the other's (the bounded catch-up); both requests complete
    global server
    import os
    import tempfile
    server.n_slots = 2
    server.spec_draft_n_min = None
    server.spec_draft_auto = True
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    server.start()
    tasks = []
    for prompt in ["I believe the meaning of life is", "Once upon a time there was a little girl who"]:
        tasks.append((server.make_request, ("POST", "/completion", {
            "prompt": prompt, "temperature": 0.0, "top_k": 1, "n_predict": 200, "ignore_eos": True})))
    for _ in range(2):
        for res in parallel_function_calls(tasks):
            assert res.status_code == 200
            assert res.body["tokens_predicted"] == 200
    _wait_log(server.log_path, "spec auto: windows by draft length:", 4)
    server.stop()
    with open(server.log_path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    os.remove(server.log_path)
    assert "catch-up failed" not in text


def test_draft_auto_ctx_shift():
    # a context shift while the draft context is left behind (see test_draft_auto_lags_draft_model): the slot has quit
    # before the first shift (a short prompt, a 256-token context), the draft context catches up first, then both
    # shift; the output is the target's own
    import os
    import tempfile
    global server

    def run(log: bool) -> list:
        server.n_ctx = 256
        server.enable_ctx_shift = True
        if log:
            fd, server.log_path = tempfile.mkstemp(suffix=".log")
            os.close(fd)
        server.start()
        res = server.make_request("POST", "/completion", data={
            "prompt": "Once upon a time there was a little girl who", "temperature": 0.0, "top_k": 1, "n_predict": 400, "ignore_eos": True,
            "return_tokens": True})
        assert res.status_code == 200
        assert res.body["tokens_predicted"] == 400
        if log:
            _wait_log(server.log_path, "spec auto: windows by draft length:", 1)
        server.stop()
        return res.body["tokens"]

    server.model_draft = None
    server.spec_type = None
    reference = run(False)
    create_server()
    server.spec_draft_n_min = None
    server.spec_draft_auto = True
    assert run(True) == reference
    with open(server.log_path, encoding="utf-8", errors="replace") as f:
        shifted = sum("context shift: the draft context caught up first" in line for line in f)
    os.remove(server.log_path)
    assert shifted > 0


def test_draft_auto_off_switch():
    # --no-spec-draft-auto (the default): no controller, the drafter drafts up to n-max as before
    import os
    import tempfile
    global server
    server.spec_draft_auto = False
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    server.start()
    res = server.make_request("POST", "/completion", data={
        "prompt": "I believe the meaning of life is", "temperature": 0.0, "top_k": 1, "n_predict": 16})
    assert res.status_code == 200
    assert res.body["timings"]["draft_n"] > 0
    _wait_log(server.log_path, "stop processing", 1)  # the request's lines are all out (the log keeps their order)
    server.stop()
    lines = _auto_lines(server.log_path)
    os.remove(server.log_path)
    assert lines == []


def test_slot_ctx_not_exceeded():
    global server
    server.n_ctx = 256
    server.start()
    res = server.make_request("POST", "/completion", data={
        "prompt": "Hello " * 248,
        "temperature": 0.0,
        "top_k": 1,
        "speculative.p_min": 0.0,
    })
    assert res.status_code == 200
    assert len(res.body["content"]) > 0


def test_with_ctx_shift():
    global server
    server.n_ctx = 256
    server.enable_ctx_shift = True
    server.start()
    res = server.make_request("POST", "/completion", data={
        "prompt": "Hello " * 248,
        "temperature": 0.0,
        "top_k": 1,
        "n_predict": 256,
        "speculative.p_min": 0.0,
    })
    assert res.status_code == 200
    assert len(res.body["content"]) > 0
    assert res.body["tokens_predicted"] == 256
    assert res.body["truncated"] == True


@pytest.mark.parametrize("n_slots,n_requests", [
    (1, 2),
    (2, 2),
])
def test_multi_requests_parallel(n_slots: int, n_requests: int):
    global server
    server.n_slots = n_slots
    server.start()
    tasks = []
    for _ in range(n_requests):
        tasks.append((server.make_request, ("POST", "/completion", {
            "prompt": "I believe the meaning of life is",
            "temperature": 0.0,
            "top_k": 1,
        })))
    results = parallel_function_calls(tasks)
    for res in results:
        assert res.status_code == 200
        assert match_regex("(wise|kind|owl|answer)+", res.body["content"])


def test_draft_token_probs():
    # tokens accepted from the draft must carry the target model's probabilities,
    # same as without speculative decoding (#24271)
    global server
    request = {
        "prompt": "I believe the meaning of life is",
        "temperature": 0.0,
        "top_k": 1,
        "n_predict": 16,
        "n_probs": 4,
    }

    server.model_draft = None  # disable draft model
    server.spec_type = None
    server.start()
    res = server.make_request("POST", "/completion", data=request)
    assert res.status_code == 200
    probs_no_draft = res.body["completion_probabilities"]
    server.stop()

    create_server()
    server.start()
    res = server.make_request("POST", "/completion", data=request)
    assert res.status_code == 200
    assert res.body["timings"]["draft_n"] > 0
    probs_draft = res.body["completion_probabilities"]

    assert len(probs_draft) == len(probs_no_draft)
    for tok_draft, tok_no_draft in zip(probs_draft, probs_no_draft):
        assert tok_draft["id"] == tok_no_draft["id"]
        assert len(tok_draft["top_logprobs"]) == len(tok_no_draft["top_logprobs"])
        assert abs(tok_draft["logprob"] - tok_no_draft["logprob"]) < 0.25
    # real logprobs are not all exactly 0.0 (prob 1.0)
    assert any(tok["logprob"] < -1e-4 for tok in probs_draft)


def test_draft_auto_pinned_matches_fixed_mtp():
    # --spec-draft-auto pinned to one width (n-min = auto-max = 3) under a larger cap (n-max 6, the buffers and the
    # recurrent snapshots sized for 6) drafts and verifies exactly as a fixed draft length of 3: the same tokens and
    # the same draft statistics, request by request (draft-mtp on small-test: delta-net and attention layers, one MTP
    # layer; greedy)
    global server
    prompts = [
        "<|im_start|>user\nList three colors.<|im_end|>\n<|im_start|>assistant\n",
        "<|im_start|>user\nCount from one to twenty in words.<|im_end|>\n<|im_start|>assistant\n",
    ]

    def run(args: list) -> list:
        global server
        server = ServerPreset.small_test()
        server.n_slots = 1
        server.spec_type = "draft-mtp"
        server.spec_draft_n_min = 3
        server.spec_draft_n_max = args[0]
        server.spec_draft_auto = args[1]
        if args[1]:
            server.spec_draft_auto_max = 3
        server.start()
        out = []
        for _ in range(2):
            for prompt in prompts:
                res = server.make_request("POST", "/completion", data={
                    "prompt": prompt, "n_predict": 128, "temperature": 0.0, "top_k": 1, "ignore_eos": True,
                    "return_tokens": True})
                assert res.status_code == 200
                t = res.body["timings"]
                out.append((res.body["tokens"], t["draft_n"], t["draft_n_accepted"]))
        server.stop()
        return out

    fixed = run([3, False])
    pinned = run([6, True])
    assert sum(d for _, d, _ in fixed) > 0
    assert pinned == fixed


def test_mtp_draft_matches_target():
    # greedy tokens are identical with and without the MTP head of small-test, and the draft is actually used
    global server
    server = ServerPreset.small_test()
    server.start()
    req = {"prompt": "<|im_start|>user\nList three colors.<|im_end|>\n<|im_start|>assistant\n", "n_predict": 48, "temperature": 0.0, "top_k": 1, "return_tokens": True}
    res = server.make_request("POST", "/completion", data=req)
    assert res.status_code == 200
    tokens_no_draft = res.body["tokens"]
    server.stop()
    server.spec_type = "draft-mtp"
    server.start()
    res = server.make_request("POST", "/completion", data=req)
    assert res.status_code == 200
    assert res.body["timings"]["draft_n"] > 0
    assert res.body["tokens"] == tokens_no_draft
