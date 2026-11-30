"""How Auto-Caption and Enhance prompt read an LLM server's replies: thinking left out, a reply cut off at
max_tokens asked for again with more room, and empty or still-cut-off replies reported, never saved. And what a
caption style sends: its system prompt before the image, and its own temperature and max tokens.

    .venv/bin/python -m pytest tests/test_captioner.py -v
"""

import json
import subprocess

import httpx
import pytest
from PIL import Image

from dainamo.server import captioner

LLM = {"endpoint": "http://llm/v1", "model": "", "api_key": "", "max_tokens": 300, "temperature": 0.2,
       "prompt": "Describe this image."}


def server(*replies):
    """A client whose server gives ``replies`` in turn (a dict is a whole response, an int an error status, a
    string a finished reply, an httpx.Response itself), and the request bodies it got."""
    got, queue = [], list(replies)

    def handle(request):
        got.append(json.loads(request.content))
        reply = queue.pop(0)
        if isinstance(reply, httpx.Response):
            return reply
        if isinstance(reply, int):
            return httpx.Response(reply, json={"error": {"code": reply, "message": "the request exceeds the "
                                                         "available context size, try increasing it"}})
        if isinstance(reply, str):
            reply = {"choices": [{"message": {"content": reply}, "finish_reason": "stop"}]}
        return httpx.Response(200, json=reply)

    return httpx.Client(transport=httpx.MockTransport(handle)), got


def cut_off(content, used, prompt=500, **message):
    return {"choices": [{"message": {"content": content, **message}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": used}}


def ask(client):
    return captioner._ask(LLM, client, LLM["prompt"], [Image.new("RGB", (32, 32))])


def test_thinking_is_left_out_of_the_reply():
    for reply in ("<think>a cat, probably</think>\n\nA cat on a mat.",
                  "The user wants a caption.\n</think>\n\nA cat on a mat.",  # the template opened the block
                  {"choices": [{"message": {"content": "A cat on a mat.", "reasoning_content": "a cat..."},
                                "finish_reason": "stop"}]}):
        client, _ = server(reply)
        assert ask(client) == "A cat on a mat."


def test_a_cut_off_reply_is_asked_for_again_with_more_room():
    client, got = server(cut_off("A cat sits on a woven mat in the warm light of", 300), "A cat on a mat, in full.")
    assert ask(client) == "A cat on a mat, in full."
    assert [g["max_tokens"] for g in got] == [300, 300 * captioner.RETRY_ROOM]


def test_empty_or_still_cut_off_replies_are_errors():
    client, _ = server("")
    with pytest.raises(RuntimeError, match="no text"):
        ask(client)
    client, _ = server("<think>still thinking when it stopped")
    with pytest.raises(RuntimeError, match="no text"):
        ask(client)
    client, got = server(cut_off("A cat sits", 300), cut_off("A cat sits on", 1200))
    with pytest.raises(RuntimeError, match="cut off at 1200 tokens: raise Max tokens"):
        ask(client)
    # a reasoning model that spent all of it thinking
    client, _ = server(cut_off("", 300, reasoning_content="hmm"), cut_off("", 1200, reasoning_content="hmm..."))
    with pytest.raises(RuntimeError, match="still thinking after 1200 tokens.*asked not to think.*Instruct version"):
        ask(client)
    # one let to think is told how to stop it
    client, _ = server(cut_off("", 300, reasoning_content="hmm"), cut_off("", 1200, reasoning_content="hmm..."))
    with pytest.raises(RuntimeError, match="still thinking after 1200 tokens.*turn off Let the model think"):
        captioner._ask({**LLM, "max_tokens": 300, "thinking": True}, client, "x", [])
    # at the most Settings allows, there's no room to give
    client, got = server(cut_off("A cat", captioner.MAX_TOKENS))
    with pytest.raises(RuntimeError, match="cut off"):
        captioner._ask({**LLM, "max_tokens": captioner.MAX_TOKENS}, client, "x", [])
    assert len(got) == 1


def test_a_full_context_is_reported_without_asking_again():
    client, got = server(cut_off("A cat sits on a", 40, prompt=4056))
    with pytest.raises(RuntimeError, match="context is full .*4056"):
        ask(client)
    assert len(got) == 1


def test_server_errors_say_what_the_server_said():
    client, _ = server(400)
    with pytest.raises(httpx.HTTPStatusError, match="400: the request exceeds the available context size"):
        ask(client)


def test_frames_fall_back_to_a_contact_sheet_when_refused(tmp_path):
    clip = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=160x96:rate=24:duration=1",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)], check=True)
    client, got = server(400, "A test pattern.")
    assert captioner.caption_file(str(clip), {**LLM, "video_frames": 3}, client) == "A test pattern."
    images = [sum(c.get("type") == "image_url" for c in g["messages"][0]["content"]) for g in got]
    assert images == [3, 1]


def test_a_style_with_a_system_prompt_sends_it_first_with_its_own_sampling(tmp_path):
    from dainamo.server import db

    style = db.FLUX3_CAPTION_STYLE
    cfg = captioner.style_config(LLM, style)
    assert cfg["prompt"] == style["prompt"] and cfg["system"] == style["system"]
    assert (cfg["temperature"], cfg["max_tokens"], cfg["endpoint"]) == (0, 1024, LLM["endpoint"])
    photo = tmp_path / "photo.png"
    Image.new("RGB", (64, 48), "green").save(photo)
    client, got = server("Full-color outdoor photograph,\n a green field.")
    assert captioner.caption_file(str(photo), cfg, client) == "Full-color outdoor photograph, a green field."
    (body,) = got
    system, user = body["messages"]
    assert system == {"role": "system", "content": style["system"]}
    # the image, then the text: how FLUX 3's upsampler gets its references
    assert user["role"] == "user" and [c["type"] for c in user["content"]] == ["image_url", "text"]
    assert user["content"][1]["text"] == style["prompt"]
    assert (body["temperature"], body["max_tokens"]) == (0, 1024)


def test_a_style_without_its_own_settings_keeps_the_providers():
    plain = {"id": "tags", "name": "Tags", "prompt": "Tags."}
    cfg = captioner.style_config(LLM, plain)
    assert (cfg["prompt"], cfg["system"], cfg["temperature"], cfg["max_tokens"]) == ("Tags.", "", 0.2, 300)
    client, got = server("cat, mat")
    assert captioner._ask(cfg, client, cfg["prompt"], [Image.new("RGB", (32, 32))]) == "cat, mat"
    (message,) = got[0]["messages"]  # one user message, its text first
    assert message["role"] == "user" and [c["type"] for c in message["content"]] == ["text", "image_url"]
    assert (got[0]["temperature"], got[0]["max_tokens"]) == (0.2, 300)


def test_an_ideogram4_reply_becomes_a_json_caption_with_the_trigger(tmp_path, monkeypatch):
    """The style's format reaches the captioner, which turns the reply's x-first boxes into Ideogram's y-first ones,
    puts the trigger in the high-level description, and reports a reply that isn't a JSON caption."""
    import time

    from dainamo.engine.families.ideogram4 import caption
    from dainamo.server import db

    cfg = captioner.style_config(LLM, db.IDEOGRAM4_CAPTION_STYLE)
    assert cfg["format"] == "ideogram4" and captioner.style_config(LLM, {"prompt": "x"})["format"] == ""
    reply = json.dumps({"high_level_description": "A cat on a mat.", "compositional_deconstruction": {
        "background": "A tiled floor.", "elements": [{"type": "obj", "bbox_2d": [100, 200, 600, 900], "desc": "A cat."},
                                                     {"type": "text", "text": "MAT\nCO", "desc": "Small print."}]}})
    for name in ("a.png", "b.png"):
        Image.new("RGB", (32, 32)).save(tmp_path / name)
    replies = {"a.png": "```json\n" + reply + "\n```", "b.png": "A cat on a mat."}
    monkeypatch.setattr(captioner, "caption_file", lambda f, *a, **k: replies[f.rsplit("/", 1)[-1]])
    job = captioner.CaptionJob({"path": str(tmp_path)}, cfg, overwrite=True, trigger="tok")
    for _ in range(200):
        if not job.running:
            break
        time.sleep(0.01)
    written = (tmp_path / "a.txt").read_text(encoding="utf-8")
    c = json.loads(written)
    assert c["high_level_description"] == "tok, A cat on a mat."
    assert c["compositional_deconstruction"]["elements"][0]["bbox"] == [200, 100, 900, 600]
    assert c["compositional_deconstruction"]["elements"][1]["text"] == "MAT\nCO" and caption.problems(written) == []
    assert not (tmp_path / "b.txt").exists() and "isn't a JSON caption" in job.errors[0]
    assert captioner.finish_caption("A cat.", "") == "A cat."


def test_the_time_left_counts_the_files_left_at_the_recent_files_pace():
    """``CaptionJob.eta``: the files left at the average of the last ``ETA_WINDOW`` files' times, less what the file
    going has had (so it counts down between files); none until a file is timed, while the model starts, or once
    it's over. Transcribing counts its own clips."""
    job = captioner.CaptionJob.__new__(captioner.CaptionJob)
    job.running, job.phase, job.done, job.total, job.heard, job.to_hear = True, "captioning", 3, 10, 0, 0
    job.times, job.item_started = [], None
    assert job.eta() is None  # nothing timed yet
    job.times = [100.0] * 5 + [4.0, 6.0, 4.0, 6.0, 4.0, 6.0, 4.0, 6.0, 4.0, 6.0]  # the last 10 average 5 s
    assert job.eta() == 35.0  # 7 left, none going
    job.item_started = 1000.0
    assert job.eta(now=1002.0) == 33.0  # 6 after the one going, which has 3 s of its 5 to go
    assert job.eta(now=1009.0) == 30.0  # it's taking longer than most: the rest still count
    job.phase = "starting"
    assert job.eta() is None
    job.phase, job.heard, job.to_hear, job.times, job.item_started = "transcribing", 1, 3, [20.0], None
    assert job.eta() == 40.0
    job.running = False
    assert job.eta() is None


def test_a_caption_run_reports_the_time_left_as_it_goes(tmp_path, monkeypatch):
    """A run whose model takes a moment a file: the status and the top bar's task have the time left once the
    first file is done, and none when it's over."""
    import threading
    import time

    from fastapi.testclient import TestClient

    from dainamo.server.app import app

    for i in range(4):
        Image.new("RGB", (32, 32)).save(tmp_path / f"{i}.png")
    gate = threading.Event()

    def slow(f, *a, **k):
        if f.endswith("2.png"):
            gate.wait(5)  # holds the third file, so the status can be read mid-run
        else:
            time.sleep(0.05)
        return "a picture"

    monkeypatch.setattr(captioner, "caption_file", slow)
    job = captioner.CaptionJob({"path": str(tmp_path)}, dict(LLM), overwrite=True, trigger="")
    for _ in range(300):
        if job.done == 2:
            break
        time.sleep(0.01)
    s = job.to_json()
    assert s["running"] and s["done"] == 2 and s["eta_seconds"] is not None and 0 <= s["eta_seconds"] < 1
    captioner.caption_jobs["ds-eta"] = job
    try:
        with TestClient(app) as c:
            task = next(t for t in c.get("/api/tasks").json() if t["dataset_id"] == "ds-eta")
        assert task["kind"] == "caption" and task["eta_seconds"] is not None
    finally:
        gate.set()
        for _ in range(300):
            if not job.running:
                break
            time.sleep(0.01)
        captioner.caption_jobs.pop("ds-eta", None)
    assert job.done == 4 and job.to_json()["eta_seconds"] is None


def test_a_reasoning_model_is_asked_not_to_think_unless_let(monkeypatch):
    """Without Let the model think, each request asks the chat template not to think (llama.cpp, vLLM and
    Dainamo's text encoder honour it); with it, nothing is asked."""
    monkeypatch.setattr(captioner, "_refused_no_thinking", set())
    client, got = server("A cat on a mat.")
    assert ask(client) == "A cat on a mat."
    assert got[0]["chat_template_kwargs"] == {"enable_thinking": False}
    client, got = server("A cat on a mat.")
    captioner._ask({**LLM, "thinking": True}, client, "x", [])
    assert "chat_template_kwargs" not in got[0]


def test_a_server_that_refuses_the_request_not_to_think_is_asked_without_it(monkeypatch):
    """An API that refuses fields it doesn't know gets the same request without it, and from then on; an error that
    isn't about it still comes back as the server's."""
    monkeypatch.setattr(captioner, "_refused_no_thinking", set())
    refused = {"error": {"message": "Unrecognized request argument supplied: chat_template_kwargs"}}
    client, got = server(httpx.Response(400, json=refused), "A cat on a mat.", "A dog.")
    assert ask(client) == "A cat on a mat."
    assert ["chat_template_kwargs" in g for g in got] == [True, False]
    assert ask(client) == "A dog." and "chat_template_kwargs" not in got[2]  # remembered
    monkeypatch.setattr(captioner, "_refused_no_thinking", set())
    client, got = server(400)  # an error about something else isn't asked again
    with pytest.raises(httpx.HTTPStatusError, match="answered 400: the request exceeds"):
        ask(client)
    assert len(got) == 1 and captioner._refused_no_thinking == set()
    client, got = server(httpx.Response(400, json=refused), 400)  # refused either way: the server's own error
    with pytest.raises(httpx.HTTPStatusError, match="answered 400: the request exceeds"):
        ask(client)
    assert captioner._refused_no_thinking == set()


def test_the_setting_is_kept_and_starts_off(tmp_path):
    from fastapi.testclient import TestClient

    from dainamo.server import db
    from dainamo.server.app import app

    assert db.DEFAULT_SETTINGS["captioner"]["thinking"] is False
    with TestClient(app) as c:
        cap = c.get("/api/settings").json()["captioner"]
        try:
            r = c.put("/api/settings", json={"captioner": {**cap, "thinking": True}})
            assert r.status_code == 200 and c.get("/api/settings").json()["captioner"]["thinking"] is True
        finally:
            c.put("/api/settings", json={"captioner": cap})
