"""Presets: a job's settings saved by name for a model family, checked as a job's are, without the job's subject
or this machine's datasets, exported to a file and imported again (on another machine).

    .venv/bin/python -m pytest tests/test_presets.py -v
"""

import os
import tempfile

os.environ.setdefault("DAINAMO_DATA", tempfile.mkdtemp(prefix="dainamo-test-"))
os.environ.setdefault("DAINAMO_ALLOWED_HOSTS", "127.0.0.1,localhost,testserver")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from dainamo.server import db  # noqa: E402
from dainamo.server.app import app  # noqa: E402

MOSS_LOKR = {"network_type": "lokr", "lokr_factor": 4, "optimizer": "automagic3", "learning_rate": 5e-4,
             "min_lr": 5e-5, "timestep_sampling": "pretrain", "clean_share": 21, "ema_enabled": True,
             "ema_decay": 0.98, "resolution": [768, 1024], "steps": 2500,
             "sample_prompts": [{"prompt": "m1necraft, an Enderman"}], "val_dataset": "abc123",
             "slider_target": "a person"}


@pytest.fixture()
def client():
    with TestClient(app) as c:
        db.execute("DELETE FROM presets")
        yield c


def test_saving_keeps_the_recipe_checked_without_the_subject(client):
    r = client.post("/api/presets", json={"name": "MOSS LoKr style", "family": "moss_image", "settings": MOSS_LOKR,
                                          "profile_name": "MOSS Base"})
    assert r.status_code == 200, r.text
    p = r.json()
    s = p["settings"]
    assert (p["family"], p["family_label"], p["profile_name"], p["problem"], p["has_prompts"]) == \
        ("moss_image", "MOSS-Image", "MOSS Base", "", False)
    assert (s["network_type"], s["lokr_factor"], s["optimizer"], s["min_lr"], s["lr_scheduler"]) == \
        ("lokr", 4, "automagic3", 5e-5, "constant")
    assert s["resolution"] == [768, 1024] and s["clean_share"] == 21.0 and s["steps"] == 2500
    # filled in as a job's are, so the recipe doesn't change when New job's defaults do
    assert "batch_size" in s and "save_every" in s
    for gone in ("sample_prompts", "val_dataset", "slider_target"):
        assert gone not in s

    # with its prompts
    r = client.post("/api/presets", json={"name": "with prompts", "family": "moss_image", "settings": MOSS_LOKR,
                                          "include_prompts": True})
    assert r.json()["settings"]["sample_prompts"] == MOSS_LOKR["sample_prompts"] and r.json()["has_prompts"]
    assert "val_dataset" not in r.json()["settings"]  # a dataset on this machine, never kept

    assert [p["name"] for p in client.get("/api/presets?family=moss_image").json()] == ["MOSS LoKr style", "with prompts"]
    assert client.get("/api/presets?family=krea2").json() == []


def test_bad_settings_and_names_are_refused(client):
    for body, code, text in (
        ({"name": " ", "family": "moss_image", "settings": {}}, 400, "name"),
        ({"name": "x", "family": "nope", "settings": {}}, 400, "Unknown model family"),
        ({"name": "x", "family": "moss_image", "settings": {"optimizer": "automagic3", "learning_rate": 1e-4,
                                                            "min_lr": 1e-3}}, 400, "min_lr|lowest"),
        ({"name": "x", "family": "krea2", "settings": {"extra_layers": True}}, 400, "no other layers"),
        ({"name": "x"}, 400, "settings"),
    ):
        r = client.post("/api/presets", json=body)
        assert r.status_code == code, (body, r.text)
        assert any(t.lower() in r.json()["detail"].lower() for t in text.split("|")), r.json()


def test_a_name_taken_is_replaced_only_when_asked(client):
    one = client.post("/api/presets", json={"name": "Style", "family": "moss_image", "settings": {"steps": 1000}}).json()
    r = client.post("/api/presets", json={"name": "style", "family": "moss_image", "settings": {"steps": 3000}})
    assert r.status_code == 409 and "exists" in r.json()["detail"]
    r = client.post("/api/presets", json={"name": "Style", "family": "moss_image", "settings": {"steps": 3000},
                                          "replace": True})
    assert r.json()["id"] == one["id"] and r.json()["settings"]["steps"] == 3000
    # the same name for another family is another preset
    assert client.post("/api/presets", json={"name": "Style", "family": "krea2", "settings": {}}).status_code == 200
    assert client.delete(f"/api/presets/{one['id']}").json() == {"ok": True}
    assert client.delete(f"/api/presets/{one['id']}").status_code == 404


def test_saving_a_jobs_settings(client, tmp_path):
    client.put("/api/settings", json={"queue": {"gpus": [99]}})  # nothing launches
    pid = client.post("/api/profiles", json={"name": "Krea", "family": "krea2", "data": {}}).json()["id"]
    did = client.post("/api/datasets", json={"name": "d", "path": str(tmp_path)}).json()["id"]
    job = client.post("/api/jobs", json={"name": "j", "profile_id": pid, "gpu": "auto", "datasets": [
        {"id": did, "resolution": [512, 768], "flip": True, "caption_dropout": 0.1}],
        "settings": {"rank": 16, "alpha": 8, "sample_prompts": [{"prompt": "tok, a cat"}]}}).json()
    r = client.post("/api/presets", json={"name": "from job", "job_id": job["id"]})
    assert r.status_code == 200, r.text
    p = r.json()
    assert (p["family"], p["profile_name"]) == ("krea2", "Krea")
    s = p["settings"]
    assert (s["rank"], s["alpha"], s["resolution"], s["flip"], s["caption_dropout"]) == (16, 8, [512, 768], True, 0.1)
    assert "sample_prompts" not in s
    assert client.post("/api/presets", json={"name": "x", "job_id": "missing"}).status_code == 404


def test_export_and_import_on_another_machine(client):
    p = client.post("/api/presets", json={"name": "MOSS LoKr: v1", "family": "moss_image", "settings": MOSS_LOKR,
                                          "profile_name": "MOSS Base"}).json()
    r = client.get(f"/api/presets/{p['id']}/export")
    assert r.status_code == 200 and "MOSS LoKr_ v1.dainamo-preset.json" in r.headers["content-disposition"]
    f = r.json()
    assert (f["format"], f["version"], f["name"], f["family"], f["profile_name"]) == \
        ("dainamo-preset", 1, "MOSS LoKr: v1", "moss_image", "MOSS Base")
    assert f["settings"] == p["settings"]

    # "another machine": the same file, with this one's preset of that name already there
    r = client.post("/api/presets/import", json=f).json()
    assert [x["name"] for x in r["imported"]] == ["MOSS LoKr: v1 (2)"] and r["skipped"] == []
    assert r["imported"][0]["settings"] == p["settings"]

    # several at once, skipping what can't be imported, with the reason
    bad_family = {**f, "name": "elsewhere", "family": "a_model_from_later"}
    newer = {**f, "name": "newer", "version": 99}
    bad_value = {**f, "name": "bad", "settings": {**f["settings"], "steps": -1}}
    r = client.post("/api/presets/import", json={"presets": [f, bad_family, newer, bad_value, {"name": "?"}]}).json()
    assert [x["name"] for x in r["imported"]] == ["MOSS LoKr: v1 (3)"]
    reasons = {x["name"]: x["reason"] for x in r["skipped"]}
    assert "doesn't have" in reasons["elsewhere"] and "newer Dainamo" in reasons["newer"]
    assert "steps" in reasons["bad"] and "isn't a Dainamo preset" in reasons["?"]
    assert client.post("/api/presets/import", json=[]).status_code == 400


def test_a_preset_that_no_longer_passes_says_why(client):
    p = client.post("/api/presets", json={"name": "old", "family": "moss_image", "settings": {}}).json()
    s = {**p["settings"], "optimizer": "an_optimizer_since_removed"}
    db.execute("UPDATE presets SET settings=? WHERE id=?", (__import__("json").dumps(s), p["id"]))
    listed = client.get("/api/presets").json()
    assert "optimizer" in next(x for x in listed if x["id"] == p["id"])["problem"].lower()
