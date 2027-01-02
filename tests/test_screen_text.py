"""scripts/screen_text.py's merge (no model): the draft (BlurtCore ScreenText) keeps its lines and layout, the OCR
model's characters fix what Vision misread inside a line — and nothing the model invents gets through."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills" / "blurt" / "scripts"))
import screen_text as st  # noqa: E402

FIX = ROOT / "tests" / "fixtures" / "screen_text"


def test_fixes_inside_a_line():
    d = "我把结论整理成一份 Markdown 发给你了，路径是 Lprivate/tmp/claude-501/-Users-john"
    m = "我把结论整理成一份 Markdown 发给你了，路径是 /private/tmp/claude-501/-Users-john"
    assert st.merge(d, m) == (m, 1)


def test_code_symbols_and_indentation():
    d = "def f(x: int = @) -> Listldict]:\n   return Ir for r in x]  #_init_"
    m = "def f(x: int = 0) -> list[dict]:\n    return [r for r in x]  # __init__"
    assert st.merge(d, m)[0] == m


def test_a_line_the_draft_left_out_stays_out():
    # the half line the edge cut: Vision's draft dropped it, the model writes it out
    d = "/telemetry，不要落 Nginx 日志。\n4. 建议路线：先读表。"
    m = "3. 网关抽取来实现：网路日志的记录\n/telemetry，不要落 Nginx 日志。\n4. 建议路线：先读表。"
    assert st.merge(d, m)[0] == d


def test_ideographs_and_cjk_punctuation_stay_the_drafts():
    d = "2. 建议路线：先读表，确实需要变更历史时再批量解析 binlog。"
    m = "2. 建议路线: 先读取，确实需要变更历史时再批量解析 binlog."
    assert st.merge(d, m)[0] == d


def test_nothing_dropped_markdown_or_latex():
    assert st.merge("- 需要用户自己的 API key", "◦ 需要用户的 API key")[0] == "- 需要用户自己的 API key"
    assert st.merge("1. 生产库现状：主库", "1. **生产库现状**：主库")[0] == "1. 生产库现状：主库"
    assert st.merge("DTS AnalyticDB\t¥860/月", "DTS $\\to$ AnalyticDB\t¥860/月")[0] == "DTS AnalyticDB\t¥860/月"
    assert st.merge("DTS AnalyticDB\t¥860/月", "DTS → AnalyticDB\t¥860/月")[0] == "DTS → AnalyticDB\t¥860/月"


def test_the_drafts_spacing_is_its_layout():
    assert st.merge("方案\t成本\t延迟", "方案 成本 延迟")[0] == "方案\t成本\t延迟"


def test_edge_characters_and_dash_style():
    assert st.merge("产库现", "E产库现状")[0] == "产库现"          # half 生 / 状 at the edges
    assert st.merge("10-14 已经有人建了", "10–14 已经有人建了")[0] == "10-14 已经有人建了"


def test_a_joined_paragraph_against_the_screens_wrapping():
    d = "The replica is billed by the hour. If we keep it, the nightly job (etl_nightly_v2) can move off the primary."
    m = "The replica is billed by the hour. If we\nkeep it, the nightly job (etl_nightly_v2) can move off\nthe primary."
    assert st.merge(d, m)[0] == d                     # every word kept, on the draft's one line


def test_fixture_drafts_merge_no_worse():
    """The committed model readings (fixtures/screen_text/paddle/*.txt, PaddleOCR-VL 1.6) merged into the committed
    drafts: never further from the expectation than the draft, and better overall."""
    cases = [json.loads(l) for l in (FIX / "cases.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    tot_d = tot_m = 0.0
    for c in cases:
        draft = (FIX / "drafts" / f"{c['name']}.txt").read_text(encoding="utf-8")
        model = (FIX / "paddle" / f"{c['name']}.txt").read_text(encoding="utf-8")
        e = st._content(c["expected"])
        ed = st._distance(st._content(draft), e) / len(e)
        em = st._distance(st._content(st.merge(draft, model)[0]), e) / len(e)
        assert em <= ed + 1e-9, (c["name"], ed, em)
        tot_d += ed
        tot_m += em
    assert tot_m < tot_d * 0.5


def test_key_symbols_replace_what_vision_read_them_as():
    # Vision reads ⌥⇧ as letters and ideographs; a model that reads the symbols wins there, but never with ideographs
    assert st.merge("4.T个T 截图翻译：拖选后", "4. ⌥⇧T 截图翻译：拖选后")[0] == "4. ⌥⇧T 截图翻译：拖选后"
    assert st.merge("按214 截图，", "按 ⌘⇧4 截图，")[0] == "按 ⌘⇧4 截图，"
    assert st.merge("4.T个T 截图翻译：拖选后", "4. 了解一下 截图翻译：拖选后")[0] == "4.T个T 截图翻译：拖选后"


def test_local_vision_aligns_splash_11455_and_fails_over_in_same_lease(monkeypatch):
    import contextlib
    import homelab_route
    import polish_cloud

    leases = []

    @contextlib.contextmanager
    def fake_lease(**kw):
        leases.append(kw)
        yield {"busy": False, "acquired": True}

    route_resp = {
        "ok": True,
        "source": "mcp",
        "lane": "heavy_reasoning",
        "decision": "local_direct",
        "selected": {
            "nodeId": "m5",
            "engineId": "splash-11455",
            "model": "Qwen4-35B-A3B-oQ4e-mtp",
            "endpoint": "http://127.0.0.1:11455/v1",
            "requireLease": True,
            "estimatedVramGb": 20,
        },
        "candidates": [
            {"nodeId": "m5", "engineId": "splash-11455", "status": "online",
             "model": "Qwen4-35B-A3B-oQ4e-mtp", "endpoint": "http://127.0.0.1:11455/v1"},
            {"nodeId": "m5", "engineId": "omlx-11450", "status": "fallback_ready",
             "model": "Qwen4-35B-A3B-oQ4e-mtp", "endpoint": "http://127.0.0.1:11450/v1"},
        ],
    }
    monkeypatch.setattr(homelab_route, "route", lambda *a, **kw: dict(route_resp))
    monkeypatch.setattr(homelab_route, "acquire_gpu_lease", fake_lease)
    monkeypatch.setattr(homelab_route, "audit_event", lambda ev: None)

    # Case 1: legacy local :11450 config aligns dynamically to Splash :11455 with empty key allowed
    seen = []

    def fake_ok(cfg, msgs, timeout, max_tokens=2048):
        seen.append(cfg["base_url"])
        return {"text": "def f(x: int = 0) -> list[dict]:", "ms": 310, "usage": {}}

    monkeypatch.setattr(polish_cloud, "complete", fake_ok)
    img = str(FIX / "title.png")
    r = st.read_cloud(
        {"provider": "custom-openai", "base_url": "http://127.0.0.1:11450/v1", "model": "Qwen4-35B-A3B-oQ4e-mtp", "key": ""},
        img,
        "def f(x: int = @) -> Listldict]:",
    )
    assert r["ok"] is True
    assert r["local_vision"] is True and r["cloud"] is False
    assert r["engine"] == "splash-11455" and r["engine_failover"] is False
    assert seen == ["http://127.0.0.1:11455/v1"]
    assert len(leases) == 1 and leases[0]["owner"] == "blurt-vision"

    # Case 2: Splash :11455 returns network error -> fails over inside the SAME lease to oMLX :11450
    seen.clear()
    leases.clear()

    def fake_failover(cfg, msgs, timeout, max_tokens=2048):
        seen.append(cfg["base_url"])
        if ":11455" in cfg["base_url"]:
            raise polish_cloud.CloudError("connection refused", "network")
        return {"text": "fallback ok", "ms": 420, "usage": {}}

    monkeypatch.setattr(polish_cloud, "complete", fake_failover)
    r2 = st.read_cloud(
        {"provider": "custom-openai", "base_url": "http://127.0.0.1:11455/v1", "model": "Qwen4-35B-A3B-oQ4e-mtp", "key": ""},
        img,
        None,
    )
    assert r2["ok"] is True and r2["text"] == "fallback ok"
    assert r2["engine"] == "omlx-11450" and r2["engine_failover"] is True
    assert seen == ["http://127.0.0.1:11455/v1", "http://127.0.0.1:11450/v1"]
    assert len(leases) == 1


def test_cloud_vision_privacy_redline_and_outage_fallback_to_splash(monkeypatch):
    import contextlib
    import pytest
    import homelab_route
    import polish_cloud

    @contextlib.contextmanager
    def fake_lease(**kw):
        yield {"busy": False, "acquired": True}

    route_resp = {
        "ok": True, "source": "mcp", "lane": "heavy_reasoning", "decision": "local_direct",
        "selected": {
            "nodeId": "m5", "engineId": "splash-11455",
            "model": "Qwen4-35B-A3B-oQ4e-mtp", "endpoint": "http://127.0.0.1:11455/v1",
            "requireLease": True, "estimatedVramGb": 20,
        },
        "candidates": [],
    }
    monkeypatch.setattr(homelab_route, "route", lambda *a, **kw: dict(route_resp))
    monkeypatch.setattr(homelab_route, "acquire_gpu_lease", fake_lease)
    monkeypatch.setattr(homelab_route, "audit_event", lambda ev: None)

    img = str(FIX / "title.png")
    dashscope_cloud = {
        "provider": "dashscope", "model": "qwen3.6-flash", "vision_model": "qwen3.6-flash",
        "base_url": "https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
        "key": "dummy-key",
    }

    # Case 1: Private app ("WeChat") -> 0 remote calls, routes straight to local Splash :11455
    seen = []

    def fake_local_only(cfg, msgs, timeout, max_tokens=2048):
        seen.append(cfg["base_url"])
        assert "127.0.0.1:11455" in cfg["base_url"]
        return {"text": "private local text", "ms": 280, "usage": {}}

    monkeypatch.setattr(polish_cloud, "complete", fake_local_only)
    r = st.read_cloud(dashscope_cloud, img, None, app="WeChat")
    assert r["ok"] is True and r["privacy_local"] is True and r["local_fallback"] is True
    assert r["cloud"] is False and r["engine"] == "splash-11455"
    assert len(seen) == 1

    # Case 2: Private app when local Splash fails -> fail-closed ("privacy"), never leaks to cloud
    def fake_local_down(cfg, msgs, timeout, max_tokens=2048):
        assert "127.0.0.1" in cfg["base_url"], "must never upload private screenshot to cloud"
        raise polish_cloud.CloudError("down", "network")

    monkeypatch.setattr(polish_cloud, "complete", fake_local_down)
    with pytest.raises(polish_cloud.CloudError) as ei:
        st.read_cloud(dashscope_cloud, img, "验证码 123456", app="Safari")
    assert ei.value.code == "privacy"

    # Case 3: Public app where DashScope returns rate_limited -> transparently falls back to local Splash :11455
    seen.clear()

    def fake_cloud_429(cfg, msgs, timeout, max_tokens=2048):
        seen.append(cfg["base_url"])
        if "aliyuncs.com" in cfg["base_url"]:
            raise polish_cloud.CloudError("429", "rate_limited")
        return {"text": "local fallback after 429", "ms": 340, "usage": {}}

    monkeypatch.setattr(polish_cloud, "complete", fake_cloud_429)
    r3 = st.read_cloud(dashscope_cloud, img, None, app="Safari")
    assert r3["ok"] is True and r3["local_fallback"] is True and r3["cloud_error"] == "rate_limited"
    assert r3["engine"] == "splash-11455" and r3["text"] == "local fallback after 429"
    assert len(seen) == 2 and "127.0.0.1:11455" in seen[1]
