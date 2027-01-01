# /// script
# requires-python = ">=3.10"
# ///
"""Categorized Proper-Noun Gazetteer & Privacy-Gated Online Entity Grounding for Blurt dictation.

Architecture (2-tier, zero prompt bloat):
  1. Local Phonetic Gazetteer (`~/.blurt/dictation/entity_gazetteer.json`, kept separate from `vocabulary.json`):
     - Pre-seeded with high-signal Brands, Tech/AI Products, Universities, and Public Figures/Scholars plus
       common ASR mishearings (`sounds_like`).
     - At polish time, `match_for_dictation(raw, ...)` uses macOS `CFStringTransform` tone-stripped Pinyin
       (`dictation_vocab.sounds_in`) + Latin fuzzy edit-distance (`dictation_vocab.similar`) to return ONLY
       entities whose pronunciation/spelling matches a span actually spoken in `raw` (<= 10 hits, ~1-3 ms).
     - Never dumps hundreds of unrelated entities into ASR or LLM prompts.
  2. Privacy-Gated Online Entity Lookup (`lookup_online_entity` / `enrich_terms`):
     - Queries free public Wikidata (`wbsearchentities`, zh + en) to fetch canonical Chinese/English spellings
       and aliases for newly emerging brands, people, schools, and technical terms, caching them locally in
       `entity_gazetteer.json` so future dictations match at < 3 ms completely offline.
     - Strictly refuses sensitive text or private apps via `cloud_privacy_gate`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import dictation_vocab as vocab

try:
    import cloud_privacy_gate as _privacy_gate
except ImportError:
    _privacy_gate = None

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+-]*")

_CACHE_MTIME: float = -1.0
_CACHE_PATH: str = ""
_CACHE_ENTRIES: list[dict[str, Any]] = []

# Curated seed packs: (term, category, sounds_like)
# Categories: university | tech_brand | brand | person
SEED_ENTITIES: list[tuple[str, str, list[str]]] = [
    # --- Universities & Academia ---
    ("兰卡斯特大学", "university", ["蓝卡斯特大学", "兰卡斯特"]),
    ("兰卡", "university", ["蓝卡"]),
    ("华威大学", "university", ["华为大学"]),
    ("华威", "university", []),
    ("SOAS", "university", ["索阿斯", "so as"]),
    ("伦敦大学亚非学院", "university", []),
    ("港中文", "university", []),
    ("香港中文大学", "university", []),
    ("港科大", "university", []),
    ("香港大学", "university", []),
    ("UCL", "university", ["u c l"]),
    ("LSE", "university", ["l s e"]),
    ("帝国理工", "university", ["IC"]),
    ("KCL", "university", ["k c l"]),
    ("牛津大学", "university", []),
    ("剑桥大学", "university", []),
    ("曼彻斯特大学", "university", ["曼大"]),
    ("爱丁堡大学", "university", []),
    ("布里斯托大学", "university", []),
    ("杜伦大学", "university", []),
    ("伯明翰大学", "university", []),
    ("利兹大学", "university", []),
    ("谢菲尔德大学", "university", []),
    ("南安普顿大学", "university", []),
    ("诺丁汉大学", "university", []),
    ("圣安德鲁斯大学", "university", []),
    ("格拉斯哥大学", "university", []),
    ("斯坦福", "university", ["史丹福"]),
    ("MIT", "university", ["m i t"]),
    ("CMU", "university", ["c m u"]),
    ("伯克利", "university", ["UC Berkeley"]),
    ("哈佛", "university", []),
    ("耶鲁", "university", []),
    ("普林斯顿", "university", []),
    ("哥伦比亚大学", "university", []),
    ("康奈尔", "university", []),
    ("芝加哥大学", "university", []),
    ("新加坡国立大学", "university", ["NUS"]),
    ("南洋理工", "university", ["NTU"]),
    ("新南威尔士大学", "university", ["UNSW"]),
    ("墨尔本大学", "university", []),
    ("复旦大学", "university", []),
    ("上海交大", "university", []),
    ("浙江大学", "university", []),
    ("中科大", "university", []),
    ("南京大学", "university", []),
    ("武汉大学", "university", []),
    ("华中科大", "university", []),
    ("中山大学", "university", []),
    ("哈工大", "university", []),
    ("北航", "university", []),
    ("同济大学", "university", []),
    ("西安交大", "university", []),

    # --- Tech, AI & Homelab Brands / Products ---
    ("OpenAI", "tech_brand", ["open ai", "欧派AI"]),
    ("Anthropic", "tech_brand", ["安索匹克", "安索皮克", "anthropic"]),
    ("Claude", "tech_brand", ["克劳德", "cloud"]),
    ("Claude Code", "tech_brand", ["cloud code", "克劳德代码"]),
    ("DeepMind", "tech_brand", ["deep mind", "深层思维"]),
    ("Gemini", "tech_brand", ["杰米尼", "双子座"]),
    ("Antigravity", "tech_brand", ["AGY", "反重力"]),
    ("DeepSeek", "tech_brand", ["迪普西克", "deep seek", "深度求索"]),
    ("Qwen", "tech_brand", ["千问", "请问", "kwen"]),
    ("通义千问", "tech_brand", ["通义请问", "千问"]),
    ("百炼", "tech_brand", ["白莲", "百联"]),
    ("DashScope", "tech_brand", ["dash scope"]),
    ("面壁智能", "tech_brand", ["面壁"]),
    ("MiniCPM", "tech_brand", ["mini cpm", "mini c p m"]),
    ("豆包", "tech_brand", []),
    ("火山方舟", "tech_brand", ["方舟"]),
    ("Volcengine", "tech_brand", ["火山引擎"]),
    ("阶跃星辰", "tech_brand", ["阶跃"]),
    ("StepFun", "tech_brand", ["step fun"]),
    ("月之暗面", "tech_brand", []),
    ("Kimi", "tech_brand", ["基米"]),
    ("智谱", "tech_brand", ["智普", "GLM"]),
    ("MiniMax", "tech_brand", ["mini max"]),
    ("商汤", "tech_brand", []),
    ("SenseNova", "tech_brand", ["sense nova", "日日新"]),
    ("讯飞星火", "tech_brand", []),
    ("Mistral", "tech_brand", []),
    ("Llama", "tech_brand", ["拉玛"]),
    ("Ollama", "tech_brand", ["欧拉玛", "o llama"]),
    ("vLLM", "tech_brand", ["v l l m"]),
    ("oMLX", "tech_brand", ["o mlx", "omlx"]),
    ("MLX", "tech_brand", ["m l x"]),
    ("Hugging Face", "tech_brand", ["huggingface", "抱抱脸"]),
    ("ModelScope", "tech_brand", ["魔搭", "model scope"]),
    ("Cursor", "tech_brand", ["卡瑟"]),
    ("Windsurf", "tech_brand", ["wind surf"]),
    ("Codex", "tech_brand", ["code x"]),
    ("GitHub", "tech_brand", ["git hub", "给哈"]),
    ("GitLab", "tech_brand", ["git lab", "get lab"]),
    ("Issue", "tech_brand", ["Es", "一休", "伊修", "一宿"]),
    ("PR", "tech_brand", ["p r", "TPR"]),
    ("Cloudflare", "tech_brand", ["cloud flare"]),
    ("Vercel", "tech_brand", ["ver cel"]),
    ("Supabase", "tech_brand", ["supa base"]),
    ("Databricks", "tech_brand", ["data bricks"]),
    ("Docker", "tech_brand", ["刀客"]),
    ("Kubernetes", "tech_brand", ["K8s", "k 8 s"]),
    ("K3s", "tech_brand", ["k 3 s"]),
    ("Tailscale", "tech_brand", ["tail scale", "泰尔斯克"]),
    ("WireGuard", "tech_brand", ["wire guard"]),
    ("OpenWrt", "tech_brand", ["open wrt"]),
    ("iStoreOS", "tech_brand", ["istore os", "爱思特"]),
    ("fnOS", "tech_brand", ["fn os", "飞牛"]),
    ("飞牛", "tech_brand", []),
    ("群晖", "tech_brand", ["Synology"]),
    ("威联通", "tech_brand", ["QNAP"]),
    ("Obsidian", "tech_brand", ["黑曜石", "ob"]),
    ("Notion", "tech_brand", ["浓神", "no tion"]),
    ("Typora", "tech_brand", ["ty pora"]),
    ("Raycast", "tech_brand", ["ray cast"]),
    ("Linear", "tech_brand", []),
    ("Figma", "tech_brand", ["菲格玛"]),
    ("Shadowrocket", "tech_brand", ["Shell Rocket", "小火箭", "shadow rocket"]),
    ("Clash", "tech_brand", []),
    ("Mihomo", "tech_brand", ["mi homo"]),
    ("Surge", "tech_brand", []),
    ("Rime", "tech_brand", ["鼠须管"]),
    ("Blurt", "tech_brand", ["口喷机", "口喷鸡"]),
    ("Orca", "tech_brand", ["奥卡", "ORC"]),
    ("Conductor", "tech_brand", ["康达克特", "Konato"]),
    ("OpenClaw", "tech_brand", ["open claw"]),
    ("sherpa-onnx", "tech_brand", ["sherpa onnx"]),
    ("FunASR", "tech_brand", ["fun asr"]),
    ("Whisper", "tech_brand", []),
    ("NVIDIA", "tech_brand", ["英伟达"]),
    ("Apple Silicon", "tech_brand", []),
    ("Razer", "tech_brand", ["雷蛇"]),
    ("蝰蛇", "tech_brand", ["葵蛇"]),
    ("罗技", "tech_brand", ["Logitech"]),
    ("大疆", "tech_brand", ["DJI"]),
    ("影石", "tech_brand", ["Insta360"]),
    ("拓竹", "tech_brand", ["Bambu Lab"]),
    ("幽灵峡谷", "tech_brand", []),
    ("NucBox", "tech_brand", ["nuc box"]),
    ("铭凡", "tech_brand", ["Minisforum"]),
    ("零刻", "tech_brand", ["Beelink"]),

    # --- Consumer, Finance & Internet Brands ---
    ("小红书", "brand", []),
    ("脉脉", "brand", ["麦麦"]),
    ("雪球", "brand", []),
    ("得物", "brand", ["德物"]),
    ("美图", "brand", []),
    ("淘天", "brand", ["陶天"]),
    ("拼多多", "brand", []),
    ("美团", "brand", []),
    ("哔哩哔哩", "brand", ["B站"]),
    ("知乎", "brand", []),
    ("即刻", "brand", []),
    ("飞书", "brand", []),
    ("钉钉", "brand", []),
    ("同花顺", "brand", ["同花"]),
    ("东方财富", "brand", []),
    ("富途", "brand", ["富图"]),
    ("老虎证券", "brand", []),
    ("瑞幸", "brand", ["瑞兴"]),
    ("霸王茶姬", "brand", []),
    ("喜茶", "brand", []),
    ("山姆", "brand", []),
    ("盒马", "brand", ["河马"]),
    ("胖东来", "brand", []),
    ("蔚来", "brand", ["未来汽车"]),
    ("理想汽车", "brand", []),
    ("小鹏", "brand", []),
    ("极氪", "brand", ["极客汽车", "极克"]),
    ("问界", "brand", ["问戒"]),
    ("特斯拉", "brand", ["Tesla"]),
    ("比亚迪", "brand", ["BYD"]),
    ("保时捷", "brand", []),
    ("始祖鸟", "brand", ["Arc'teryx"]),
    ("萨洛蒙", "brand", ["Salomon"]),
    ("迪卡侬", "brand", ["Decathlon"]),
    ("优衣库", "brand", ["Uniqlo"]),
    ("lululemon", "brand", ["露露乐蒙"]),
    ("昂跑", "brand", ["On Running"]),

    # --- Public Figures, AI Researchers & Scholars ---
    ("Sam Altman", "person", ["奥特曼", "奥尔特曼", "sam altman"]),
    ("Dario Amodei", "person", ["阿莫迪", "dario"]),
    ("Demis Hassabis", "person", ["哈萨比斯"]),
    ("Andrej Karpathy", "person", ["卡帕西", "karpathy"]),
    ("Ilya Sutskever", "person", ["伊利亚", "苏茨克维"]),
    ("Yann LeCun", "person", ["杨立昆", "lecun"]),
    ("Geoffrey Hinton", "person", ["辛顿", "hinton"]),
    ("Jensen Huang", "person", ["黄仁勋", "老黄"]),
    ("黄仁勋", "person", ["黄人勋"]),
    ("Elon Musk", "person", ["马斯克"]),
    ("Tim Cook", "person", ["库克"]),
    ("梁文锋", "person", ["梁文峰", "梁文风"]),
    ("杨植麟", "person", ["杨植林", "杨志林"]),
    ("雷军", "person", []),
    ("张一鸣", "person", []),
    ("马化腾", "person", []),
    ("任正非", "person", []),
    ("余承东", "person", []),
    ("李彦宏", "person", []),
    ("周鸿祎", "person", ["周鸿伟"]),
    ("罗永浩", "person", []),
    ("何同学", "person", []),
    ("影视飓风", "person", []),
    ("李大海", "person", []),
    ("刘知远", "person", ["刘志远"]),
    ("孙茂松", "person", []),
    ("林俊旸", "person", ["林俊阳", "林俊扬"]),
    ("吴恩达", "person", ["Andrew Ng"]),
    ("李飞飞", "person", ["Fei-Fei Li"]),
    ("克林特·伊斯特伍德", "person", ["克林特医生特伍德", "伊斯特伍德", "Clint Eastwood"]),
    ("克里斯托弗·诺兰", "person", ["诺兰", "Nolan"]),
    ("马林诺夫斯基", "person", ["Malinowski"]),
    ("克利福德·格尔茨", "person", ["格尔茨", "Geertz"]),
    ("列维-斯特劳斯", "person", ["斯特劳斯", "Levi-Strauss"]),
    ("布迪厄", "person", ["布尔迪厄", "Bourdieu"]),
    ("米歇尔·福柯", "person", ["福柯", "Foucault"]),
    ("马克斯·韦伯", "person", ["韦伯", "Weber"]),
    ("涂尔干", "person", ["杜尔凯姆", "Durkheim"]),
    ("费孝通", "person", []),
    ("项飙", "person", ["项彪"]),
]


def blurt_home() -> Path:
    return Path(os.environ.get("BLURT_HOME") or (Path.home() / ".blurt"))


def gazetteer_path() -> Path:
    return blurt_home() / "dictation" / "entity_gazetteer.json"


def _seed_entries() -> list[dict[str, Any]]:
    return [
        {"term": term, "category": cat, "sounds_like": list(aliases), "source": "seed"}
        for term, cat, aliases in SEED_ENTITIES
    ]


def ensure_gazetteer(path: Path | None = None) -> Path:
    """Create or upgrade `~/.blurt/dictation/entity_gazetteer.json` with seed entities while keeping custom/web ones."""
    p = path or gazetteer_path()
    existing_entries: list[dict[str, Any]] = []
    if p.is_file():
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(doc, dict) and isinstance(doc.get("entities"), list):
                existing_entries = [e for e in doc["entities"] if isinstance(e, dict) and e.get("term")]
        except (OSError, ValueError):
            existing_entries = []

    by_key: dict[str, dict[str, Any]] = {}
    for e in existing_entries:
        by_key[str(e["term"]).strip().lower()] = e

    changed = not p.is_file()
    for se in _seed_entries():
        k = se["term"].lower()
        if k not in by_key:
            by_key[k] = se
            changed = True
        else:
            # Merge any new seed sounds_like aliases without losing custom ones
            cur_sl = list(by_key[k].get("sounds_like") or [])
            for alias in se["sounds_like"]:
                if alias not in cur_sl:
                    cur_sl.append(alias)
                    changed = True
            by_key[k]["sounds_like"] = cur_sl
            if not by_key[k].get("category"):
                by_key[k]["category"] = se["category"]
                changed = True

    if changed:
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": 1,
            "updated": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "entities": list(by_key.values()),
        }
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, p)
    return p


def load_gazetteer(path: Path | None = None) -> list[dict[str, Any]]:
    global _CACHE_MTIME, _CACHE_PATH, _CACHE_ENTRIES
    p = path or gazetteer_path()
    if not p.is_file():
        if path is None:
            try:
                ensure_gazetteer(p)
            except OSError:
                return _seed_entries()
        else:
            return _seed_entries()
    try:
        st = p.stat()
        if str(p) == _CACHE_PATH and st.st_mtime == _CACHE_MTIME and _CACHE_ENTRIES:
            return _CACHE_ENTRIES
        doc = json.loads(p.read_text(encoding="utf-8"))
        entries = [e for e in (doc.get("entities") or []) if isinstance(e, dict) and e.get("term")]
        _CACHE_PATH = str(p)
        _CACHE_MTIME = st.st_mtime
        _CACHE_ENTRIES = entries
        return entries
    except (OSError, ValueError):
        return _seed_entries()


def _alias_matches_raw(alias: str, raw: str, low_raw: str, raw_words: list[str]) -> bool:
    al = alias.strip()
    if not al:
        return False
    low_al = al.lower()
    if _CJK_RE.search(al):
        return (low_al in low_raw) or bool(len(al) >= 2 and vocab.sounds_in(al, raw))
    # Short ASCII aliases (<= 3 chars like "Es", "IC", "PR", "OB") require whole-word token match to avoid false hits
    if len(low_al) <= 3:
        return low_al in raw_words
    return low_al in low_raw


def match_for_dictation(
    raw: str,
    context: str = "",
    *,
    existing_terms: list[str] | None = None,
    limit: int = 10,
    path: Path | None = None,
) -> list[dict[str, Any]]:
    """Return ONLY gazetteer entities whose pronunciation/spelling matches a span spoken in `raw`."""
    raw = (raw or "").strip()
    if not raw or limit <= 0:
        return []
    entries = load_gazetteer(path)
    low_raw = raw.lower()
    low_ctx = (context or "").lower()
    raw_words = [w.lower() for w in _WORD_RE.findall(raw)]
    existing_low = {str(t).strip().lower() for t in (existing_terms or []) if str(t).strip()}

    scored: list[tuple[int, int, dict[str, Any]]] = []
    for ent in entries:
        term = str(ent.get("term") or "").strip()
        if not term:
            continue
        k = term.lower()
        aliases = [str(a).strip() for a in (ent.get("sounds_like") or []) if str(a).strip()]

        score = 0
        # 1. Explicit alias / sounds_like match in raw (strongest signal: e.g. Es -> Issue, 蓝卡 -> 兰卡)
        if any(_alias_matches_raw(a, raw, low_raw, raw_words) for a in aliases):
            score += 10
        # 2. Exact term already present (useful when case/spacing needs preservation)
        if len(k) <= 3 and not _CJK_RE.search(k):
            if k in raw_words:
                score += 4
        elif k in low_raw:
            score += 4
        # 3. Phonetic Pinyin match for CJK proper nouns (e.g. 蓝卡斯特 -> 兰卡斯特大学, 杨植林 -> 杨植麟, 项彪 -> 项飙)
        elif _CJK_RE.search(term) and len(term) >= 2 and vocab.sounds_in(term, raw):
            score += 8
        # 4. Fuzzy Latin edit-distance / consonant skeleton match (e.g. Antropic -> Anthropic)
        elif not _CJK_RE.search(term) and len(k) >= 4 and any(len(w) >= 4 and vocab.similar(w, k) for w in raw_words):
            score += 6

        if score <= 0:
            continue
        if k in low_ctx:
            score += 2
        if k in existing_low:
            # Already in caller's Words:, keep only if alias matched strongly so sounds_like still helps
            if score < 10:
                continue
        scored.append((score, len(term), ent))

    scored.sort(key=lambda x: (-x[0], -x[1], x[2]["term"]))
    return [ent for _, _, ent in scored[:limit]]


def lookup_online_entity(
    query: str,
    *,
    language: str = "zh",
    timeout: float = 2.5,
    app: str = "",
) -> list[dict[str, Any]]:
    """Privacy-gated public Wikidata entity search (no API key) returning canonical zh/en labels & aliases."""
    q = (query or "").strip()
    if not (2 <= len(q) <= 40):
        return []
    if _privacy_gate is not None:
        if app and _privacy_gate.is_blocked_app(app):
            return []
        if _privacy_gate.contains_sensitive_text(q):
            return []

    params = urllib.parse.urlencode({
        "action": "wbsearchentities",
        "search": q,
        "language": language,
        "uselang": language,
        "format": "json",
        "limit": 5,
    })
    url = f"https://www.wikidata.org/w/api.php?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "BlurtEntityGrounding/1.0 (local personal IME)"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except (OSError, ValueError, urllib.error.URLError):
        return []

    results: list[dict[str, Any]] = []
    for item in data.get("search") or []:
        label = str(item.get("label") or "").strip()
        if not label:
            continue
        desc = str(item.get("description") or "").strip()
        aliases = [str(a).strip() for a in (item.get("aliases") or []) if str(a).strip() and str(a).strip() != label]
        results.append({
            "qid": str(item.get("id") or ""),
            "term": label,
            "description": desc,
            "aliases": aliases[:5],
        })
    return results


def add_entities(
    items: list[dict[str, Any]],
    *,
    path: Path | None = None,
    source: str = "web",
) -> dict[str, Any]:
    """Merge new proper-noun entities into `~/.blurt/dictation/entity_gazetteer.json`."""
    p = ensure_gazetteer(path)
    doc = json.loads(p.read_text(encoding="utf-8"))
    entities = doc.setdefault("entities", [])
    by_key = {str(e.get("term") or "").strip().lower(): e for e in entities if isinstance(e, dict)}

    added: list[str] = []
    updated: list[str] = []
    for item in items:
        term = str(item.get("term") or "").strip()
        if not (2 <= len(term) <= 40):
            continue
        cat = str(item.get("category") or "entity").strip()
        aliases = [str(a).strip() for a in (item.get("sounds_like") or item.get("aliases") or []) if str(a).strip() and str(a).strip() != term]
        k = term.lower()
        if k not in by_key:
            ent = {"term": term, "category": cat, "sounds_like": aliases[:8], "source": source}
            entities.append(ent)
            by_key[k] = ent
            added.append(term)
        else:
            cur = by_key[k].setdefault("sounds_like", [])
            new_a = [a for a in aliases if a not in cur]
            if new_a:
                cur.extend(new_a[:4])
                updated.append(term)

    if added or updated:
        doc["updated"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, p)
        global _CACHE_MTIME
        _CACHE_MTIME = -1.0

    return {"ok": True, "path": str(p), "added": added, "updated": updated, "total": len(entities)}


def enrich_queries_online(
    queries: list[str],
    *,
    category: str = "entity",
    path: Path | None = None,
) -> dict[str, Any]:
    """Query Wikidata for a list of entity names and cache verified canonical spellings locally."""
    collected: list[dict[str, Any]] = []
    for q in queries:
        hits = lookup_online_entity(q, language="zh")
        if not hits:
            hits = lookup_online_entity(q, language="en")
        if hits:
            top = hits[0]
            aliases = list(top.get("aliases") or [])
            if q.strip() and q.strip() != top["term"] and q.strip() not in aliases:
                aliases.append(q.strip())
            collected.append({"term": top["term"], "category": category, "aliases": aliases})
    res = add_entities(collected, path=path, source="wikidata")
    res["queried"] = len(queries)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Blurt Proper-Noun Gazetteer & Online Entity Grounding")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", help="Initialize/upgrade local entity_gazetteer.json with curated seed packs")
    m = sub.add_parser("match", help="Test phonetic entity matching on a dictation sentence")
    m.add_argument("text")
    m.add_argument("--context", default="")
    lk = sub.add_parser("lookup", help="Privacy-gated Wikidata online entity lookup (and optionally --save)")
    lk.add_argument("queries", nargs="+")
    lk.add_argument("--category", default="entity")
    lk.add_argument("--save", action="store_true")
    args = ap.parse_args()

    if args.cmd == "init":
        p = ensure_gazetteer()
        entries = load_gazetteer(p)
        cats: dict[str, int] = {}
        for e in entries:
            c = str(e.get("category") or "entity")
            cats[c] = cats.get(c, 0) + 1
        print(json.dumps({"ok": True, "path": str(p), "total": len(entries), "categories": cats}, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "match":
        hits = match_for_dictation(args.text, args.context)
        print(json.dumps({"ok": True, "hits": hits}, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "lookup":
        if args.save:
            print(json.dumps(enrich_queries_online(args.queries, category=args.category), ensure_ascii=False, indent=2))
        else:
            out = {q: lookup_online_entity(q) for q in args.queries}
            print(json.dumps({"ok": True, "results": out}, ensure_ascii=False, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
