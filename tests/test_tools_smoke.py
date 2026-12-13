"""Lightweight smoke & security tests for local HTTP servers and repository tooling."""
import importlib.util
import py_compile
import socket
import threading
import urllib.error
import urllib.request
from http.server import HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_python_tooling_compiles_cleanly():
    scripts = [
        ROOT / "tools" / "bench_x86.py",
        ROOT / "tools" / "smoke_test_wheel.py",
        ROOT / "tools" / "pgo_workload.py",
        ROOT / "tools" / "results_page.py",
        ROOT / "playground" / "play.py",
        ROOT / "playground" / "lab.py",
        ROOT / "demo" / "server.py",
        ROOT / "validate" / "paired_search.py",
    ]
    for path in scripts:
        py_compile.compile(str(path), doraise=True)


def test_playground_and_demo_http_security_guards():
    import sys

    sys.path.insert(0, str(ROOT / "playground"))
    try:
        play = _load_module(ROOT / "playground" / "play.py", "vindex_test_play")
        lab = _load_module(ROOT / "playground" / "lab.py", "vindex_test_lab")
    finally:
        sys.path.remove(str(ROOT / "playground"))

    # Path traversal rejected by check_name
    for bad in ["../etc/passwd", "a/b", "", ".hidden", "foo\\bar"]:
        with pytest.raises(ValueError):
            lab.check_name(bad)
    assert lab.check_name("glove-200-cosine") == "glove-200-cosine"

    # Spin up playground handler on an ephemeral localhost port
    srv = HTTPServer(("127.0.0.1", 0), play.handler(play.Job(), 0))
    port = srv.server_address[1]
    srv.RequestHandlerClass = play.handler(play.Job(), port)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        # DNS rebinding Host rejected
        req_bad_host = urllib.request.Request(f"{base}/api/job", headers={"Host": "evil.example:80"})
        with pytest.raises(urllib.error.HTTPError) as e_host:
            urllib.request.urlopen(req_bad_host, timeout=5)
        assert e_host.value.code == 403

        # Missing X-Playground header rejected on POST and /api/question
        req_no_hdr = urllib.request.Request(f"{base}/api/build", data=b'{"name":"glove-200-cosine"}', method="POST")
        with pytest.raises(urllib.error.HTTPError) as e_post:
            urllib.request.urlopen(req_no_hdr, timeout=5)
        assert e_post.value.code == 403

        # Falsy threads=0 rejected with 400 (not coerced to None or 1)
        req_zero = urllib.request.Request(
            f"{base}/api/search",
            data=b'{"name":"glove-200-cosine","threads":0}',
            headers={"X-Playground": "1", "Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as e_zero:
            urllib.request.urlopen(req_zero, timeout=5)
        assert e_zero.value.code == 400

        # Non-object JSON body rejected with 400 (not 500 AttributeError)
        req_list = urllib.request.Request(
            f"{base}/api/search",
            data=b"[1,2,3]",
            headers={"X-Playground": "1", "Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as e_list:
            urllib.request.urlopen(req_list, timeout=5)
        assert e_list.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()

    # Demo server requires X-Demo: 1 on /search and rejects bad Host
    demo_mod = _load_module(ROOT / "demo" / "server.py", "vindex_test_demo")

    class _FakeDemo:
        info = {"items": 1, "dim": 4}

        def search(self, q, numbers):
            return {"q": q, "numbers": numbers}

    dsrv = HTTPServer(("127.0.0.1", 0), demo_mod.handler(_FakeDemo(), 0))
    dport = dsrv.server_address[1]
    dsrv.RequestHandlerClass = demo_mod.handler(_FakeDemo(), dport)
    dt = threading.Thread(target=dsrv.serve_forever, daemon=True)
    dt.start()
    try:
        dbase = f"http://127.0.0.1:{dport}"
        # DNS rebinding Host rejected on demo server too
        req_demo_host = urllib.request.Request(
            f"{dbase}/search?q=hello", headers={"Host": "evil.example:80", "X-Demo": "1"}
        )
        with pytest.raises(urllib.error.HTTPError) as e_demo_host:
            urllib.request.urlopen(req_demo_host, timeout=5)
        assert e_demo_host.value.code == 403

        with pytest.raises(urllib.error.HTTPError) as e_demo:
            urllib.request.urlopen(f"{dbase}/search?q=hello", timeout=5)
        assert e_demo.value.code == 403

        ok_req = urllib.request.Request(f"{dbase}/search?q=hello", headers={"X-Demo": "1"})
        with urllib.request.urlopen(ok_req, timeout=5) as resp:
            assert resp.status == 200
    finally:
        dsrv.shutdown()
        dsrv.server_close()

    # Local dev servers must bind strictly to 127.0.0.1 (never 0.0.0.0).
    for srv_file in (ROOT / "playground" / "play.py", ROOT / "demo" / "server.py"):
        src = srv_file.read_text(encoding="utf-8")
        assert 'ThreadingHTTPServer(("127.0.0.1"' in src, f"{srv_file} must bind strictly to 127.0.0.1"
        assert "0.0.0.0" not in src, f"{srv_file} must not bind to 0.0.0.0"
    assert socket.gethostname()  # keep socket import exercised if needed


def test_unsafe_code_allowlist_and_sealed_api_surface():
    """Enforce SECURITY.md unsafe_code containment and sealed pub(crate) internals in CI."""
    import re

    # 1. Python binding crate must forbid unsafe code globally.
    py_lib = (ROOT / "crates" / "vindex-py" / "src" / "lib.rs").read_text(encoding="utf-8")
    assert "#![forbid(unsafe_code)]" in py_lib
    for rs in (ROOT / "crates" / "vindex-py" / "src").glob("*.rs"):
        text = rs.read_text(encoding="utf-8")
        assert "allow(unsafe_code)" not in text, f"unexpected allow(unsafe_code) in {rs}"

    # 2. Core crate denies unsafe_code globally; only the audited allowlist may opt in.
    core_src = ROOT / "crates" / "vindex" / "src"
    core_lib = (core_src / "lib.rs").read_text(encoding="utf-8")
    assert "#![deny(unsafe_code)]" in core_lib
    allowed_unsafe_files = {"codes.rs", "metric.rs", "prefetch.rs", "store.rs", "buckets.rs", "pod.rs"}
    found_allow = {
        rs.name
        for rs in core_src.glob("*.rs")
        if "allow(unsafe_code)" in rs.read_text(encoding="utf-8")
    }
    assert found_allow <= allowed_unsafe_files, (
        f"non-allowlisted files contain allow(unsafe_code): {sorted(found_allow - allowed_unsafe_files)}"
    )

    # 3. Only research/internal modules may be declared `pub mod` in crates/vindex/src/lib.rs.
    pub_mods = set(re.findall(r"^\s*pub\s+mod\s+([a-zA-Z0-9_]+)\b", core_lib, flags=re.MULTILINE))
    assert pub_mods <= {"buckets", "debug", "__internal"}, (
        f"unexpected public modules exposed in crates/vindex/src/lib.rs: {sorted(pub_mods)}"
    )

    # 4. Top-level `use std::os::unix` imports must be gated with #[cfg(unix)] for cross-platform builds.
    for rs in (ROOT / "crates" / "vindex").rglob("*.rs"):
        lines = rs.read_text(encoding="utf-8").splitlines()
        for idx, line in enumerate(lines):
            if re.match(r"^use\s+std::os::unix\b", line):
                prev = lines[idx - 1].strip() if idx > 0 else ""
                assert "#[cfg(unix)]" in prev, (
                    f"{rs.relative_to(ROOT)}:{idx + 1} has unguarded top-level `use std::os::unix`"
                )


def test_markdown_relative_links_exist():
    """Verify local relative file links in active markdown docs point to existing files."""
    import re

    docs = [p for p in [ROOT / "README.md", ROOT / "SECURITY.md", ROOT / "ARCHITECTURE.md",
                        ROOT / "CHANGELOG.md", ROOT / "playground" / "README.md", ROOT / "demo" / "README.md"]
            if p.exists()]
    if (ROOT / "docs").exists():
        docs.extend(p for p in (ROOT / "docs").glob("*.md") if p.is_file())
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    broken = []
    for doc in docs:
        text = doc.read_text(encoding="utf-8")
        for target in link_re.findall(text):
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path_part = target.split("#", 1)[0].strip()
            if not path_part:
                continue
            resolved = (doc.parent / path_part).resolve()
            if not resolved.exists():
                broken.append(f"{doc.relative_to(ROOT)} -> {target}")
    assert not broken, "broken relative markdown links:\n" + "\n".join(broken)


def test_every_simd_kernel_has_direct_oracle_test():
    """Fail CI if any #[target_feature] SIMD kernel in crates/vindex/src/ lacks a direct call in unit tests."""
    import re

    # Find every `#[target_feature(...)]` followed (ignoring sibling attributes) by a function signature.
    tf_fn_re = re.compile(
        r"#\[target_feature\([^\)]*\)\]\s*(?:#\[[^\]]*\]\s*)*(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?fn\s+([a-zA-Z0-9_]+)\b"
    )
    # Internal single-caller helpers tested through their enclosing kernel.
    internal_helpers = {"hsum_i32_avx512", "hsum_i32_avx2", "byte_dot_blocks"}
    missing = []
    for rs in sorted((ROOT / "crates" / "vindex" / "src").glob("*.rs")):
        text = rs.read_text(encoding="utf-8")
        split = text.split("#[cfg(test)]", 1)
        prod_src = split[0]
        kernels = [name for name in tf_fn_re.findall(prod_src) if name not in internal_helpers]
        if not kernels:
            continue
        assert len(split) == 2, f"{rs.relative_to(ROOT)} defines #[target_feature] kernels without #[cfg(test)]"
        # Strip line comments and quoted strings so comments/messages cannot satisfy coverage.
        test_code = re.sub(r"//.*", "", split[1])
        test_code = re.sub(r'"(?:\\.|[^"\\])*"', '""', test_code)
        for name in kernels:
            if re.search(rf"\b{re.escape(name)}\s*(?:::<|\()", test_code) is None:
                missing.append(f"{rs.relative_to(ROOT)}: {name}")
    assert not missing, "SIMD kernels missing direct call in #[cfg(test)] oracle:\n" + "\n".join(missing)


def test_markdown_no_paired_single_tilde_strikethrough():
    """Prevent unintended GFM single-tilde strikethrough (~...~) in active markdown docs."""
    import re

    docs = [p for p in [ROOT / "README.md", ROOT / "SECURITY.md", ROOT / "ARCHITECTURE.md",
                        ROOT / "CHANGELOG.md", ROOT / "playground" / "README.md", ROOT / "demo" / "README.md"]
            if p.exists()]
    if (ROOT / "docs").exists():
        docs.extend(p for p in (ROOT / "docs").glob("*.md") if p.is_file())
    # GFM single-tilde strikethrough requires non-whitespace immediately inside the delimiters.
    gfm_tilde_re = re.compile(r"(?<!~)~(?!~|\s)[^~]*?(?<!\s)~(?!~)")
    bad = []
    for doc in docs:
        fence_char = None
        fence_len = 0
        para_lines: list[tuple[int, str]] = []

        def flush_para():
            if not para_lines:
                return
            joined = " ".join(text for _, text in para_lines)
            # Strip inline code spans and escaped tildes before checking prose.
            cleaned = re.sub(r"`[^`]*`", "CODE", joined).replace(r"\~", "")
            if gfm_tilde_re.search(cleaned):
                bad.append(f"{doc.relative_to(ROOT)}:{para_lines[0][0]}: {joined.strip()[:120]}")
            para_lines.clear()

        for lineno, raw in enumerate(doc.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = raw.lstrip()
            m_fence = re.match(r"^(`{3,}|~{3,})", stripped)
            if m_fence:
                flush_para()
                tok = m_fence.group(1)
                if fence_char is None:
                    fence_char, fence_len = tok[0], len(tok)
                elif tok[0] == fence_char and len(tok) >= fence_len and stripped[len(tok):].strip() == "":
                    fence_char, fence_len = None, 0
                continue
            if fence_char is not None:
                continue
            if not stripped or stripped.startswith(("#", "|", ">", "-", "*", "+")):
                flush_para()
                if stripped:
                    para_lines.append((lineno, stripped))
                    if stripped.startswith(("#", "|")):
                        flush_para()
            else:
                para_lines.append((lineno, stripped))
        flush_para()
    assert not bad, "Unintended GFM single-tilde strikethrough (~...~) found:\n" + "\n".join(bad)
