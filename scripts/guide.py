#!/usr/bin/env python3
"""从项目讲义生成单文件离线读本。只在构建时用 Edge 排版 Mermaid 与 KaTeX。"""

import argparse
import base64
import hashlib
import html
import json
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from urllib.parse import quote, unquote

from fetch import ROOT, check, download
from lab import lesson_command
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name
from pygments.util import ClassNotFound

CACHE = ROOT / ".local/guide"
TEMPLATES = ROOT / "scripts/guide"
WHEEL = "mistune-3.1.3-py3-none-any.whl"
ASSETS = {
    WHEEL: (
        "https://files.pythonhosted.org/packages/01/4d/23c4e4f09da849e127e9f123241946c23c1e30f45a88366879e064211815/"
        + WHEEL,
        "1a32314113cff28aa6432e99e522677c8587fd83e3d51c29b82a52409c842bd9",
    ),
    "mermaid.tgz": (
        "https://registry.npmjs.org/mermaid/-/mermaid-11.12.2.tgz",
        "c4ab1840638b1735135090c667382e89cc353b46b56761514a3d0a8a80963832",
    ),
    "katex.tgz": (
        "https://registry.npmjs.org/katex/-/katex-0.16.22.tgz",
        "e9e0d167db3175481cbadaff38e8d90b130f6a3ddb451a47e43c577fd511f365",
    ),
}


def require(ok, error):
    if not ok:
        raise ValueError(error)


def dependencies(fetch):
    for name, (url, digest) in ASSETS.items():
        path = CACHE / name
        if fetch:
            download(url, path, digest)
        else:
            require(path.is_file(), f"missing {name}, first run with --fetch")
            check(path, digest)
    sys.path.insert(0, str(CACHE / WHEEL))
    import mistune

    require(
        mistune.__version__ == "3.1.3" and str(CACHE / WHEEL) in mistune.__file__,
        "unexpected Markdown parser",
    )
    return mistune


def windows(path):
    return subprocess.check_output(
        ["wslpath", "-w", str(path.resolve())], text=True
    ).strip()


def js_literal(obj):
    return (
        json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
    )


def typeset(items, edge, temp_root):
    # 手册只嵌入排版结果。两个较大的 JS 依赖留在本地构建缓存，不进入交付的页面。
    with tempfile.TemporaryDirectory(dir=temp_root, prefix=".aspec-guide-") as scratch:
        folder = Path(scratch)
        for name in ["mermaid", "katex"]:
            with tarfile.open(CACHE / (name + ".tgz")) as tar:
                data = tar.extractfile(f"package/dist/{name}.min.js").read()
            (folder / (name + ".js")).write_bytes(data)
        job = folder / "typeset.html"
        template = (TEMPLATES / "typeset.html").read_text()
        job.write_text(template.replace("/*INPUT*/", js_literal(items)))
        proc = subprocess.run(
            [
                str(edge),
                "--headless",
                "--disable-gpu",
                "--disable-background-networking",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-sync",
                "--disable-extensions",
                "--disable-component-update",
                "--no-pings",
                "--hide-scrollbars",
                "--force-device-scale-factor=1",
                "--window-size=1500,950",
                "--user-data-dir=" + windows(folder / "profile"),
                "--virtual-time-budget=30000",
                "--dump-dom",
                "file:///" + quote(windows(job).replace(chr(92), "/"), safe=":/"),
            ],
            check=False,
            capture_output=True,
            timeout=140,
        )
        payload = re.search(rb'<pre id="result">([0-9a-zA-Z+/=]+)</pre>', proc.stdout)
        require(proc.returncode == 0 and payload, ("typesetting", proc.stderr[-300:]))
        out = json.loads(base64.b64decode(payload[1]))
        require(not out.get("errors"), out.get("errors"))
        require(len(out["data"]) == len(items), "typesetting job count")
        return out["data"]


def code_html(raw, lang):
    if not lang:
        return html.escape(raw)
    try:
        lexer = get_lexer_by_name(lang, stripnl=False, ensurenl=False)
    except ClassNotFound:
        return html.escape(raw)
    output = highlight(raw, lexer, HtmlFormatter(nowrap=True))
    require(
        html.unescape(re.sub("<[^>]*>", "", output)).rstrip("\n") == raw.rstrip("\n"),
        "syntax highlighting changed text",
    )
    return output


def source_path(path):
    file = path.relative_to(ROOT)
    allowed = {
        "src",
        "include",
        "apps",
        "configs",
        "tests",
        "experiments",
        "scripts",
        "python",
        "benchmarks",
        ".github",
    }
    require(
        file.parts[0] in allowed
        or file.parts[:2] == ("docs", "evidence")
        or file.name
        in {
            "CMakeLists.txt",
            "CMakePresets.json",
            "AdaptiveSpec.code-workspace",
            "requirements.lock",
            "requirements-rocm.lock",
        },
        str(file),
    )
    require(
        file.suffix
        in {
            ".cpp",
            ".hpp",
            ".py",
            ".cuh",
            ".sh",
            ".ps1",
            ".json",
            ".code-workspace",
            ".yml",
            ".lock",
            ".csv",
            ".txt",
        }
        or file.name == "SHA256SUMS",
        file.name,
    )
    return str(file)


def collect(parser, docs):
    pages = {}
    pending = []
    sources = {}
    figures = {}
    keys = {p: p.stem[:2] if re.match(r"^\d\d-", p.stem) else p.stem for p in docs}
    require(len(set(keys.values())) == len(docs), "ambiguous document")

    def enqueue(kind, body):
        i = len(pending)
        pending.append({"doc": keys[current], "kind": kind, "body": body})
        return f"@@TYPESCRIPT{i}@@"

    class Reader(parser.HTMLRenderer):
        def local(self, url):
            file = (current.parent / unquote(url.split("#")[0])).resolve()
            require(file.is_relative_to(ROOT) and file.is_file(), (current.name, url))
            return file

        def link(self, text, url, title=None):
            if url.startswith("https://"):
                return f'<a class="external" target="_blank" rel="noreferrer noopener" href="{html.escape(url, quote=True)}">{text}</a>'
            path = self.local(url)
            # 归档目录只存在于仓库中，单文件读本保留查找路径。
            if path == ROOT / "delivery/README.md":
                return f"<span>{text}（仓库内 <code>delivery/README.md</code>）</span>"
            if path in keys:
                return f'<a href="#{keys[path]}">{text}</a>'
            name = source_path(path)
            if name not in sources:
                raw = path.read_text()
                lang = {
                    ".cpp": "cpp",
                    ".hpp": "cpp",
                    ".cuh": "cpp",
                    ".py": "python",
                    ".yml": "yaml",
                    ".json": "json",
                    ".code-workspace": "json",
                    ".sh": "bash",
                    ".ps1": "powershell",
                }.get(path.suffix)
                sources[name] = code_html(raw, lang)
            return f'<a class="source" href="#src/{quote(name)}">{text}</a>'

        def paragraph(self, text):
            if text.startswith("<figure>") and text.endswith("</figure>"):
                return text + "\n"
            return super().paragraph(text)

        def image(self, text, url, title=None):
            path = self.local(url)
            require(
                path.suffix == ".png" and path.is_relative_to(ROOT / "docs/evidence"),
                url,
            )
            name = str(path.relative_to(ROOT))
            figures[name] = (
                "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
            )
            return f'<figure><button class="zoom" data-chart="{html.escape(name)}"><img alt="{html.escape(text)}"></button><figcaption>{html.escape(text)}</figcaption></figure>'

        def block_code(self, code, info=None):
            lang = (info or "").strip()
            if lang == "mermaid":
                return enqueue("diagram", code)
            return f'<div class="example"><div class="codebar"><span>{html.escape(lang or "text")}</span><button data-copy>复制</button></div><pre class="hl"><code>{code_html(code, lang)}</code></pre></div>'

        def heading(self, text, level, **attrs):
            if level == 1:
                return ""
            return f"<h{level}>{text}</h{level}>"

    md = parser.create_markdown(
        escape=True,
        renderer=Reader(escape=True),
        plugins=["table", "math", "strikethrough", "task_lists"],
    )
    md.renderer.register("inline_math", lambda renderer, s: enqueue("math", s))
    md.renderer.register("block_math", lambda renderer, s: enqueue("block", s))
    for current in docs:
        key = keys[current]
        raw = current.read_text()
        title = raw.splitlines()[0].strip().removeprefix("# ").strip()
        if key.isdigit():
            title = title[2:].strip()
        if key == "README":
            title = "项目使用说明"
        if key == "AGENTS":
            title = "本地开发约定"
        body = (
            md(raw)
            .replace("<table>", '<div class="wide"><table>')
            .replace("</table>", "</table></div>")
        )
        item = {"title": title, "file": str(current.relative_to(ROOT)), "html": body}
        if key.isdigit():
            symbol, cmd = lesson_command(raw)
            item.update(symbol=symbol, tests=cmd[1].split("=")[1])
        pages[key] = item
    return pages, sources, figures, pending


def media(data):
    require(data.startswith("<svg") and 'viewBox="' in data, "invalid Mermaid result")
    require(
        not re.search(
            r"(?i)<(?:script|iframe|foreignobject)\b|\son\w+=|href=(?![\"']#)|@import",
            data,
        ),
        "external diagram content",
    )
    width = float(re.search(r'viewBox="[^ ]+ [^ ]+ ([^ ]+) ', data)[1])
    return {
        "src": "data:image/svg+xml;base64," + base64.b64encode(data.encode()).decode(),
        "width": round(width),
    }


def compose(pages, sources, charts, jobs, edge, tmp):
    # 移动版给 LR 链额外生成纵向排版。原方向图和各节点、边的定义全部保留。
    variants = {}
    requests = list(jobs)
    for i, item in enumerate(jobs):
        if item["kind"] == "diagram" and item["body"].startswith("flowchart LR"):
            variants[i] = len(requests)
            requests.append(
                dict(item, body=item["body"].replace("flowchart LR", "flowchart TD", 1))
            )
    rendered = typeset(requests, edge, tmp)
    diagrams = {}
    for i, job in enumerate(jobs):
        part = rendered[i]
        article = pages[job["doc"]]
        if job["kind"] == "diagram":
            key = str(i)
            diagrams[key] = {"normal": media(part), "raw": job["body"]}
            other = ""
            if i in variants:
                diagrams[key]["vertical"] = media(rendered[variants[i]])
                other = '<button type="button" class="direction">切换方向</button>'
            part = (
                f'<figure class="flow" data-flow="{i}"><div class="diagram"><button type="button" class="zoom"><img alt="{html.escape(article["title"])}流程图"></button></div>'
                f'<figcaption><span>图解 · 可放大</span><span>{other}<button type="button" class="mermaid-code">查看图源</button></span></figcaption></figure>'
            )
        else:
            require("<math " in part and "<script" not in part, "invalid math")
            if job["kind"] == "block":
                part = '<div class="formula">' + part + "</div>"
        article["html"] = article["html"].replace(f"@@TYPESCRIPT{i}@@", part)
    require(
        all("@@TYPESCRIPT" not in x["html"] for x in pages.values()),
        "typesetting not complete",
    )
    # 只允许脚本模板里维护的控件逻辑。所有项目文本用 JSON 转义后置入数据节点。
    payload = {
        "pages": pages,
        "sources": sources,
        "charts": charts,
        "diagrams": diagrams,
    }
    page = (TEMPLATES / "index.html").read_text()
    for name, value in [
        ("STYLE", (TEMPLATES / "guide.css").read_text()),
        ("HIGHLIGHT", HtmlFormatter(style="github-dark").get_style_defs(".hl")),
        ("SCRIPT", (TEMPLATES / "guide.js").read_text()),
        ("DATA", js_literal(payload)),
    ]:
        marker = "<!--" + name + "-->"
        require(page.count(marker) == 1, name)
        page = page.replace(marker, value)
    stats = {
        "pages": len(pages),
        "sources": len(sources),
        "charts": len(charts),
        "diagrams": len(diagrams),
        "alt_layouts": len(variants),
        "formulas": len(jobs) - len(diagrams),
    }
    return page, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fetch", action="store_true", help="首次准备校验和固定的构建工具")
    ap.add_argument(
        "--edge",
        type=Path,
        default=Path(
            "/mnt/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
        ),
    )
    ap.add_argument("--temp-root", type=Path, default=Path("/mnt/d"))
    ap.add_argument("--out", type=Path, default=ROOT / "results/guide.html")
    args = ap.parse_args()
    require(
        not args.out.exists(),
        "refusing to overwrite existing guide, choose another --out",
    )
    require(args.edge.is_file(), "Windows Edge required")
    docs = [
        ROOT / "README.md",
        ROOT / "AGENTS.md",
        *sorted((ROOT / "docs").glob("*.md")),
    ]
    payload = collect(dependencies(args.fetch), docs)
    page, stats = compose(*payload, args.edge, args.temp_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as out:
        out.write(page)
    print(json.dumps(stats | {"sha256": hashlib.sha256(page.encode()).hexdigest()}))


if __name__ == "__main__":
    main()
