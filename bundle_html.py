#!/usr/bin/env python3
"""将 champion JSON 直接注入 index.html 的 embedded-data 槽位，支持双击 file:// 直接打开。"""
import argparse
import re
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--json", default="champion_local.json")
    p.add_argument("--html", default="index.html")
    args = p.parse_args()

    json_path = Path(args.json)
    html_path = Path(args.html)
    raw_json = json_path.read_text(encoding="utf-8").strip()
    html = html_path.read_text(encoding="utf-8")

    # 防止 JSON 中意外出现 </script>
    safe_json = raw_json.replace("</script>", "<\\/script>")
    pattern = r'<script id="embedded-data" type="application/json">.*?</script>'
    replacement = f'<script id="embedded-data" type="application/json">{safe_json}</script>'
    new_html, n = re.subn(pattern, replacement, html, count=1, flags=re.S)
    if n != 1:
        raise RuntimeError("未找到 embedded-data script 槽位")
    html_path.write_text(new_html, encoding="utf-8")
    print(f"[已内嵌] {json_path.name} ({len(raw_json)/1024:.1f} KB) -> {html_path}")


if __name__ == "__main__":
    main()
