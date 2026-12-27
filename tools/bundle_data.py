"""Read a built offline page using only the standard library."""

import json


def embedded(path):
    source = path.read_text(encoding="utf8")
    raw = source.split('<script id="assets" type="application/json">', 1)[1].split(
        "</script>", 1
    )[0]
    return json.loads(raw)
