"""Topic links, not legal equivalence. Require an explicit comparison request."""

import re
from collections import defaultdict
from .citations import BOOKS

GROUPS = {
    "61": "120A 120B",
    "63": "375",
    "64": "376",
    "74": "354",
    "75": "354A",
    "76": "354B",
    "77": "354C",
    "78": "354D",
    "79": "509",
    "80": "304B",
    "85": "498A",
    "86": "498A",
    "100": "299",
    "101": "300",
    "103": "302",
    "105": "304",
    "106": "304A",
    "108": "306",
    "115": "321 323",
    "117": "322 325",
    "118": "324 326",
    "126": "339 341",
    "127": "340 342",
    "137": "359 360 361 363",
    "138": "362",
    "303": "378 379",
    "308": "383 384",
    "309": "390 392",
    "310": "391 395",
    "316": "405 406 407 408 409",
    "317": "410 411",
    "318": "415 417 420",
    "319": "416 419",
    "324": "425 426",
    "329": "441 442 447 448",
    "336": "463 465",
    "340": "470 471",
    "351": "503 506",
    "356": "499 500",
}
LINKS = defaultdict(list)


def link(ipc, bns, method):
    for left, right in [(("IPC", ipc), ("BNS", bns)), (("BNS", bns), ("IPC", ipc))]:
        LINKS[BOOKS[left[0]][left[1]]["id"]].append((f"{right[0]} {right[1]}", method))


for bns, group in GROUPS.items():
    for ipc in group.split():
        link(ipc, bns, "topic mapping")


def titles(code):
    index = defaultdict(list)
    for n, doc in BOOKS[code].items():
        title = doc["title"].partition(". ")[2]
        key = " ".join(re.findall(r"[a-z]+", title.lower()))
        if (
            not doc["omitted"]
            and len(key.split()) >= 3
            and not re.search("omitted|repealed|punishment for same", key)
        ):
            index[key].append(n)
    return index


old, new = titles("IPC"), titles("BNS")
for key in sorted(old.keys() & new.keys()):
    if len(old[key]) == len(new[key]) == 1 and not any(
        BOOKS[c][n]["id"] in LINKS for c, n in (("IPC", old[key][0]), ("BNS", new[key][0]))
    ):
        link(old[key][0], new[key][0], "identical normalized heading")


def related(sid, question):
    target = "BNS" if sid.startswith("ipc-") else "IPC" if sid.startswith("bns-") else None
    if not target or not re.search(rf"\b{target}\b", question, re.I):
        return []
    return LINKS.get(sid, [])
