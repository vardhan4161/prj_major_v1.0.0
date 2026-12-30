import sys
from lxml import html
import re, json
from pathlib import Path

root = Path(sys.argv[1])


def norm(t):
    return " ".join(t.replace("\xad", "").split())


co = html.parse(str(root / "doc237570"))
ids = {}
for x in co.xpath('//section[@class="akn-section"]'):
    if x.get("id"):
        ids[x.get("id")[8:]] = x
    if x.get("id") == "section_395":
        break
expected = (set(ids) | {str(i) for i in range(1, 396)} | {"330A", "334A"}) - {"35A"}
pages = Path(str(root / "cot")).read_text().split("\f")
lines = []
for page in range(32, 283):
    text = pages[page].split("__________")[0]
    for line in text.splitlines():
        if re.search("THE CONSTITUTION OF INDIA|^ +\\(Part |^ +PART [A-Z]+|^ *[0-9]+ *$", line):
            continue
        line = (
            line.replace("2 4 3 ZI .", "243ZI.")
            .replace("371-I.", "371I.")
            .replace("*[239A.", "[239A.")
        )
        if "The States in Part B of the First Schedule]." in line:
            line = "238. Omitted by the Constitution (Seventh Amendment) Act, 1956, section 29 and Schedule."
        lines.append((page + 1, line))
heads = {}
for i, (p, l) in enumerate(lines):
    m = re.match(r"^\s*(?:\d*\[)?(\d+[A-Z]*)\s*\.\s*(.*)", l)
    if m and m[1] in expected:
        if m[1] in heads:
            print("dup", m[1], l[:60], lines[heads[m[1]]][1][:50])
        else:
            heads[m[1]] = i
print(len(expected), len(heads), "missing", expected - set(heads))
print(
    [
        (x, y)
        for x, y in zip(heads, list(heads)[1:])
        if int(re.match(r"\d+", x)[0]) > int(re.match(r"\d+", y)[0])
    ]
)
out = Path("data/legal")


def clean(label):
    return label.strip("().— ").lower()


def record(code, n, title, body, url, paths, source_id, omitted):
    return dict(
        id=source_id,
        code=code,
        number=n,
        title=title,
        body=body,
        url=url,
        parts=paths,
        omitted=omitted,
    )


def order(n):
    return int(re.match(r"\d+", n)[0]), n


def paths_for(section):
    paths = {}
    for num in section.xpath('.//*[@class="akn-num"]'):
        labels = [
            clean(node.text_content())
            for el in reversed(list(num.iterancestors()))
            if el.get("class") in ["akn-paragraph", "akn-subsection", "akn-subparagraph"]
            for node in el.xpath('./*[@class="akn-num"]')
        ]
        if not labels or not all(re.fullmatch("[a-z0-9]+", x) for x in labels):
            continue
        paths.setdefault(".".join(labels), []).append(norm(" ".join(num.getparent().itertext())))
    return paths


law = html.parse(str(root / "ipc"))
sections = {x.get("id")[8:]: x for x in law.xpath('//section[@class="akn-section" and @id]')}
alt = {str(d["Section"]): d for d in json.load(open(str(root / "ipc6")))}
assert sections.keys() | {"333"} == alt.keys() and len(alt) == 575
ipc = []
for n in sorted(alt, key=order):
    x = alt[n]
    if n in ("333", "59"):
        title = x["section_title"]
        body = x["section_desc"]
        url = "https://github.com/civictech-India/Indian-Law-Penal-Code-Json/blob/master/ipc.json"
        paths = {}
    else:
        s = sections[n]
        title = norm(s[0].text_content()).split(".", 1)[1].strip(" .—")
        body = "\n".join(norm(" ".join(x.itertext())) for x in s[1:]) or title
        url = (
            "https://indiankanoon.org" + s[0][0].get("href")
            if len(s[0])
            else "https://indiankanoon.org/doc/1569253/"
        )
        paths = paths_for(s)
        if n in ("303", "377", "497"):
            body = body.split(" [", 1)[0]
        for item in s.xpath('.//*[@class="akn-p"]'):
            t = norm(" ".join(item.itertext()))
            m = re.match(r"^\(([A-Za-z]+)\.\)", t)
            if m:
                paths.setdefault(m[1].lower(), [t])
    assert body and title
    ipc.append(
        record(
            "IPC",
            n,
            "IPC Section " + n + ". " + title,
            body,
            url,
            paths,
            "ipc-" + n,
            n == "59" or (n != "333" and len(sections[n]) == 1),
        )
    )
url = "https://cdnbbsr.s3waas.gov.in/s380537a945c7aaa788ccfcdf1b99b5d8f/uploads/2024/07/20240716890312078.pdf"
articles = []
assert set(heads) == expected
for (n, i), j in zip(heads.items(), list(heads.values())[1:] + [len(lines)]):
    page = lines[i][0]
    rows = [t.strip() for _, t in lines[i:j] if t.strip()]
    rows[0] = rows[0].split(".", 1)[1].strip()
    while len(rows) > 1 and (
        rows[-1].isupper() or (not re.search(r"[.\]”*:;)]$", rows[-1]) and n != "306")
    ):
        rows.pop()
    body = "\n".join(rows)
    body = re.sub(r"(?<!\w)\d+\[", "[", body)
    title = norm(body.split("—")[0].split(".-")[0].split(".–")[0]).strip(" .[]")
    paths = {}
    known = paths_for(ids[n]) if n in ids and n != "334" else {}
    parent = ""
    last = ""
    matches = list(
        re.finditer(r"(?:^|—|\.-|\.–)\s*\[?\s*\(([a-zA-Z0-9]+)\)(?:\s*\(([a-z]+)\))?", body, re.M)
    )
    labels = []
    for m in matches:
        label = m[1].lower()
        if label[0].isdigit():
            parent = label
            path = label
        elif last + "." + label in known and label in (
            "i",
            "ii",
            "iii",
            "iv",
            "v",
            "vi",
            "vii",
            "viii",
            "ix",
            "x",
        ):
            path = last + "." + label
        elif parent and (parent + "." + label in known or label not in known):
            path = parent + "." + label
        else:
            path = label
        if not (
            last + "." + label == path
            and label in ("i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x")
        ):
            last = path
        labels.append((m.start(), path))
        if m[2]:
            last = path + "." + m[2]
            labels.append((m.start(2) - 1, last))
    for z, (start, path) in enumerate(labels):
        stop = next(
            (off for off, key in labels[z + 1 :] if not key.startswith(path + ".")), len(body)
        )
        paths.setdefault(path, []).append(norm(body[start:stop]).lstrip("—[. "))
    for key in known:
        if key in paths:
            continue
        # Only index a missing structural marker when its text occurs in the official edition.
        for passage in known[key]:
            nm = norm(passage)
            if nm in norm(body):
                paths.setdefault(key, []).append(nm)
    sid = {"14": "367586", "19": "1218090", "21": "1199182", "32": "981147"}.get(n, "coi-" + n)
    articles.append(
        record(
            "COI",
            n,
            "Article " + n + ". " + title,
            body,
            url + "#page=" + str(page),
            paths,
            sid,
            n == "232" or bool(re.search(r"Omitted by the Constitution", norm(body)[:280])),
        )
    )
for name, items in [("ipc", ipc), ("constitution", articles)]:
    print(name, len(items), sum(len(x["parts"]) for x in items))
    with (out / (name + ".jsonl")).open("w") as f:
        for d in items:
            # Store character offsets into normalized full text instead of duplicating quotations.
            b = norm(d["body"])
            spans = {}
            for key, quotes in d["parts"].items():
                for t in quotes:
                    off = b.find(t)
                    if off >= 0:
                        spans.setdefault(key, []).append([off, off + len(t)])
            d["parts"] = spans
            f.write(json.dumps(d, ensure_ascii=False, separators=(",", ":")) + "\n")
    print("indexed", sum(len(x["parts"]) for x in items))
