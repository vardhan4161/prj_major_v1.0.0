"""Rebuild the additional catalogs from local GSMS-B CC BY 4.0 snapshots (docs/STATUTES.md)."""

import json
from pathlib import Path
import re
import sys

ROOT = "https://huggingface.co/datasets/GSMS-B/indian-legal-central-acts-corpus/blob/b0c93d5853ab11d4370a57a66d4697388a2d4475/data/acts/"
FILES = {
    "TPA": "1882-4_transfer_of_property_act_1882.json",
    "IPA": "1932-9_indian_partnership_act.json",
    "ACA": "1996-26_arbitration_and_conciliation_act_1996.json",
    "COW": "2019-29_code_on_wages.json",
    "CAL": "1986-61_child_and_adolescent_labour_prohibition_and_regulation_act.json",
    "ICA": "1872-9_indian_contract_act_1872.json",
    "REG": "1908-16_registration_act.json",
    "HMA": "1955-25_hindu_marriage_act.json",
    "MVA": "1988-59_motor_vehicles_act.json",
    "ITA": "2000-21_information_technology_act_2000.json",
    "POCSO": "2012-32_protection_of_children_from_sexual_offences_act.json",
    "CPA": "2019-35_consumer_protection_act.json",
    "BNS": "2023-45_bharatiya_nyaya_sanhita_2023.json",
}
for code, filename in FILES.items():
    if len(sys.argv) > 2 and code not in sys.argv[2:]:
        continue
    act = json.loads((Path(sys.argv[1]) / filename).read_text(encoding="utf-8"))
    rows = []
    for section in act["sections"]:
        title = section["section_title"].strip()
        number = section["section_number"].upper().replace("-", "")
        body = "\n".join(
            " ".join(line.split()) for line in section["text"].splitlines() if line.strip()
        )
        assert body and re.fullmatch("[0-9]+[A-Z]*", number)
        rows.append(
            dict(
                number=number,
                title=title,
                body=body,
                omitted=bool(re.match(r"\[?(omitted|repealed|rep\.)", title, re.I)),
            )
        )
    assert len(set(d["number"] for d in rows)) == len(rows) == act["total_sections"]
    out = Path("data/legal/acts") / (code + ".json")
    out.write_text(
        json.dumps(
            dict(url=ROOT + filename, entries=rows), ensure_ascii=False, separators=(",", ":")
        )
        + "\n",
        encoding="utf-8",
    )
