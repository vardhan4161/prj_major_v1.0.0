"""Offline issue identification. Rules suggest provisions, never decide a case."""

import re
from dataclasses import dataclass
from .citations import scope, BOOKS


@dataclass(frozen=True)
class Topic:
    code: str
    numbers: tuple[str, ...]
    explanation: str

    transport_age: int | None = None

    def sources(self):
        return [BOOKS[self.code][n] for n in self.numbers]


def driving(text):
    age = re.search(
        r"\b(?:i am|i'm|im|aged?|turned|at|i m)\s+(\d{1,2})\b|\b(\d{1,2})[ -]*(?:years? old|yo|yrs?)\b",
        text,
    )
    transport_age = None
    private = re.search(r"\b(car|cars|automobile|four wheeler)\b", text)
    if re.search(
        r"\b(taxi|cab|commercial|heavy vehicle|bus|truck|transport|goods vehicle)\b", text
    ):
        lead = "Transport vehicles generally have a minimum age of 20, subject to section 18. Check the vehicle class and specific licence requirements."
        if age:
            transport_age = int(age[1] or age[2])
            if transport_age < 20:
                lead = f"No. At {transport_age}, you are below the general minimum age of 20 for driving a transport vehicle in a public place under Motor Vehicles Act Section 4(2), subject to Section 18."
            else:
                lead = f"At {transport_age}, you meet the general age requirement of 20 under Motor Vehicles Act Section 4(2). Confirm the vehicle classification."
    elif private:
        lead = "For a private car, the minimum age to drive in a public place is 18."
        if age:
            years = int(age[1] or age[2])
            lead += f" At {years}, you " + (
                "meet that age requirement." if years >= 18 else "are below that age requirement."
            )
    else:
        lead = "The general driving age is 18. Section 4 makes a limited exception from age 16 for motorcycles with engine capacity no greater than 50 cc. Transport vehicles have separate rules."
    return Topic(
        "MVA",
        ("4", "3"),
        lead
        + " Age alone is insufficient. To drive in a public place you need an effective licence for that vehicle. Learners must follow the prescribed conditions.",
        transport_age=transport_age,
    )


RULES = [
    (
        "ITA",
        "66C",
        r"identity theft|(?:stole|used|misused|using).{0,45}(?:password|digital signature|login credentials)|(?:password|electronic signature).{0,30}(?:stolen|misused)",
        "Section 66C covers fraudulent or dishonest use of another person's electronic signature, password or other unique identification feature.",
    ),
    (
        "ITA",
        "66D",
        r"online impersonation|impersonat.{0,35}(?:online|internet|phone)|pretend.{0,30}bank.{0,30}(?:phone|online)",
        "Check whether a computer or communication device was used to cheat by impersonation.",
    ),
    (
        "HMA",
        "13B",
        r"mutual consent.{0,30}divorce|divorce.{0,35}mutual consent",
        "For marriages governed by the Hindu Marriage Act, section 13B sets the conditions for a joint petition for divorce by mutual consent.",
    ),
    (
        "HMA",
        "5",
        r"(?:marry|marriage|wedding).{0,32}(?:age|hindu|eligible|conditions)|(?:hindu|age|old).{0,45}(?:marry|marriage|wedding)",
        "Under the Hindu Marriage Act, the bridegroom must have completed 21 years and the bride 18 at marriage. Section 5 also sets other conditions.",
    ),
    (
        "POCSO",
        "19",
        r"(?:report|inform).{0,50}(?:pocso|child sexual|sexual abuse of a child)|(?:pocso|child sexual).{0,40}report",
        "Section 19 addresses reporting an anticipated or known offence to the Special Juvenile Police Unit or local police.",
    ),
    (
        "POCSO",
        "2",
        r"pocso.{0,42}(?:age|child|minor)|(?:age|child|minor).{0,42}pocso",
        "Under POCSO, a child is a person below 18 years of age.",
    ),
    (
        "CPA",
        "69",
        r"(?:limitation|how long|deadline|time limit).{0,40}consumer|consumer.{0,40}(?:deadline|time limit|limitation)",
        "The ordinary period is two years from the cause of action. Late admission requires sufficient cause and recorded reasons.",
    ),
    (
        "CPA",
        "35 39",
        r"consumer complaint|defective (?:goods|product|phone|laptop|item)|(?:seller|shop|store).{0,40}(?:refund|replace)|faulty (?:phone|product|goods)",
        "Section 35 addresses filing a consumer complaint. Section 39 lists possible orders, including repair, replacement or refund, depending on the findings.",
    ),
    (
        "REG",
        "23 25",
        r"(?:how long|time limit|deadline|late).{0,45}(?:register|registration)|registration.{0,35}(?:time limit|deadline)",
        "Documents other than wills generally must be presented within four months of execution. Check exceptions and the limited relief for delay.",
    ),
    (
        "REG",
        "17 18",
        r"(?:compulsory|mandatory|property|land|deed|lease).{0,35}regist|regist.{0,40}(?:land|deed|lease|property|compulsory|mandatory)",
        "Section 17 lists compulsory registrations. Compare the optional categories in section 18 and check applicable state amendments.",
    ),
    (
        "ICA",
        "11 10",
        r"(?:minor|underage|17 year old).{0,45}(?:contract|agreement)|competent to contract",
        "Contractual capacity requires majority under the applicable law, sound mind and no legal disqualification.",
    ),
    (
        "BNS",
        "304",
        r"snatch(?:ed|ing)?",
        "The BNS addresses snatching separately under section 304. Check the date of the incident.",
    ),
    (
        "BNS",
        "318",
        r"cheating|cheated|dishonest(?:ly)? induc(?:ement|es?|ing).{0,50}property",
        "Section 318 covers deception and the resulting inducement or harm. A dispute alone does not establish cheating.",
    ),
    (
        "BNS",
        "101 103",
        r"murder",
        "Check both the definition of murder and the punishment provision under the BNS.",
    ),
    (
        "BNS",
        "303",
        r"theft|stole|stolen|stealing|steal",
        "Section 303 covers the definition and punishment for theft under the BNS.",
    ),
]


def theft_references(query):
    """Route ordinary theft language to the definition and penalty for research."""
    text = " ".join(query.lower().split())
    # Leave distinct offences and specialized theft questions to general search.
    if re.search(
        r"\b(identity|credentials|passwords?|data|copyright|electricity|robbery|robbed|extortion|dacoity|"
        r"receiving|buying|bought|possession of stolen|dwelling|servant|clerk|"
        r"employee|preparation|violence|force|threatened|burglary|house|kidnapping|child|photographs?|death|hurt)\b",
        text,
    ):
        return ()
    if not (
        re.search(r"\b(theft|steal|stealing|stole|stolen|pickpocketed)\b", text)
        or re.search(
            r"\b(took|taken|taking|removed)\b.{0,90}\bwithout (?:\w+ ){0,2}(permission|consent)\b",
            text,
        )
    ):
        return ()
    if re.search(r"\b(punishment|penalty|sentence|imprisonment|jail)\b", text):
        return ("379", "378")
    return ("378", "379")


def identify(query):
    text = " ".join(query.lower().replace("’", "'").split())
    code = scope(text)
    if (
        code in (None, "MVA")
        and re.search(
            r"\b(drive|driving|motorists?|driver'?s? licen[cs]e|learner'?s? licen[cs]e)\b", text
        )
        and re.search(
            r"\b(car|cars|automobile|four wheeler|vehicle|bike|motorcycle|scooter|taxi|truck|bus|cab|licen[cs]e|age|old|mva|motor vehicles act)\b",
            text,
        )
        and not re.search(
            r"\b(drunk|alcohol|accident|speeding|fine|penalty|insurance|renewal|expired|rash|reckless)\b",
            text,
        )
    ):
        return driving(text)
    if (
        code in (None, "MVA")
        and re.search(r"\b(mva|car|vehicle|motor|bike|motorcycle|scooter)\b", text)
        and re.search(r"\b(insure|insurance|insured)\b", text)
        and re.search(r"\b(third[ -]party|mandatory|required|compulsory|requirement|need)\b", text)
    ):
        return Topic(
            "MVA",
            ("146", "147"),
            "Section 146 generally requires third-party insurance for use of a motor vehicle in a public place, subject to exceptions. Section 147 sets policy requirements.",
        )
    for law, nums, pattern, answer in RULES:
        if code and code != law:
            continue
        if (
            law == "BNS"
            and not code
            and not re.search(r"\b(?:202[5-9]|current|today|new law)\b", text)
        ):
            continue
        if re.search(r"\b(?:" + pattern + r")\b", text):
            return Topic(law, tuple(nums.split()), answer)
    if code == "IPC" and (numbers := theft_references(text)):
        return Topic(
            "IPC",
            numbers,
            "Under the historical IPC, section 378 defines theft and section 379 sets the punishment. Taking a phone may qualify if it was moved dishonestly out of someone's possession without consent. Check the incident date to determine which law applies."
            if "phone" in text
            else "Under the historical IPC, section 378 defines theft and section 379 sets the punishment. Check dishonest intent, movement of movable property, consent and the incident date.",
        )
    return None
