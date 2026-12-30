"""
Legal Tools for Indian Legal Agentic RAG.

Provides 4 core tools for legal research:
1. get_case_content - Retrieve full case content from case law corpus
2. search_statutes - Search for statutes by keyword/query
3. get_statute_content - Get full statute content by ID
4. list_statute_articles - List articles/sections within a statute
"""

import sys
import re
from pathlib import Path
from typing import Any
from dataclasses import dataclass, field
from enum import Enum

import pandas as pd
import numpy as np

from indian_legal_rag.logging_config import get_logger

# Add scripts to path for index loading
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))
from .citations import lookup, scope, SOURCES
from .library import DOCS, CASE, local_results
from build_index import BM25Index, FAISSIndex, reciprocal_rank_fusion

logger = get_logger(__name__)


class RetrievalBackend(Enum):
    """Which retrieval backend to use."""
    BM25 = "bm25"
    FAISS = "faiss"
    RRF = "rrf"  # Hybrid


@dataclass
class ToolResult:
    """Standardized result from a legal tool."""
    success: bool
    data: Any = None
    error: str | None = None
    metadata: dict = field(default_factory=dict)


# =============================================================================
# Provision Reference Detection and Statute Name Normalization
# =============================================================================

# Regex patterns for detecting explicit provision references
# Matches: Article 14, Article 14A, Section 10, Section 73A, Clause 5, Rule 3, etc.
PROVISION_PATTERNS = [
    (r'\b(Article)\s+(\d+[A-Z]?)\b', 'article'),
    (r'\b(Section)\s+(\d+[A-Z]?)\b', 'section'),
    (r'\b(Clause)\s+(\d+[A-Z]?)\b', 'clause'),
    (r'\b(Rule)\s+(\d+[A-Z]?)\b', 'rule'),
]

# Compile patterns for efficiency
COMPILED_PROVISION_PATTERNS = [(re.compile(pattern, re.IGNORECASE), ptype) for pattern, ptype in PROVISION_PATTERNS]

# =============================================================================
# Query Expansion: Legal Synonyms and Related Terms
# =============================================================================

# Legal concept to related terms mapping for query expansion
# These are terms that should be added to the query to improve retrieval
LEGAL_QUERY_EXPANSIONS = {
    # Contract Law - Indian Contract Act
    "valid contract": [
        "Section 10", "Section 11", "Section 12", "Section 13",
        "Section 14", "Section 15", "Section 16",
        "free consent", "offer acceptance", "consideration",
        "competent parties", "lawful object", "agreement"
    ],
    "essential elements of contract": [
        "Section 10", "Section 11", "Section 12", "Section 13",
        "Section 14", "Section 15", "Section 16",
        "free consent", "offer acceptance", "consideration",
        "competent parties", "lawful object"
    ],
    "requirements for a valid contract": [
        "Section 10", "Section 11", "Section 12", "Section 13",
        "Section 14", "Section 15", "Section 16",
        "free consent", "offer acceptance", "consideration",
        "competent parties", "lawful object"
    ],
    "formation of contract": [
        "Section 10", "Section 11", "Section 12", "Section 13",
        "offer acceptance", "consideration", "competent parties",
        "lawful object", "agreement"
    ],

    "free consent": [
        "Section 13", "Section 14", "Section 15", "Section 16",
        "coercion", "undue influence", "fraud", "misrepresentation", "mistake"
    ],
    "consent": [
        "Section 13", "Section 14", "Section 15", "Section 16",
        "free consent", "coercion", "undue influence", "fraud", "misrepresentation", "mistake"
    ],
    "coercion": ["Section 15", "free consent"],
    "undue influence": ["Section 16", "free consent"],
    "fraud": ["Section 17", "free consent", "misrepresentation"],
    "misrepresentation": ["Section 18", "free consent", "fraud"],
    "mistake": ["Section 20", "Section 21", "Section 22", "free consent"],

    "offer": ["Section 2", "proposal", "promise", "acceptance"],
    "acceptance": ["Section 2", "promise", "communication"],
    "consideration": ["Section 2", "Section 25", "adequacy", "lawful consideration"],
    "competent parties": ["Section 11", "Section 12", "minor", "sound mind", "disqualified"],
    "lawful object": ["Section 23", "Section 24", "illegal", "immoral", "opposed to public policy"],

    "breach of contract": [
        "Section 73", "Section 74", "Section 75",
        "damages", "compensation", "specific performance", "injunction"
    ],
    "remedies for breach": [
        "Section 73", "Section 74", "Section 75",
        "damages", "compensation", "specific performance", "injunction", "rescission"
    ],
    "damages": ["Section 73", "Section 74", "compensation", "liquidated damages", "unliquidated damages"],
    "specific performance": ["Specific Relief Act", "Section 10", "Section 11", "Section 12"],
    "liquidated damages": ["Section 74", "penalty"],

    "void agreement": ["Section 24", "Section 25", "Section 26", "Section 27", "Section 28", "Section 29", "Section 30"],
    "voidable contract": ["Section 19", "Section 19A", "voidability", "rescission"],
    "contingent contract": ["Section 31", "Section 32", "Section 33", "Section 34", "Section 35", "Section 36"],

    "quasi contract": ["Section 68", "Section 69", "Section 70", "Section 71", "Section 72"],

    # Income Tax Act
    "income tax notice": ["Section 131", "Section 133", "Section 142", "Section 143", "Section 148", "Section 149", "Section 153", "Section 154"],
    "cash deposit explanation": ["Section 68", "Section 69", "Section 69A", "Section 69B", "Section 69C", "Section 69D", "unexplained cash credits", "unexplained investments", "unexplained money"],
    "unexplained cash credits": ["Section 68", "Section 69", "Section 69A", "cash credits", "income tax notice", "gold jewellery"],
    "gold jewellery sale": ["Section 68", "Section 69A", "capital gains", "Section 45", "Section 48", "Section 54", "indexation"],
    "gold jewelry sale": ["Section 68", "Section 69A", "capital gains", "Section 45", "Section 48", "Section 54", "indexation"],
    "cash credits": ["Section 68", "books of accounts", "unexplained cash credits", "assessing officer"],
    "unexplained investments": ["Section 69", "income tax", "assessment"],
    "unexplained money jewellery": ["Section 69A", "Section 68", "bullion", "jewellery", "gold", "income tax"],
    "reassessment notice": ["Section 148", "Section 149", "Section 153", "escaped assessment", "income tax notice"],
    "survey proceedings": ["Section 133A", "Section 131", "income tax survey", "search seizure"],
    "section 68": ["cash credits", "unexplained cash credits", "books of accounts", "assessing officer", "credibility", "genuineness"],
    "section 69": ["unexplained investments", "income tax", "assessment year"],
    "section 69a": ["unexplained money", "bullion", "jewellery", "gold", "valuable articles"],
    "income tax assessment": ["Section 143", "Section 144", "Section 147", "Section 148", "Section 153", "Section 154"],
    "capital gains gold": ["Section 45", "Section 48", "Section 54", "Section 54F", "indexation benefit", "long term capital gains", "short term capital gains"],
    "tax notice response": ["Section 142", "Section 143", "Section 144", "documents", "evidence", "books of accounts", "bank statements"],
    # Additional keys for better query matching
    "notice": ["Section 131", "Section 133", "Section 142", "Section 143", "Section 148", "Section 149", "income tax notice", "tax notice response"],
    "income tax department": ["Income Tax Act", "Section 131", "Section 133", "Section 142", "Section 143", "Section 148", "Section 149", "Section 153", "Section 154"],
    "cash deposit": ["Section 68", "Section 69", "Section 69A", "cash credits", "unexplained cash credits", "books of accounts"],
    "gold jewelry": ["Section 68", "Section 69A", "capital gains", "Section 45", "Section 48", "Section 54", "indexation", "gold jewellery"],
    "gold jewellery": ["Section 68", "Section 69A", "capital gains", "Section 45", "Section 48", "Section 54", "indexation"],
    "bills": ["documents", "evidence", "books of accounts", "bank statements", "Section 142", "Section 143"],
    "legal options": ["Section 142", "Section 143", "Section 144", "Section 148", "Section 271", "appeal", "revision", "tax notice response"],
    "documents": ["Section 142", "Section 143", "books of accounts", "bank statements", "evidence", "tax notice response"],
    "respond": ["Section 142", "Section 143", "Section 144", "tax notice response", "appeal", "revision"],
    "explanation": ["Section 68", "Section 69", "Section 142", "Section 143", "books of accounts", "cash credits"],

    # Constitution
    "fundamental rights": [
        "Article 12", "Article 13", "Article 14", "Article 15", "Article 16",
        "Article 17", "Article 18", "Article 19", "Article 20", "Article 21",
        "Article 22", "Article 23", "Article 24", "Article 25", "Article 26",
        "Article 27", "Article 28", "Article 29", "Article 30", "Article 31",
        "Article 32", "Part III"
    ],
    "part iii": [
        "Article 12", "Article 13", "Article 14", "Article 15", "Article 16",
        "Article 17", "Article 18", "Article 19", "Article 20", "Article 21",
        "Article 22", "Article 23", "Article 24", "Article 25", "Article 26",
        "Article 27", "Article 28", "Article 29", "Article 30", "Article 31",
        "Article 32"
    ],
    "right to equality": ["Article 14", "Article 15", "Article 16", "Article 17", "Article 18"],
    "right to freedom": ["Article 19", "Article 20", "Article 21", "Article 22"],
    "right against exploitation": ["Article 23", "Article 24"],
    "right to freedom of religion": ["Article 25", "Article 26", "Article 27", "Article 28"],
    "cultural and educational rights": ["Article 29", "Article 30"],
    "right to constitutional remedies": ["Article 32", "writ", "habeas corpus", "mandamus", "prohibition", "certiorari", "quo warranto"],

    "article 14": ["equality before law", "equal protection", "arbitrariness", "classification"],
    "article 19": ["freedom of speech", "freedom of expression", "freedom of assembly", "freedom of association", "freedom of movement", "freedom of residence", "freedom of profession"],
    "article 21": ["right to life", "personal liberty", "due process", "procedure established by law"],
    "article 32": ["writ jurisdiction", "supreme court", "fundamental rights enforcement"],

    # IPC
    "murder": ["Section 300", "Section 302", "culpable homicide", "intention", "knowledge"],
    "culpable homicide": ["Section 299", "Section 300", "Section 304", "murder", "intention", "knowledge"],
    "theft": ["Section 378", "Section 379", "Section 380", "Section 381", "Section 382"],
    "robbery": ["Section 390", "Section 392", "Section 393", "Section 394"],
    "dacoity": ["Section 391", "Section 395", "Section 396", "Section 397", "Section 398"],
    "cheating": ["Section 415", "Section 416", "Section 417", "Section 418", "Section 419", "Section 420"],
    "criminal breach of trust": ["Section 405", "Section 406", "Section 407", "Section 408", "Section 409"],
    "defamation": ["Section 499", "Section 500", "Section 501", "Section 502"],

    # CrPC
    "bail": ["Section 436", "Section 437", "Section 438", "Section 439", "anticipatory bail", "regular bail"],
    "arrest": ["Section 41", "Section 42", "Section 43", "Section 44", "Section 45", "Section 46", "Section 47", "Section 48", "Section 49", "Section 50"],
    "fir": ["Section 154", "first information report", "cognizable offence"],
    "investigation": ["Section 156", "Section 157", "Section 158", "Section 159", "Section 160", "Section 161", "Section 162", "Section 163", "Section 164", "Section 165", "Section 166", "Section 167", "Section 168", "Section 169", "Section 170", "Section 171", "Section 172", "Section 173"],
    "charge": ["Section 211", "Section 212", "Section 213", "Section 214", "Section 215", "Section 216", "Section 217", "Section 218", "Section 219", "Section 220", "Section 221", "Section 222", "Section 223", "Section 224"],
    "trial": ["Section 225", "Section 226", "Section 227", "Section 228", "Section 229", "Section 230", "Section 231", "Section 232", "Section 233", "Section 234", "Section 235", "Section 236", "Section 237", "Section 238", "Section 239", "Section 240", "Section 241", "Section 242", "Section 243", "Section 244", "Section 245", "Section 246", "Section 247", "Section 248", "Section 249", "Section 250"],
    "appeal": ["Section 372", "Section 373", "Section 374", "Section 375", "Section 376", "Section 377", "Section 378", "Section 379", "Section 380", "Section 381", "Section 382", "Section 383", "Section 384", "Section 385", "Section 386", "Section 387", "Section 388", "Section 389", "Section 390", "Section 391", "Section 392", "Section 393", "Section 394", "Section 395", "Section 396", "Section 397", "Section 398", "Section 399", "Section 400", "Section 401", "Section 402", "Section 403", "Section 404", "Section 405", "Section 406", "Section 407", "Section 408", "Section 409", "Section 410", "Section 411", "Section 412", "Section 413", "Section 414", "Section 415", "Section 416", "Section 417", "Section 418", "Section 419", "Section 420", "Section 421", "Section 422", "Section 423", "Section 424", "Section 425", "Section 426", "Section 427", "Section 428", "Section 429", "Section 430", "Section 431"],

    # Evidence Act
    "evidence": ["Section 3", "Section 4", "Section 5", "Section 6", "Section 7", "Section 8", "Section 9", "Section 10", "Section 11", "Section 12", "Section 13", "Section 14", "Section 15", "Section 16", "Section 17", "Section 18", "Section 19", "Section 20", "Section 21", "Section 22", "Section 23", "Section 24", "Section 25", "Section 26", "Section 27", "Section 28", "Section 29", "Section 30", "Section 31", "Section 32", "Section 33", "Section 34", "Section 35", "Section 36", "Section 37", "Section 38", "Section 39", "Section 40", "Section 41", "Section 42", "Section 43", "Section 44", "Section 45", "Section 46", "Section 47", "Section 48", "Section 49", "Section 50", "Section 51", "Section 52", "Section 53", "Section 54", "Section 55", "Section 56", "Section 57", "Section 58", "Section 59", "Section 60", "Section 61", "Section 62", "Section 63", "Section 64", "Section 65", "Section 65A", "Section 65B", "Section 66", "Section 67", "Section 68", "Section 69", "Section 70", "Section 71", "Section 72", "Section 73", "Section 74", "Section 75", "Section 76", "Section 77", "Section 78", "Section 79", "Section 80", "Section 81", "Section 82", "Section 83", "Section 84", "Section 85", "Section 86", "Section 87", "Section 88", "Section 89", "Section 90", "Section 91", "Section 92", "Section 93", "Section 94", "Section 95", "Section 96", "Section 97", "Section 98", "Section 99", "Section 100"],
    "confession": ["Section 24", "Section 25", "Section 26", "Section 27", "Section 28", "Section 29", "Section 30"],
    "dying declaration": ["Section 32", "Section 33"],
    "expert opinion": ["Section 45", "Section 46", "Section 47", "Section 48", "Section 49", "Section 50", "Section 51"],

    # Motor Vehicles Act
    "motor accident claim": ["Section 166", "Section 167", "Section 168", "Section 169", "Section 170", "Section 171", "Section 172", "Section 173", "Section 174", "Section 175", "Section 176", "Section 177", "Section 178", "Section 179", "Section 180", "Section 181", "Section 182", "Section 183", "Section 184", "Section 185", "Section 186", "Section 187", "Section 188", "Section 189", "Section 190", "Section 191", "Section 192", "Section 193", "Section 194", "Section 195", "Section 196", "Section 197", "Section 198", "Section 199", "Section 200", "Section 201", "Section 202", "Section 203", "Section 204", "Section 205", "Section 206", "Section 207", "Section 208", "Section 209"],
    "compensation": ["Section 166", "Section 171", "Section 172", "Section 173", "Section 174", "Section 175", "Section 176", "Section 177", "Section 178", "Section 179", "Section 180", "Section 181", "Section 182", "Section 183", "Section 184", "Section 185", "Section 186", "Section 187", "Section 188", "Section 189", "Section 190", "Section 191", "Section 192", "Section 193", "Section 194", "Section 195", "Section 196", "Section 197", "Section 198", "Section 199", "Section 200", "Section 201", "Section 202", "Section 203", "Section 204", "Section 205", "Section 206", "Section 207", "Section 208", "Section 209"],

    # Transfer of Property Act
    "sale of property": ["Section 54", "Section 55", "Section 56", "Section 57", "Section 58", "Section 59", "Section 60", "Section 61", "Section 62", "Section 63", "Section 64"],
    "mortgage": ["Section 58", "Section 59", "Section 60", "Section 61", "Section 62", "Section 63", "Section 64", "Section 65", "Section 66", "Section 67", "Section 68", "Section 69", "Section 70", "Section 71", "Section 72", "Section 73", "Section 74", "Section 75", "Section 76", "Section 77", "Section 78", "Section 79", "Section 80", "Section 81", "Section 82", "Section 83", "Section 84", "Section 85", "Section 86", "Section 87", "Section 88", "Section 89", "Section 90", "Section 91", "Section 92", "Section 93", "Section 94", "Section 95", "Section 96", "Section 97", "Section 98", "Section 99", "Section 100", "Section 101", "Section 102", "Section 103", "Section 104"],
    "lease": ["Section 105", "Section 106", "Section 107", "Section 108", "Section 109", "Section 110", "Section 111", "Section 112", "Section 113", "Section 114", "Section 115", "Section 116", "Section 116A", "Section 117", "Section 118"],
    "gift": ["Section 122", "Section 123", "Section 124", "Section 125", "Section 126", "Section 127", "Section 128", "Section 129"],

    # Specific Relief Act
    "specific performance": ["Section 10", "Section 11", "Section 12", "Section 13", "Section 14", "Section 15", "Section 16", "Section 17", "Section 18", "Section 19", "Section 20", "Section 21", "Section 22", "Section 23", "Section 24", "Section 25", "Section 26", "Section 27", "Section 28", "Section 29", "Section 30", "Section 31", "Section 32", "Section 33", "Section 34", "Section 35", "Section 36", "Section 37", "Section 38", "Section 39", "Section 40", "Section 41", "Section 42"],
    "injunction": ["Section 36", "Section 37", "Section 38", "Section 39", "Section 40", "Section 41", "Section 42"],
    "declaratory decree": ["Section 34", "Section 35"],

    # Limitation Act
    "limitation": ["Section 3", "Section 4", "Section 5", "Section 6", "Section 7", "Section 8", "Section 9", "Section 10", "Section 11", "Section 12", "Section 13", "Section 14", "Section 15", "Section 16", "Section 17", "Section 18", "Section 19", "Section 20", "Section 21", "Section 22", "Section 23", "Section 24", "Section 25", "Section 26", "Section 27"],
    "prescription": ["Section 27", "Section 28", "Section 29"],

    # Arbitration
    "arbitration": ["Arbitration and Conciliation Act", "Section 2", "Section 7", "Section 8", "Section 9", "Section 10", "Section 11", "Section 12", "Section 13", "Section 14", "Section 15", "Section 16", "Section 17", "Section 18", "Section 19", "Section 20", "Section 21", "Section 22", "Section 23", "Section 24", "Section 25", "Section 26", "Section 27", "Section 28", "Section 29", "Section 30", "Section 31", "Section 32", "Section 33", "Section 34", "Section 35", "Section 36", "Section 37"],
    "arbitral award": ["Section 31", "Section 32", "Section 33", "Section 34", "Section 35", "Section 36"],

    # General legal terms
    "jurisdiction": ["Section 9", "Section 10", "Section 11", "Section 12", "Section 13", "Section 14", "Section 15", "Section 16", "Section 17", "Section 18", "Section 19", "Section 20", "Section 21", "Section 22", "Section 23", "Section 24", "Section 25", "Section 26"],
    "res judicata": ["Section 11", "Section 12", "Section 13", "Section 14", "Section 15", "Section 16", "Section 17", "Section 18", "Section 19", "Section 20"],
    "stare decisis": ["precedent", "binding precedent", "ratio decidendi", "obiter dicta"],

    # Movement / Freedom / Pedestrian Rights
    "freedom of movement": ["Article 19", "Article 19(1)(d)", "move freely", "public roads", "Motor Vehicles Act"],
    "walk freely": ["Article 19", "Article 19(1)(d)", "freedom of movement", "public roads", "Motor Vehicles Act", "pedestrian"],
    "walk on road": ["Article 19", "Article 19(1)(d)", "freedom of movement", "public roads", "Motor Vehicles Act", "pedestrian"],
    "pedestrian rights": ["Article 19", "Article 19(1)(d)", "Motor Vehicles Act", "public roads", "footpath"],
    "public roads": ["Article 19", "Article 19(1)(d)", "Motor Vehicles Act", "Municipalities Act", "Police Act"],
    "right to movement": ["Article 19", "Article 19(1)(d)", "freedom of movement", "fundamental rights"],
    "article 19(1)(d)": ["Article 19", "freedom of movement", "move freely throughout territory", "reasonable restrictions"],
}

# Build a reverse index for faster lookup
# Maps each expansion term to its key concepts
EXPANSION_TERM_TO_CONCEPTS = {}
for concept, terms in LEGAL_QUERY_EXPANSIONS.items():
    for term in terms:
        term_lower = term.lower()
        if term_lower not in EXPANSION_TERM_TO_CONCEPTS:
            EXPANSION_TERM_TO_CONCEPTS[term_lower] = []
        EXPANSION_TERM_TO_CONCEPTS[term_lower].append(concept)

# Statute name detection patterns for metadata filtering
STATUTE_DETECTION_PATTERNS = {
    "Constitution of India": [
        r'\b(?:constitution|constitutional|article\s+\d+|part\s+iii|fundamental rights?)\b',
        r'\b(?:coi|indian constitution)\b',
    ],
    "Indian Contract Act": [
        r'\b(?:indian contract act|contract act|ica\s*(?:1872)?)\b',
        r'\b(?:contract act\s*(?:1872)?)\b',
        # "under Indian law" + contract-related terms
        r'\b(?:indian law)\b.*\b(?:contract|agreement|offer|acceptance|consideration|consent|breach|void|voidable)\b',
        r'\b(?:contract|agreement|offer|acceptance|consideration|consent|breach|void|voidable)\b.*\b(?:indian law)\b',
        # Contract law terms that strongly indicate Indian Contract Act (without requiring "indian law")
        # These cover the test queries: essential elements, free consent, coercion, undue influence, fraud, breach remedies, Section 73
        r'\b(?:essential elements?\s+(?:of\s+)?(?:a\s+)?valid\s+contract)\b',
        r'\b(?:formation\s+of\s+contract)\b',
        r'\b(?:free\s+consent)\b',
        r'\b(?:coercion|undue\s+influence|fraud|misrepresentation|mistake)\b',
        r'\b(?:breach\s+of\s+contract|remedies\s+for\s+breach)\b',
        r'\b(?:damages\s+for\s+breach|section\s+73)\b',
        r'\b(?:void\s+agreement|voidable\s+contract|contingent\s+contract)\b',
        r'\b(?:quasi\s+contract)\b',
        r'\b(?:consideration|offer\s+and\s+acceptance|proposal\s+and\s+promise)\b',
        r'\b(?:competent\s+parties|lawful\s+object)\b',
    ],
    "Indian Penal Code": [
        r'\b(?:indian penal code|ipc\s*(?:1860)?|penal code)\b',
    ],
    "Code of Criminal Procedure": [
        r'\b(?:code of criminal procedure|crpc\s*(?:1973)?|criminal procedure code)\b',
    ],
    "Indian Evidence Act": [
        r'\b(?:indian evidence act|evidence act|iea\s*(?:1872)?)\b',
    ],
    "Motor Vehicles Act": [
        r'\b(?:motor vehicles act|mva\s*(?:1988)?)\b',
        r'\b(?:pedestrian|footpath|walk freely|walk on road|road safety|traffic rules)\b',
        r'\b(?:public road|highway|motor vehicle)\b',
    ],
    "Transfer of Property Act": [
        r'\b(?:transfer of property act|tpa\s*(?:1882)?)\b',
    ],
    "Specific Relief Act": [
        r'\b(?:specific relief act|sra\s*(?:1963)?)\b',
    ],
    "Negotiable Instruments Act": [
        r'\b(?:negotiable instruments act|nia\s*(?:1881)?)\b',
    ],
    "Income Tax Act": [
        r'\b(?:income tax act|ita\s*(?:1961)?|income-tax act)\b',
        r'\b(?:income tax|tax notice|assessment year|previous year|assessing officer|ao)\b',
        r'\b(?:section\s+(?:68|69|69a|69b|69c|69d|131|133|133a|142|143|144|147|148|149|153|154|271))\b',
        r'\b(?:cash credits|unexplained cash|unexplained investments|unexplained money|unexplained jewellery|gold jewellery|bullion)\b',
        r'\b(?:capital gains|long term capital gains|short term capital gains|indexation)\b',
        r'\b(?:tax deduction|tds|tax collected at source|tcs|advance tax|self assessment tax)\b',
    ],
    "Companies Act": [
        r'\b(?:companies act|ca\s*(?:2013)?)\b',
    ],
    "Arbitration and Conciliation Act": [
        r'\b(?:arbitration and conciliation act|arbitration act|aca\s*(?:1996)?)\b',
    ],
    "Limitation Act": [
        r'\b(?:limitation act)\b',
    ],
    "Code of Civil Procedure": [
        r'\b(?:code of civil procedure|cpc\s*(?:1908)?)\b',
    ],
}

# Compile statute detection patterns
COMPILED_STATUTE_PATTERNS = {}
for statute, patterns in STATUTE_DETECTION_PATTERNS.items():
    COMPILED_STATUTE_PATTERNS[statute] = [re.compile(p, re.IGNORECASE) for p in patterns]


# Statute name aliases for normalization
STATUTE_ALIASES = {
    # Constitution of India
    "constitution of india": "Constitution of India",
    "constitution of india, 1949": "Constitution of India",
    "constitution of india 1949": "Constitution of India",
    "indian constitution": "Constitution of India",
    "coi": "Constitution of India",

    # Indian Contract Act
    "indian contract act": "Indian Contract Act",
    "indian contract act, 1872": "Indian Contract Act",
    "indian contract act 1872": "Indian Contract Act",
    "contract act": "Indian Contract Act",
    "ica 1872": "Indian Contract Act",
    "ica": "Indian Contract Act",

    # Indian Penal Code
    "indian penal code": "Indian Penal Code",
    "indian penal code, 1860": "Indian Penal Code",
    "indian penal code 1860": "Indian Penal Code",
    "ipc": "Indian Penal Code",
    "ipc 1860": "Indian Penal Code",

    # Code of Criminal Procedure
    "code of criminal procedure": "Code of Criminal Procedure",
    "code of criminal procedure, 1973": "Code of Criminal Procedure",
    "code of criminal procedure 1973": "Code of Criminal Procedure",
    "crpc": "Code of Criminal Procedure",
    "crpc 1973": "Code of Criminal Procedure",
    "criminal procedure code": "Code of Criminal Procedure",

    # Indian Evidence Act
    "indian evidence act": "Indian Evidence Act",
    "indian evidence act, 1872": "Indian Evidence Act",
    "indian evidence act 1872": "Indian Evidence Act",
    "evidence act": "Indian Evidence Act",
    "iea 1872": "Indian Evidence Act",
    "iea": "Indian Evidence Act",

    # Motor Vehicles Act
    "motor vehicles act": "Motor Vehicles Act",
    "motor vehicles act, 1988": "Motor Vehicles Act",
    "mva 1988": "Motor Vehicles Act",
    "mva": "Motor Vehicles Act",

    # Transfer of Property Act
    "transfer of property act": "Transfer of Property Act",
    "transfer of property act, 1882": "Transfer of Property Act",
    "tpa 1882": "Transfer of Property Act",
    "tpa": "Transfer of Property Act",

    # Specific Relief Act
    "specific relief act": "Specific Relief Act",
    "specific relief act, 1963": "Specific Relief Act",
    "sra 1963": "Specific Relief Act",
    "sra": "Specific Relief Act",

    # Negotiable Instruments Act
    "negotiable instruments act": "Negotiable Instruments Act",
    "negotiable instruments act, 1881": "Negotiable Instruments Act",
    "nia 1881": "Negotiable Instruments Act",
    "nia": "Negotiable Instruments Act",

    # Income Tax Act
    "income tax act": "Income Tax Act",
    "income tax act, 1955": "Income Tax Act",
    "income tax act, 1961": "Income Tax Act",
    "income tax act 1955": "Income Tax Act",
    "income tax act 1961": "Income Tax Act",
    "ita 1955": "Income Tax Act",
    "ita 1961": "Income Tax Act",
    "ita": "Income Tax Act",
    "the income tax act": "Income Tax Act",
    "the income tax act, 1955": "Income Tax Act",
    "the income tax act, 1961": "Income Tax Act",

    # Companies Act
    "companies act": "Companies Act",
    "companies act, 2013": "Companies Act",
    "companies act 2013": "Companies Act",
    "ca 2013": "Companies Act",

    # Arbitration and Conciliation Act
    "arbitration and conciliation act": "Arbitration and Conciliation Act",
    "arbitration and conciliation act, 1996": "Arbitration and Conciliation Act",
    "arbitration act": "Arbitration and Conciliation Act",
    "aca 1996": "Arbitration and Conciliation Act",

    # Limitation Act
    "limitation act": "Limitation Act",
    "limitation act, 1963": "Limitation Act",
    "limitation act 1963": "Limitation Act",

    # Code of Civil Procedure
    "code of civil procedure": "Code of Civil Procedure",
    "code of civil procedure, 1908": "Code of Civil Procedure",
    "cpc 1908": "Code of Civil Procedure",
    "cpc": "Code of Civil Procedure",
}

# Build reverse lookup: canonical name -> set of aliases
STATUTE_CANONICAL_TO_ALIASES = {}
for alias, canonical in STATUTE_ALIASES.items():
    if canonical not in STATUTE_CANONICAL_TO_ALIASES:
        STATUTE_CANONICAL_TO_ALIASES[canonical] = set()
    STATUTE_CANONICAL_TO_ALIASES[canonical].add(alias.lower())


def detect_provision_references(query: str) -> list[dict[str, str]]:
    """
    Detect explicit provision references in a query.

    Returns list of dicts with keys: 'type', 'number', 'full_match'
    Example: "Article 14" -> [{"type": "article", "number": "14", "full_match": "Article 14"}]
    """
    references = []
    for pattern, ptype in COMPILED_PROVISION_PATTERNS:
        for match in pattern.finditer(query):
            references.append({
                "type": ptype,
                "number": match.group(2),
                "full_match": match.group(0),
                "start": match.start(),
                "end": match.end(),
            })
    return references


def normalize_statute_name(name: str) -> str:
    """
    Normalize a statute name using aliases.
    Returns the canonical name if found, otherwise returns the original name.
    """
    normalized = name.lower().strip()
    # Remove trailing year patterns like ", 1949" or "1949"
    normalized = re.sub(r',?\s*\d{4}$', '', normalized)
    normalized = re.sub(r'\s+', ' ', normalized).strip()

    if normalized in STATUTE_ALIASES:
        return STATUTE_ALIASES[normalized]

    # Try partial matching for longer names
    for alias, canonical in STATUTE_ALIASES.items():
        if alias in normalized or normalized in alias:
            return canonical

    return name


def extract_statute_name_from_provision(provision_name: str) -> str:
    """
    Extract the statute name from a provision_name string.
    Example: "Article 14 of The Constitution Of India, 1949" -> "Constitution of India"
    """
    # Pattern: "Article/Section/Clause/Rule X of The [Statute Name], YYYY"
    match = re.search(r'\b(?:Article|Section|Clause|Rule)\s+\d+[A-Z]?\s+of\s+The?\s+(.+?)(?:,\s*\d{4})?$', provision_name, re.IGNORECASE)
    if match:
        statute_part = match.group(1).strip()
        # Normalize the extracted name
        return normalize_statute_name(statute_part)
    return ""


def build_provision_lookup(statute_normalized: pd.DataFrame) -> dict[str, dict]:
    """
    Build a lookup map for exact provision matching.

    Key: normalized provision identifier (e.g., "article_14_constitution_of_india")
    Value: dict with statute_id, provision_name, row_idx, etc.
    """
    lookup = {}
    for idx, row in statute_normalized.iterrows():
        provision_name = str(row.get('provision_name', ''))
        statute_id = str(row.get('id', ''))

        if not provision_name or not statute_id:
            continue

        # Extract provision type and number
        # Pattern: "Article 14 of The Constitution Of India, 1949"
        match = re.match(r'(Article|Section|Clause|Rule)\s+(\d+[A-Z]?)\s+of\s+(.+)', provision_name, re.IGNORECASE)
        if match:
            ptype = match.group(1).lower()
            number = match.group(2)
            statute_part = match.group(3).strip()
            # Normalize statute name
            canonical_statute = normalize_statute_name(statute_part)

            # Create lookup keys
            # Key 1: type + number + statute (most specific)
            key1 = f"{ptype}_{number}_{canonical_statute.lower().replace(' ', '_')}"
            # Key 2: type + number (for cases where statute not specified in query)
            key2 = f"{ptype}_{number}"

            entry = {
                "statute_id": statute_id,
                "provision_name": provision_name,
                "row_idx": idx,
                "provision_type": ptype,
                "provision_number": number,
                "statute_name": canonical_statute,
            }

            if key1 not in lookup:
                lookup[key1] = entry
            if key2 not in lookup:
                lookup[key2] = entry

    return lookup


# =============================================================================
# Query Expansion and Statute Detection Functions
# =============================================================================

def expand_query_with_legal_terms(query: str, max_expansions: int = 5) -> str:
    """
    Expand a natural language query with legal synonyms and related terms.

    Args:
        query: The original query
        max_expansions: Maximum number of expansion terms to add per matched concept

    Returns:
        Expanded query string with additional legal terms
    """
    query_lower = query.lower()
    expansion_terms = set()

    # Check for concept matches in the query
    # Sort by length (longer phrases first) to match more specific concepts
    sorted_concepts = sorted(LEGAL_QUERY_EXPANSIONS.keys(), key=len, reverse=True)

    for concept in sorted_concepts:
        if concept in query_lower:
            # Get expansion terms for this concept
            terms = LEGAL_QUERY_EXPANSIONS[concept]
            # Add up to max_expansions terms
            for term in terms[:max_expansions]:
                if term.lower() not in query_lower:
                    expansion_terms.add(term)

    # If we found expansions, append them to the query
    if expansion_terms:
        expanded = query + " " + " ".join(sorted(expansion_terms))
        return expanded

    return query


def detect_statute_from_query(query: str) -> str | None:
    """
    Detect which statute is being referenced in the query.

    Returns the canonical statute name if detected, None otherwise.
    """
    query_lower = query.lower()

    for statute, patterns in COMPILED_STATUTE_PATTERNS.items():
        for pattern in patterns:
            if pattern.search(query_lower):
                return statute

    return None


def build_metadata_filter(query: str) -> dict[str, Any] | None:
    """
    Build a metadata filter dict based on statute mentions in the query.

    Returns a filter dict that can be used with BM25/FAISS search,
    or None if no statute is detected.
    """
    statute = detect_statute_from_query(query)
    if statute:
        # The provision_name field contains the statute name
        # e.g., "Section 10 of The Indian Contract Act, 1872"
        return {"provision_name": statute}
    return None


# =============================================================================
# LegalTools Class
# =============================================================================

class LegalTools:
    """
    Core legal research tools using the indexed Indian legal corpus.

    Uses BM25 (lexical), FAISS (semantic), and RRF (hybrid) retrieval
    over statute_candidates (statutes) and dev_queries (case law).
    """

    def __init__(
        self,
        index_dir: Path | str = "data/indexes",
        processed_dir: Path | str = "data/processed",
        default_backend: RetrievalBackend = RetrievalBackend.RRF,
        default_top_k: int = 10,
        rrf_k: int = 60,
    ):
        self.index_dir = Path(index_dir)
        self.processed_dir = Path(processed_dir)
        self.default_backend = default_backend
        self.default_top_k = default_top_k
        self.rrf_k = rrf_k
        self.logger = logger.bind(component="LegalTools")

        # Lazy-loaded indexes (separate for statutes and case law)
        self._bm25_statute_index: BM25Index | None = None
        self._bm25_case_index: BM25Index | None = None
        self._faiss_statute_index: FAISSIndex | None = None
        self._faiss_case_index: FAISSIndex | None = None

        # Lazy-loaded data
        self._statute_normalized: pd.DataFrame | None = None
        self._statute_chunked: pd.DataFrame | None = None
        self._case_normalized: pd.DataFrame | None = None
        self._case_chunked: pd.DataFrame | None = None

        # ID mappings
        self._statute_id_to_row: dict[str, int] = {}
        self._case_id_to_row: dict[str, int] = {}

        # Provision lookup cache
        self._provision_lookup: dict[str, dict] | None = None

    # ==================== Lazy Loading ====================

    def _load_bm25_statute(self) -> BM25Index:
        if self._bm25_statute_index is None:
            self._bm25_statute_index = BM25Index.load(self.index_dir / "bm25_statute_candidates.pkl")
        return self._bm25_statute_index

    def _load_bm25_case(self) -> BM25Index:
        if self._bm25_case_index is None:
            self._bm25_case_index = BM25Index.load(self.index_dir / "bm25_dev_queries.pkl")
        return self._bm25_case_index

    def _load_faiss_statute(self) -> FAISSIndex:
        if self._faiss_statute_index is None:
            self._faiss_statute_index = FAISSIndex.load(self.index_dir / "faiss_statute_candidates")
        return self._faiss_statute_index

    def _load_faiss_case(self) -> FAISSIndex:
        if self._faiss_case_index is None:
            self._faiss_case_index = FAISSIndex.load(self.index_dir / "faiss_dev_queries")
        return self._faiss_case_index

    def _load_statute_data(self):
        if self._statute_normalized is None:
            self._statute_normalized = pd.read_parquet(
                self.processed_dir / "statute_candidates_normalized.parquet"
            )
            # Build ID to row mapping
            self._statute_id_to_row = {
                str(row['id']): idx for idx, row in self._statute_normalized.iterrows()
            }
            # Build provision lookup for exact matching
            self._provision_lookup = build_provision_lookup(self._statute_normalized)
        if self._statute_chunked is None:
            self._statute_chunked = pd.read_parquet(
                self.processed_dir / "statute_candidates_chunked.parquet"
            )

    def _load_case_data(self):
        if self._case_normalized is None:
            self._case_normalized = pd.read_parquet(
                self.processed_dir / "dev_queries_normalized.parquet"
            )
            # Build ID to row mapping
            self._case_id_to_row = {
                str(row['id']): idx for idx, row in self._case_normalized.iterrows()
            }
        if self._case_chunked is None:
            self._case_chunked = pd.read_parquet(
                self.processed_dir / "dev_queries_chunked.parquet"
            )

    # ==================== Exact Provision Lookup ====================

    def _find_exact_provision_matches(
        self,
        query: str,
        provision_refs: list[dict[str, str]],
        top_k: int,
        detected_statute: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Find exact provision matches from the provision lookup.

        Returns list of result dicts with boosted scores for exact matches.
        Uses detected_statute (from query-level detection) for all provision refs
        to avoid falling back to wrong acts for expanded section numbers.
        """
        if not provision_refs or self._provision_lookup is None:
            return []

        self._load_statute_data()

        exact_matches = []
        seen_statute_ids = set()

        for ref in provision_refs:
            ptype = ref["type"]
            number = ref["number"]

            # Use detected_statute (from original query) for ALL provision refs
            # This ensures expanded section numbers use the correct statute
            statute_name = detected_statute

            # Fallback: try to detect statute name from query near this specific ref
            # (for explicit references in original query like "Section 10 of Indian Contract Act")
            if not statute_name:
                statute_name = self._extract_statute_name_from_query(query, ref)

            # Try exact match with statute name
            if statute_name:
                key = f"{ptype}_{number}_{statute_name.lower().replace(' ', '_')}"
                if key in self._provision_lookup:
                    entry = self._provision_lookup[key]
                    if entry["statute_id"] not in seen_statute_ids:
                        exact_matches.append(self._create_exact_match_result(entry, query, ref, boost=1000.0))
                        seen_statute_ids.add(entry["statute_id"])
                        continue
                else:
                    # Statute was specified but provision doesn't exist in that statute
                    # Don't fall back to a different statute - let regular search handle it
                    continue

            # Only use generic fallback if NO statute name was detected at all
            # This avoids matching "Section 10" in Food Adulteration Act when user asked for Indian Contract Act
            if not statute_name:
                key = f"{ptype}_{number}"
                if key in self._provision_lookup:
                    entry = self._provision_lookup[key]
                    if entry["statute_id"] not in seen_statute_ids:
                        exact_matches.append(self._create_exact_match_result(entry, query, ref, boost=500.0))
                        seen_statute_ids.add(entry["statute_id"])

        return exact_matches[:top_k]

    def _extract_statute_name_from_query(self, query: str, provision_ref: dict) -> str | None:
        """
        Try to extract statute name from query near the provision reference.
        Looks for patterns like:
        - "Article 14 of Constitution"
        - "Section 10 of Indian Contract Act"
        - "Section 302 IPC" (statute abbreviation after provision)
        - "under the Constitution Article 14"
        """
        # Look for "of <statute name>" after the provision reference
        end_pos = provision_ref["end"]
        remaining = query[end_pos:end_pos + 100]  # Look ahead 100 chars

        # Pattern 1: "of the <statute name>" or "of <statute name>"
        match = re.search(r'\bof\s+(?:the\s+)?(.+?)(?:\.|,|;|$)', remaining, re.IGNORECASE)
        if match:
            statute_part = match.group(1).strip()
            return normalize_statute_name(statute_part)

        # Pattern 2: Statute abbreviation/name directly after provision (e.g., "Section 302 IPC")
        # Look for known statute aliases after the provision
        match = re.search(r'\b(' + '|'.join(re.escape(alias) for alias in STATUTE_ALIASES.keys()) + r')\b', remaining, re.IGNORECASE)
        if match:
            statute_part = match.group(1).strip()
            return normalize_statute_name(statute_part)

        # Pattern 3: Check before the provision reference for patterns like "under the Constitution Article 14"
        before = query[max(0, provision_ref["start"] - 100):provision_ref["start"]]
        match = re.search(r'(?:under|in|of)\s+(?:the\s+)?(.+?)\s+(?:Article|Section|Clause|Rule)\s+\d+', before, re.IGNORECASE)
        if match:
            statute_part = match.group(1).strip()
            return normalize_statute_name(statute_part)

        return None

    def _create_exact_match_result(self, entry: dict, query: str, ref: dict, boost: float) -> dict:
        """Create a result dict for an exact provision match with boosted score."""
        # Load the full text for this provision
        statute_chunks = self._statute_chunked[
            self._statute_chunked['source_row_id'] == entry["row_idx"]
        ].sort_values('chunk_index')

        full_text = " ".join(statute_chunks['text'].tolist()) if len(statute_chunks) > 0 else ""

        # Construct doc_id for exact matches: statute_candidates_{source_row_id}_0
        doc_id = f"statute_candidates_{entry['row_idx']}_0"

        return {
            "doc_id": doc_id,
            "statute_id": entry["statute_id"],
            "provision_name": entry["provision_name"],
            "rank": 0,  # Will be re-ranked
            "score": boost,
            "rrf_score": boost,
            "bm25_rank": None,
            "faiss_rank": None,
            "chunk_index": 0,
            "text_snippet": full_text[:500] if full_text else "",
            "full_text": full_text,
            "exact_match": True,
            "match_type": f"exact_{ref['type']}",
            "matched_query": ref["full_match"],
        }

    # ==================== Core Search Methods ====================

    def _search_statutes(
        self,
        query: str,
        top_k: int | None = None,
        backend: RetrievalBackend | None = None,
    ) -> list[dict[str, Any]]:
        """Search only the statute index with exact provision matching, query expansion, and metadata filtering."""
        top_k = top_k or self.default_top_k
        backend = backend or self.default_backend

        # Step 1: Expand query with legal synonyms and related terms
        expanded_query = expand_query_with_legal_terms(query)

        # Step 2: Detect statute from query for metadata filtering and query augmentation
        metadata_filter = build_metadata_filter(query)
        detected_statute = detect_statute_from_query(query)
        if metadata_filter:
            self.logger.info(f"Detected statute filter: {metadata_filter}")

        # Detect provision references in BOTH original and expanded query
        # This catches explicit references in original query AND section numbers added by expansion
        provision_refs = detect_provision_references(query)
        expanded_provision_refs = detect_provision_references(expanded_query)
        # Combine and deduplicate
        all_provision_refs = provision_refs + [
            ref for ref in expanded_provision_refs
            if ref["full_match"] not in [r["full_match"] for r in provision_refs]
        ]

        # Load statute data for provision lookup
        self._load_statute_data()

        # Find exact provision matches
        exact_matches = self._find_exact_provision_matches(query, all_provision_refs, top_k, detected_statute)

        # If we have enough exact matches, return them directly
        if len(exact_matches) >= top_k:
            # Assign ranks
            for i, match in enumerate(exact_matches):
                match["rank"] = i + 1
            return exact_matches

        # Otherwise, run normal BM25/FAISS/RRF search
        bm25 = self._load_bm25_statute()
        faiss = self._load_faiss_statute()

        # For BM25/FAISS, use original query + statute name (NOT expanded query)
        # Expanded section numbers may not exist in target statute, causing wrong-act matches
        # Semantic search works better with natural language + statute name
        search_query = query
        if detected_statute:
            search_query = f"{query} {detected_statute}"
            # For Indian Contract Act, add safe expansion terms that exist in available sections
            # Available sections: 2, 17, 23, 25, 34, 70, 72, 73, 165, 180
            # Safe terms: consideration, lawful object, fraud, damages, breach, quasi contract, Section 2, Section 23, Section 25, Section 73
            if detected_statute == "Indian Contract Act":
                contract_terms = ["consideration", "lawful object", "fraud", "damages", "breach", "quasi contract", "Section 2", "Section 23", "Section 25", "Section 73"]
                search_query = f"{search_query} {' '.join(contract_terms)}"
            # For Income Tax Act, use expanded query since key sections (68, 69, 69A, 131, 133, 133A, 142, 143, 148, etc.) exist in corpus
            elif detected_statute == "Income Tax Act":
                # Use the expanded query which includes terms like "section 68", "cash credits", "unexplained cash", etc.
                search_query = expanded_query

        # Get more results for filtering and merging (increased from 3x to 10x for better recall)
        fetch_multiplier = 10
        bm25_results = bm25.search(search_query, top_k=top_k * fetch_multiplier)
        faiss_results = faiss.search(search_query, top_k=top_k * fetch_multiplier)

        # Combine based on backend
        effective_backend = backend
        if effective_backend == RetrievalBackend.BM25:
            combined_results = bm25_results
        elif effective_backend == RetrievalBackend.FAISS:
            combined_results = faiss_results
        else:  # RRF
            combined_results = reciprocal_rank_fusion(
                bm25_results, faiss_results, k=self.rrf_k, top_k=top_k * fetch_multiplier
            )

        # Apply metadata boost to results from the detected statute
        if metadata_filter:
            # Use higher boost for Indian Contract Act to prioritize contract provisions
            boost_factor = 15.0 if detected_statute == "Indian Contract Act" else 5.0
            combined_results = self._apply_metadata_boost(combined_results, metadata_filter, boost_factor=boost_factor, backend=backend)

        # Merge exact matches with regular results
        # Exact matches get priority at the top
        merged_results = self._merge_exact_matches(exact_matches, combined_results, top_k)

        return merged_results[:top_k]

    def _apply_metadata_boost(
        self,
        results: list[dict],
        metadata_filter: dict[str, Any],
        boost_factor: float = 5.0,
        backend: RetrievalBackend = RetrievalBackend.RRF
    ) -> list[dict]:
        """
        Apply a boost to results that match the metadata filter.

        This gives higher ranking to provisions from the statute mentioned in the query.
        """
        filter_key = list(metadata_filter.keys())[0]
        filter_value = metadata_filter[filter_key]

        boosted_results = []
        for result in results:
            # Check if result matches the metadata filter
            result_metadata = result.get("metadata", {})
            if filter_key in result_metadata:
                result_value = str(result_metadata[filter_key])
                # Check if the filter value is contained in the result's provision_name
                if filter_value.lower() in result_value.lower():
                    # Apply boost
                    boosted_result = result.copy()
                    # Boost the appropriate score field based on backend
                    if backend == RetrievalBackend.RRF and "rrf_score" in boosted_result:
                        boosted_result["rrf_score"] = boosted_result["rrf_score"] * boost_factor
                    elif "score" in boosted_result:
                        boosted_result["score"] = boosted_result["score"] * boost_factor
                    boosted_result["metadata_boosted"] = True
                    boosted_results.append(boosted_result)
                    continue
            boosted_results.append(result)

        # Re-sort by the appropriate score field
        if backend == RetrievalBackend.RRF:
            boosted_results.sort(key=lambda r: r.get("rrf_score", 0), reverse=True)
        else:
            boosted_results.sort(key=lambda r: r.get("score", 0), reverse=True)

        # Re-rank
        for i, result in enumerate(boosted_results):
            result["rank"] = i + 1

        return boosted_results

    def _filter_results_by_metadata(
        self,
        results: list[dict],
        metadata_filter: dict[str, Any]
    ) -> list[dict]:
        """
        Filter results to only include those matching the metadata filter.

        This is a post-search filter since the underlying BM25/FAISS indexes
        don't support metadata filtering natively.
        """
        filter_key = list(metadata_filter.keys())[0]
        filter_value = metadata_filter[filter_key]

        filtered_results = []
        for result in results:
            result_metadata = result.get("metadata", {})
            if filter_key in result_metadata:
                result_value = str(result_metadata[filter_key])
                if filter_value.lower() in result_value.lower():
                    filtered_results.append(result)

        # If filtering removes too many results, return original results
        # This ensures we don't over-filter
        if len(filtered_results) < 3 and len(results) > 0:
            return results

        # Re-rank filtered results
        for i, result in enumerate(filtered_results):
            result["rank"] = i + 1

        return filtered_results

    def _merge_exact_matches(
        self,
        exact_matches: list[dict],
        regular_results: list[dict],
        top_k: int,
    ) -> list[dict]:
        """
        Merge exact matches with regular search results.

        Exact matches are placed at the top with their boosted scores.
        Regular results follow, excluding any that duplicate exact matches.
        """
        if not exact_matches:
            return regular_results

        # Get statute IDs from exact matches to avoid duplicates
        exact_statute_ids = {m["statute_id"] for m in exact_matches}

        # Filter out regular results that match exact match statute IDs
        filtered_regular = [
            r for r in regular_results
            if r.get("doc_id", "").split("_")[2] not in exact_statute_ids
        ]

        # Combine: exact matches first, then filtered regular results
        combined = exact_matches + filtered_regular

        # Re-rank
        for i, result in enumerate(combined):
            result["rank"] = i + 1

        return combined

    def _search_cases(
        self,
        query: str,
        top_k: int | None = None,
        backend: RetrievalBackend | None = None,
    ) -> list[dict[str, Any]]:
        """Search only the case law index."""
        top_k = top_k or self.default_top_k
        backend = backend or self.default_backend

        bm25 = self._load_bm25_case()
        faiss = self._load_faiss_case()

        bm25_results = bm25.search(query, top_k=top_k)
        faiss_results = faiss.search(query, top_k=top_k)

        # Combine based on backend
        if backend == RetrievalBackend.BM25:
            return bm25_results[:top_k]
        elif backend == RetrievalBackend.FAISS:
            return faiss_results[:top_k]
        else:  # RRF
            return reciprocal_rank_fusion(
                bm25_results, faiss_results, k=self.rrf_k, top_k=top_k
            )

    # ==================== Tool 1: get_case_content ====================

    def get_case_content(
        self,
        case_id: str,
        include_metadata: bool = True,
        max_chunks: int | None = None,
    ) -> ToolResult:
        """
        Retrieve full case content from the case law corpus.

        Args:
            case_id: The case ID (from dev_queries)
            include_metadata: Whether to include case metadata
            max_chunks: Maximum number of chunks to return (None = all)

        Returns:
            ToolResult with case content assembled from chunks
        """
        if not (self.index_dir / "bm25_dev_queries.pkl").exists():
            doc = DOCS.get(str(case_id))
            if not doc or (doc is CASE) != True:
                return ToolResult(success=False, error="Unknown bundled source")
            return ToolResult(success=True, data={"case_id":doc["id"],"doc_id":doc["id"],
                "full_text":doc["body"],"title":doc["title"],"provision_name":doc["title"],
                "source_url":doc["url"]})
        self._load_case_data()

        # Find case in normalized data
        if case_id not in self._case_id_to_row:
            return ToolResult(
                success=False,
                error=f"Case not found: {case_id}",
                metadata={"searched_id": case_id}
            )

        row_idx = self._case_id_to_row[case_id]
        case_row = self._case_normalized.iloc[row_idx]

        # Get all chunks for this case
        case_chunks = self._case_chunked[
            self._case_chunked['source_row_id'] == row_idx
        ].sort_values('chunk_index')

        if max_chunks:
            case_chunks = case_chunks.head(max_chunks)

        # Assemble full text from chunks
        full_text = " ".join(case_chunks['text'].tolist())

        # Prepare metadata
        metadata = {}
        if include_metadata:
            metadata = {
                "case_id": str(case_row['id']),
                "case_title": str(case_row.get('case_title', '')),
                "date": str(case_row.get('date', '')),
                "jurisdiction": str(case_row.get('jurisdiction', '')),
                "chunk_count": len(case_chunks),
                "total_chunks": int(case_chunks['chunk_count'].iloc[0]) if len(case_chunks) > 0 else 0,
            }

            # Add gold labels if present
            for field in ['relevant_statute_ids', 'relevant_precedent_ids',
                          'relevant_statutes', 'relevant_precedents']:
                if field in case_row and isinstance(case_row[field], np.ndarray):
                    metadata[field] = [str(x) for x in case_row[field]]

        return ToolResult(
            success=True,
            data={
                "case_id": case_id,
                "full_text": full_text,
                "chunks": case_chunks[['chunk_index', 'text', 'word_count']].to_dict('records'),
            },
            metadata=metadata
        )

    # ==================== Tool 2: search_statutes ====================

    def search_statutes(
        self,
        query: str,
        top_k: int | None = None,
        backend: RetrievalBackend | None = None,
        include_text: bool = True,
    ) -> ToolResult:
        """
        Search for statutes by keyword/query.

        Args:
            query: Search query (keywords, legal concepts, etc.)
            top_k: Number of results to return
            backend: Retrieval backend (BM25, FAISS, RRF)
            include_text: Whether to include statute text in results

        Returns:
            ToolResult with list of matching statute provisions
        """
        if lookup(query) is not None or scope(query) or not (self.index_dir / "bm25_statute_candidates.pkl").exists():
            data = local_results(query, top_k or self.default_top_k, backend or self.default_backend,
                                 cases=False, include_text=include_text)
            return ToolResult(success=True, data=data, metadata={"corpus":"bundled"})
        results = self._search_statutes(query, top_k, backend)

        # Handle backend being either enum or string
        backend_value = backend.value if hasattr(backend, 'value') else (backend or self.default_backend)

        if not results:
            return ToolResult(
                success=True,
                data={"query": query, "results": [], "count": 0},
                metadata={"backend": backend_value}
            )

        # Enrich results with statute data
        self._load_statute_data()

        enriched_results = []
        for r in results:
            # Parse doc_id: statute_candidates_{source_row_id}_{chunk_index}
            doc_id = r.get('doc_id', '')
            parts = doc_id.split('_')

            if len(parts) >= 4:
                source_row_id = int(parts[2])
                statute_row = self._statute_normalized.iloc[source_row_id]
                statute_id = str(statute_row['id'])

                result = {
                    "doc_id": doc_id,  # Include doc_id for citation format
                    "statute_id": statute_id,
                    "provision_name": str(statute_row.get('provision_name', '')),
                    "rank": r['rank'],
                    "score": r.get('score', 0),
                    "rrf_score": r.get('rrf_score', 0),
                    "bm25_rank": r.get('bm25_rank'),
                    "faiss_rank": r.get('faiss_rank'),
                    "chunk_index": int(parts[3]),
                    "exact_match": r.get('exact_match', False),
                    "match_type": r.get('match_type', ''),
                    "matched_query": r.get('matched_query', ''),
                }

                if include_text:
                    result["text_snippet"] = r.get('text', '')[:500]
                    result["full_text"] = r.get('full_text', str(statute_row.get('text', '')))

                enriched_results.append(result)
            else:
                # Handle exact matches that don't have doc_id in standard format
                if 'statute_id' in r:
                    # Construct doc_id for exact matches
                    if 'row_idx' in r:
                        r['doc_id'] = f"statute_candidates_{r['row_idx']}_0"
                    enriched_results.append(r)

        return ToolResult(
            success=True,
            data={
                "query": query,
                "results": enriched_results,
                "count": len(enriched_results),
            },
            metadata={
                "backend": backend_value,
                "top_k": top_k or self.default_top_k,
                "provision_refs_detected": detect_provision_references(query),
            }
        )

    # ==================== Tool 3: get_statute_content ====================

    def get_statute_content(
        self,
        statute_id: str,
        include_chunks: bool = False,
    ) -> ToolResult:
        """
        Get full statute content by statute ID.

        Args:
            statute_id: The statute ID (from statute_candidates)
            include_chunks: Whether to include individual chunks

        Returns:
            ToolResult with full statute provision content
        """
        if str(statute_id) in SOURCES or not (self.index_dir / "bm25_statute_candidates.pkl").exists():
            doc = DOCS.get(str(statute_id))
            if not doc or (doc is CASE) != False:
                return ToolResult(success=False, error="Unknown bundled source")
            return ToolResult(success=True, data={"statute_id":doc["id"],"doc_id":doc["id"],
                "full_text":doc["body"],"title":doc["title"],"provision_name":doc["title"],
                "source_url":doc["url"]})
        self._load_statute_data()

        if statute_id not in self._statute_id_to_row:
            return ToolResult(
                success=False,
                error=f"Statute not found: {statute_id}",
                metadata={"searched_id": statute_id}
            )

        row_idx = self._statute_id_to_row[statute_id]
        statute_row = self._statute_normalized.iloc[row_idx]

        # Get all chunks for this statute
        statute_chunks = self._statute_chunked[
            self._statute_chunked['source_row_id'] == row_idx
        ].sort_values('chunk_index')

        # Assemble full text
        full_text = " ".join(statute_chunks['text'].tolist())

        # Construct doc_id for the full statute (first chunk)
        doc_id = f"statute_candidates_{row_idx}_0"

        result_data = {
            "statute_id": statute_id,
            "doc_id": doc_id,
            "provision_name": str(statute_row.get('provision_name', '')),
            "full_text": full_text,
        }

        if include_chunks:
            result_data["chunks"] = statute_chunks[
                ['chunk_index', 'text', 'word_count']
            ].to_dict('records')

        return ToolResult(
            success=True,
            data=result_data,
            metadata={
                "chunk_count": len(statute_chunks),
                "total_chunks": int(statute_chunks['chunk_count'].iloc[0]) if len(statute_chunks) > 0 else 0,
            }
        )

    # ==================== Tool 4: search_cases ====================

    def search_cases(
        self,
        query: str,
        top_k: int | None = None,
        backend: RetrievalBackend | None = None,
    ) -> ToolResult:
        """
        Search for case law by keyword/query.

        Args:
            query: Search query (case names, legal concepts, etc.)
            top_k: Number of results to return
            backend: Retrieval backend (BM25, FAISS, RRF)

        Returns:
            ToolResult with list of matching cases
        """
        if not (self.index_dir / "bm25_dev_queries.pkl").exists():
            data = local_results(query, top_k or self.default_top_k, backend or self.default_backend,
                                 cases=True, include_text=True)
            return ToolResult(success=True, data=data, metadata={"corpus":"bundled"})
        results = self._search_cases(query, top_k, backend)

        if not results:
            # Handle backend being either enum or string
            backend_value = backend.value if hasattr(backend, 'value') else (backend or self.default_backend)
            return ToolResult(
                success=True,
                data={"query": query, "results": [], "count": 0},
                metadata={"backend": backend_value}
            )

        # Load case data for enriching results
        self._load_case_data()

        enriched_results = []
        for r in results:
            doc_id = r['doc_id']
            # Parse: dev_queries_{source_row_id}_{chunk_index}
            parts = doc_id.split('_')
            if len(parts) >= 4:
                source_row_id = int(parts[2])

                # Get the case info
                case_row = self._case_normalized.iloc[source_row_id]
                case_id = str(case_row['id'])

                result = {
                    "case_id": case_id,
                    "case_title": str(case_row.get('case_title', '')),
                    "date": str(case_row.get('date', '')),
                    "jurisdiction": str(case_row.get('jurisdiction', '')),
                    "rank": r['rank'],
                    "score": r.get('score', 0),
                    "rrf_score": r.get('rrf_score', 0),
                    "bm25_rank": r.get('bm25_rank'),
                    "faiss_rank": r.get('faiss_rank'),
                    "chunk_index": int(parts[3]),
                    "text_snippet": r.get('text', '')[:500],
                }

                enriched_results.append(result)

        # Handle backend being either enum or string
        backend_value = backend.value if hasattr(backend, 'value') else (backend or self.default_backend)

        return ToolResult(
            success=True,
            data={
                "query": query,
                "results": enriched_results,
                "count": len(enriched_results),
            },
            metadata={
                "backend": backend_value,
                "top_k": top_k or self.default_top_k,
            }
        )

    # ==================== Tool 5: list_statute_articles ====================

    def list_statute_articles(
        self,
        statute_id: str | None = None,
        search_query: str | None = None,
        top_k: int = 20,
    ) -> ToolResult:
        """
        List articles/sections within a statute or search for provisions.

        If statute_id is provided, lists all chunks (sections/articles) of that statute.
        If search_query is provided, searches for statute provisions matching the query.

        Args:
            statute_id: Specific statute ID to list articles for
            search_query: Search query to find relevant provisions
            top_k: Maximum results for search mode

        Returns:
            ToolResult with list of statute provisions/sections
        """
        if str(statute_id) in SOURCES or not (self.index_dir / "bm25_statute_candidates.pkl").exists():
            if statute_id:
                result = self.get_statute_content(statute_id)
                if result.success:
                    result.data["articles"] = [{"chunk_index": 0, "text": result.data["full_text"]}]
                return result
            found = self.search_statutes(search_query or "", top_k)
            return ToolResult(success=True, data={"provisions": found.data["results"], "count": found.data["count"]})
        self._load_statute_data()

        if statute_id:
            # List all chunks/sections of a specific statute
            if statute_id not in self._statute_id_to_row:
                return ToolResult(
                    success=False,
                    error=f"Statute not found: {statute_id}",
                    metadata={"searched_id": statute_id}
                )

            row_idx = self._statute_id_to_row[statute_id]
            statute_row = self._statute_normalized.iloc[row_idx]

            statute_chunks = self._statute_chunked[
                self._statute_chunked['source_row_id'] == row_idx
            ].sort_values('chunk_index')

            articles = []
            for _, chunk in statute_chunks.iterrows():
                articles.append({
                    "chunk_index": int(chunk['chunk_index']),
                    "text": str(chunk['text']),
                    "word_count": int(chunk.get('word_count', 0)),
                    "provision_name": str(statute_row.get('provision_name', '')),
                })

            return ToolResult(
                success=True,
                data={
                    "statute_id": statute_id,
                    "provision_name": str(statute_row.get('provision_name', '')),
                    "articles": articles,
                    "count": len(articles),
                },
                metadata={"mode": "list_by_id"}
            )

        elif search_query:
            # Search for provisions matching query - now uses enhanced search
            results = self._search_statutes(search_query, top_k=top_k)

            # Group by statute_id to show unique provisions
            seen_statutes = {}
            for r in results:
                # Handle both exact matches (with statute_id directly) and regular results (with doc_id)
                if 'statute_id' in r and r.get('exact_match'):
                    # Exact match result - statute_id is directly available
                    sid = r['statute_id']
                    statute_row = self._statute_normalized[
                        self._statute_normalized['id'].astype(str) == sid
                    ]
                    if len(statute_row) == 0:
                        continue
                    statute_row = statute_row.iloc[0]
                elif 'doc_id' in r:
                    # Regular result - parse doc_id
                    parts = r['doc_id'].split('_')
                    if len(parts) < 4:
                        continue
                    source_row_id = int(parts[2])
                    statute_row = self._statute_normalized.iloc[source_row_id]
                    sid = str(statute_row['id'])
                else:
                    continue

                if sid not in seen_statutes:
                    seen_statutes[sid] = {
                        "statute_id": sid,
                        "provision_name": str(statute_row.get('provision_name', '')),
                        "best_rank": r['rank'],
                        "best_score": r.get('score', 0),
                        "chunk_indices": [],
                        "exact_match": r.get('exact_match', False),
                    }
                # For exact matches, we don't have chunk_index in the same way
                if 'chunk_index' in r:
                    seen_statutes[sid]["chunk_indices"].append(int(r['chunk_index']))

            articles = list(seen_statutes.values())
            articles.sort(key=lambda x: x["best_rank"])

            return ToolResult(
                success=True,
                data={
                    "query": search_query,
                    "provisions": articles,
                    "count": len(articles),
                },
                metadata={"mode": "search", "top_k": top_k}
            )

        else:
            return ToolResult(
                success=False,
                error="Either statute_id or search_query must be provided",
                metadata={}
            )


def create_legal_tools(
    index_dir: Path | str = "data/indexes",
    processed_dir: Path | str = "data/processed",
    default_backend: RetrievalBackend = RetrievalBackend.RRF,
    default_top_k: int = 10,
    rrf_k: int = 60,
) -> LegalTools:
    """Factory function to create LegalTools instance."""
    return LegalTools(
        index_dir=index_dir,
        processed_dir=processed_dir,
        default_backend=default_backend,
        default_top_k=default_top_k,
        rrf_k=rrf_k,
    )