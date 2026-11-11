# Constitution Corpus Coverage Audit Report

**Date**: 2026-10-30  
**Project**: Indian Legal Agentic RAG  
**Data Source**: `data/raw/statute_candidates.parquet` (936 provisions, 94 Constitution articles)

---

## Executive Summary

The corpus contains **94 Constitution articles** but has **significant gaps** in fundamental rights coverage. **5 out of 22** target fundamental rights articles are **completely missing** from the raw data. Additionally, **retrieval is broken** - neither BM25 nor FAISS can reliably retrieve the correct article when queried by article number.

---

## Audit Table: Fundamental Rights Articles

| # | Provision | Category | Raw Source | Processed | BM25 Index | FAISS Index | Metadata Correct | Retrieval Works |
|---|-----------|----------|------------|-----------|------------|-------------|------------------|-----------------|
| 1 | **Article 12** | Right to Equality - Definition of State | ✅ Found (id=609139) | ✅ 2 chunks | ⚠️ 2 chunks (1 false positive) | ⚠️ 2 chunks (1 false positive) | ✅ Correct | ❌ No |
| 2 | **Article 13** | Right to Equality - Laws inconsistent with FR | ✅ Found (id=134715) | ✅ 6 chunks | ⚠️ 6 chunks (5 false positives) | ⚠️ 6 chunks (5 false positives) | ✅ Correct | ❌ No |
| 3 | **Article 14** | Right to Equality - Equality before law | ✅ Found (id=367586) | ✅ 7 chunks | ⚠️ 7 chunks (6 false positives) | ⚠️ 7 chunks (6 false positives) | ✅ Correct | ❌ BM25: No, FAISS: Partial |
| 4 | **Article 15** | Right to Equality - Prohibition of discrimination | ✅ Found (id=609295) | ✅ 2 chunks | ⚠️ 2 chunks (1 false positive) | ⚠️ 2 chunks (1 false positive) | ✅ Correct | ❌ No |
| 5 | **Article 16** | Right to Equality - Equality of opportunity | ✅ Found (id=211089) | ✅ 3 chunks | ⚠️ 3 chunks (2 false positives) | ⚠️ 3 chunks (2 false positives) | ✅ Correct | ❌ No |
| 6 | **Article 17** | Right to Equality - Abolition of Untouchability | ✅ Found (id=1987997) | ✅ 1 chunk | ✅ 1 chunk | ✅ 1 chunk | ✅ Correct | ❌ No |
| 7 | **Article 18** | Right to Equality - **Abolition of Titles** | ❌ **MISSING** (found Art 181, 182) | ❌ **MISSING** | ❌ False positives only | ❌ False positives only | ❌ Wrong (Art 181/182) | ❌ No |
| 8 | **Article 19** | Right to Freedom - Protection of certain rights | ✅ Found (id=1218090) | ✅ 3 chunks | ⚠️ 3 chunks (1 false positive) | ⚠️ 3 chunks (1 false positive) | ✅ Correct | ❌ No |
| 9 | **Article 20** | Right to Freedom - Protection in conviction | ✅ Found (id=655638) | ✅ 1 chunk | ✅ 1 chunk | ✅ 1 chunk | ✅ Correct | ❌ No |
| 10 | **Article 21** | Right to Freedom - Life & personal liberty | ✅ Found (id=1199182) | ✅ 4 chunks | ⚠️ 4 chunks (3 false positives) | ⚠️ 4 chunks (3 false positives) | ✅ Correct | ❌ No |
| 11 | **Article 21A** | **Right to Education** | ❌ **MISSING** | ❌ **MISSING** | ❌ Not indexed | ❌ Not indexed | ❌ N/A | ❌ No |
| 12 | **Article 22** | Right to Freedom - Protection against arrest | ✅ Found (id=581566) | ✅ 7 chunks | ⚠️ 7 chunks (5 false positives) | ⚠️ 7 chunks (5 false positives) | ✅ Correct | ❌ No |
| 13 | **Article 23** | Right against Exploitation - Traffic in humans | ✅ Found (id=1071750) | ✅ 3 chunks | ⚠️ 3 chunks (2 false positives) | ⚠️ 3 chunks (2 false positives) | ✅ Correct | ❌ No |
| 14 | **Article 24** | Right against Exploitation - **Child labor prohibition** | ❌ **MISSING** (found Art 243*) | ❌ **MISSING** | ❌ False positives only | ❌ False positives only | ❌ Wrong (Art 243*) | ❌ No |
| 15 | **Article 25** | Freedom of Religion - Freedom of conscience | ✅ Found (id=631708) | ✅ 2 chunks | ⚠️ 2 chunks (1 false positive) | ⚠️ 2 chunks (1 false positive) | ✅ Correct | ❌ No |
| 16 | **Article 26** | Freedom of Religion - Manage religious affairs | ✅ Found (id=1858991) | ✅ 2 chunks | ⚠️ 2 chunks (1 false positive) | ⚠️ 2 chunks (1 false positive) | ✅ Correct | ❌ No |
| 17 | **Article 27** | Freedom of Religion - **Tax exemption for religion** | ❌ **MISSING** | ❌ **MISSING** | ❌ Not indexed | ❌ Not indexed | ❌ N/A | ❌ No |
| 18 | **Article 28** | Freedom of Religion - **Religious instruction attendance** | ❌ **MISSING** (found Art 286) | ❌ **MISSING** | ❌ False positive only | ❌ False positive only | ❌ Wrong (Art 286) | ❌ No |
| 19 | **Article 29** | Cultural/Educational - Minority interests | ✅ Found (id=1888152) | ✅ 3 chunks | ⚠️ 3 chunks (2 false positives) | ⚠️ 3 chunks (2 false positives) | ✅ Correct | ❌ No |
| 20 | **Article 30** | Cultural/Educational - Minority education rights | ✅ Found (id=1983234) | ✅ 5 chunks | ⚠️ 5 chunks (3 false positives) | ⚠️ 5 chunks (3 false positives) | ✅ Correct | ❌ No |
| 21 | **Article 32** | Right to Constitutional Remedies | ✅ Found (id=981147) | ✅ 6 chunks | ⚠️ 6 chunks (5 false positives) | ⚠️ 6 chunks (5 false positives) | ✅ Correct | ❌ No |

---

## Legend
- ✅ = Present and correct
- ⚠️ = Present but with false positives (other articles containing the number in text)
- ❌ = Missing or incorrect
- **Bold** = Critical gap (article completely missing from corpus)

---

## Key Findings

### 1. Missing Articles (5/22 = 23% gap)
| Article | Title | Status |
|---------|-------|--------|
| **Article 18** | Abolition of Titles | **Completely missing** - only Articles 181, 182 present |
| **Article 21A** | Right to Education | **Completely missing** |
| **Article 24** | Prohibition of child labor | **Missing** - only Panchayat Articles (243*) present |
| **Article 27** | Freedom from religious taxes | **Completely missing** |
| **Article 28** | Religious instruction in schools | **Missing** - only Article 286 (tax on goods) present |

### 2. False Positive Problem in Indexes
Both BM25 and FAISS indexes contain **false positives** - documents where the article number appears in the text but the document is NOT that article. Examples:
- Searching "Article 14" returns Article 143, 145, 317, etc.
- Searching "Article 24" returns Article 243, 243P, 243Q, 245, 246
- Searching "Article 18" returns Article 181, 182
- Searching "Article 28" returns Article 286

### 3. Retrieval Failure
**Neither BM25 nor FAISS can reliably retrieve the correct article** when queried by article number. The top results are almost always unrelated provisions (e.g., Prevention of Food Adulteration Act, Income Tax Act).

**Root cause**: The BM25 tokenization and FAISS embeddings don't distinguish between "Article 14" as a provision name vs "Article 14" mentioned in text of another article.

### 4. "Fundamental Rights" Query Results
**BM25 Top 5**:
1. dev_queries (test queries) - not actual Constitution articles
2. **Article 13** - "Laws inconsistent with fundamental rights" ✅
3. dev_queries
4. dev_queries

**FAISS Top 5**:
1. dev_queries
2. dev_queries  
3. **Article 41** - Directive Principle (Right to work/education)
4. dev_queries
5. dev_queries
6. **Article 26** - Freedom to manage religious affairs ✅
7. **Article 32** - Constitutional Remedies ✅

**Problem**: The query returns mostly `dev_queries` (test/development queries) rather than the actual fundamental rights articles. The statute_candidates (actual Constitution) appear at lower ranks.

---

## Recommendations

### Priority 1: Add Missing Articles
Source the missing 5 fundamental rights articles and add to `data/raw/statute_candidates.parquet`:
- Article 18 (Abolition of Titles)
- Article 21A (Right to Education) 
- Article 24 (Prohibition of child labor)
- Article 27 (Freedom from religious taxes)
- Article 28 (Religious instruction attendance)

### Priority 2: Fix Retrieval
Options:
1. **Add article_number field** to metadata and filter by exact match during search
2. **Use provision_name as primary search field** with higher weight in BM25
3. **Implement hybrid search** with metadata filtering (statute_id = "Constitution", article_number = X)
4. **Re-chunk Constitution articles** as single chunks (not split) to improve retrieval

### Priority 3: Clean Indexes
- Remove `dev_queries` from production indexes or separate into different index
- Ensure only `statute_candidates` are in the main legal corpus index
- Rebuild indexes after fixing raw data

### Priority 4: Metadata Enhancement
Add structured fields to all Constitution articles:
- `statute_id`: "CONSTITUTION_OF_INDIA_1949"
- `statute_name`: "Constitution of India, 1949"
- `part`: "PART_III" (for fundamental rights)
- `article_number`: "12", "13", etc. (as integer)
- `article_title`: "Definition of State", "Laws inconsistent with fundamental rights", etc.

---

## Index Statistics

| Index | Documents | Constitution Articles | Other Sources |
|-------|-----------|----------------------|---------------|
| BM25 | 7,218 | ~107 chunks (94 articles) | dev_queries, indiclegalqa |
| FAISS | 7,218 | ~107 chunks (94 articles) | dev_queries, indiclegalqa |

The indexes contain mixed sources. For legal RAG, the statute_candidates (Constitution + statutes) should be in a separate index from dev_queries (test queries) and indiclegalqa (QA pairs).

---

## Files Referenced
- `data/raw/statute_candidates.parquet` - Raw source (936 provisions)
- `data/processed/statute_candidates_chunked.parquet` - Processed chunks (2,034 chunks)
- `data/indexes/bm25_index.pkl` - BM25 index (35.9 MB)
- `data/indexes/faiss_index.faiss` - FAISS index (10.6 MB)
- `data/indexes/faiss_index.meta.json` - FAISS metadata
- `src/indian_legal_rag/retrieval/` - Retrieval code