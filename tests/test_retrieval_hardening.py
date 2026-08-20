"""Unit tests for retrieval hardening that does not require a live database."""

import asyncio

from services.evaluation.retrieval_benchmark import load_retrieval_annotations
from services.search.facet_coverage import facet_coverage_search
from services.search.adaptive import should_use_multi_query
from services.search.section_merge import _section_group_key
from services.search.scoring import _tokenize_query


def test_question_stopwords_do_not_become_retrieval_terms():
    terms = _tokenize_query("How does PCA project data onto principal components?")

    assert "how" not in terms
    assert "does" not in terms
    assert "pca" in terms
    assert "principal" in terms


def test_section_merge_keeps_unrelated_sibling_titles_separate():
    common = {"source_file": "svm.pdf", "parent_id": "root"}

    assert _section_group_key({**common, "title": "Margins: Intuition"}) != _section_group_key({**common, "title": "Kernels"})
    assert _section_group_key({**common, "title": "Kernels"}) == _section_group_key({**common, "title": "Kernels (part 2/3)"})


def test_retrieval_annotation_file_has_public_question_provenance_for_36_cases():
    annotations = load_retrieval_annotations()

    assert annotations["version"] == "retrieval_cs229_v2_public_learning_questions"
    assert len(annotations["cases"]) == 36
    assert all(case["provenance"]["source_url"].startswith("https://stats.stackexchange.com/questions/") for case in annotations["cases"])


def test_adaptive_rag_uses_rrf_only_for_explicit_multi_aspect_questions():
    assert not should_use_multi_query("Why does SVM use a large margin?")
    assert should_use_multi_query("Compare a linear and RBF kernel for SVM.")


def test_facet_quota_reserves_distinct_facet_candidates(monkeypatch):
    async def fake_rrf(*_args, **_kwargs):
        return [{"id": "global", "title": "Global"}]

    async def fake_hybrid(_db, _course_id, query, limit=3):
        return [{"id": f"facet:{query}", "title": query}]

    monkeypatch.setattr("services.search.facet_coverage.rag_fusion_search", fake_rrf)
    monkeypatch.setattr("services.search.facet_coverage.hybrid_search", fake_hybrid)

    results = asyncio.run(facet_coverage_search(None, "course", "PCA projection and reconstruction", limit=3, include_llm_variants=False))

    assert results[0]["facet_strategy"] == "quota"
    assert len({result["id"] for result in results}) == len(results)
