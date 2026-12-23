"""The SciSpacy pipeline (steps 5 to 9), with the real NER models.

The linker is the real one, on a tiny knowledge base instead of UMLS.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pytest
import scispacy.linking
from scispacy.candidate_generation import (
    CandidateGenerator,
    LinkerPaths,
    create_tfidf_ann_index,
    load_approximate_nearest_neighbours_index,
)
from scispacy.linking_utils import KnowledgeBase
from sklearn.feature_extraction.text import TfidfVectorizer

from utils.mentions_extractor import MentionsExtractorSciSpacy

CONCEPTS = {"C0035372": "Rett syndrome", "C1417460": "MECP2", "C5399721": "trofinetide"}
SENTENCES = [
    "Trofinetide improved behaviour in patients with Rett syndrome.",
    "MECP2 mutations cause Rett syndrome.",
]
ENTITIES = {
    "101_1": [
        ["Rett syndrome", "DISEASE", 6, 8, "bc5cdr"],
        ["Trofinetide", "SIMPLE_CHEMICAL", 0, 1, "bionlp13cg"],
        ["patients", "ORGANISM", 4, 5, "bionlp13cg"],
    ],
    "101_2": [
        ["MECP2 mutations", "GGP", 0, 2, "craft"],
        ["Rett syndrome", "DISEASE", 3, 5, "bc5cdr"],
        ["MECP2 mutations", "DNA", 0, 2, "jnlpba"],
        ["MECP2", "CANCER", 0, 1, "bionlp13cg"],
    ],
}
OTHER_LINKERS = ["mesh", "rxnorm", "go", "hpo", "drugbank", "gs", "ncbi", "snomed"]


def aliases(name):
    # The vectorizer ignores the character 3-grams of fewer than 10 aliases
    return [name] + [f"{name} type {i}" for i in range(12)]


@pytest.fixture
def linker(monkeypatch, tmp_path):
    """Make every SciSpacy linker use the tiny knowledge base."""
    folder = tmp_path / "linker"
    folder.mkdir()
    lines = [
        json.dumps(
            {
                "concept_id": cui,
                "canonical_name": name,
                "aliases": aliases(name),
                "types": ["T047"],
                "definition": f"About {name}.",
            }
        )
        for cui, name in CONCEPTS.items()
    ]
    (folder / "kb.jsonl").write_text("\n".join(lines))
    kb = KnowledgeBase(str(folder / "kb.jsonl"))
    create_tfidf_ann_index(str(folder), kb)
    # Load the files from disk, as scispacy does
    paths = LinkerPaths(
        ann_index=str(folder / "nmslib_index.bin"),
        tfidf_vectorizer=str(folder / "tfidf_vectorizer.joblib"),
        tfidf_vectors=str(folder / "tfidf_vectors_sparse.npz"),
        concept_aliases_list=str(folder / "concept_aliases.json"),
    )
    generator = CandidateGenerator(
        ann_index=load_approximate_nearest_neighbours_index(paths),
        tfidf_vectorizer=joblib.load(paths.tfidf_vectorizer),
        ann_concept_aliases_list=json.loads(
            Path(paths.concept_aliases_list).read_text()
        ),
        kb=kb,
    )
    monkeypatch.setattr(scispacy.linking, "CandidateGenerator", lambda name: generator)


def test_scispacy_pipeline(run_script, linker, tmp_path):
    abstracts = tmp_path / "output/abstracts/d"
    abstracts.mkdir(parents=True)
    record = {"abstract_tokenized": SENTENCES, "sentence_ids": ["101_1", "101_2"]}
    (abstracts / "rett.json").write_text(json.dumps({"101": record}))
    (abstracts / "rett_checked_pmids.json").write_text('["101"]')

    run_script("5_mention_extraction_scispacy.py", "--date", "d", "--linker", "umls")
    output = tmp_path / "output/mentions_extraction/d/scispacy"
    mentions = json.loads((output / "linking/umls/rett.json").read_text())
    # The exact entities of the pinned models: a difference means that the results of
    # the pipeline change
    assert {id_: s["entities"] for id_, s in mentions["101"].items()} == ENTITIES

    # The other linkers find nothing
    for name in OTHER_LINKERS:
        for sentence in mentions["101"].values():
            sentence["linked_entities"] = [
                {name: dict.fromkeys(next(iter(entity.values())), [])}
                for entity in sentence["linked_entities"]
            ]
        (output / "linking" / name).mkdir()
        (output / "linking" / name / "rett.json").write_text(json.dumps(mentions))
    run_script("6_entity_linking_merge.py", "--date", "d")
    run_script("7_group_ne_tags.py", "--date", "d")
    run_script("8_sampling_linking_codes.py", "--date", "d")
    run_script("9_cooccurrence_extraction.py", "--date", "d", "--pipeline", "scispacy")

    for file_name in ("rett.json", "narrow_rett.json"):
        graph = json.loads((output / "cooccurrence" / file_name).read_text())
        assert {
            frozenset(edge["textual_pair"]): edge["sentence_ids"]
            for edge in graph.values()
        } == {
            frozenset({"trofinetide", "Rett syndrome"}): ["101_1"],
            # Counted for both "MECP2" and "MECP2 mutations"
            frozenset({"MECP2", "Rett syndrome"}): ["101_2", "101_2"],
        }


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="Unknown type"):
        MentionsExtractorSciSpacy("foo", "umls")


@pytest.mark.filterwarnings("ignore:Trying to unpickle")
def test_linkers_created_with_old_scikit_learn_still_work():
    # Created by scikit-learn 0.23.2, like the existing UMLS linkers, by fitting `new`
    path = Path(__file__).parent / "data/tfidf_vectorizer_sklearn_0.23.2.joblib"
    old = joblib.load(path)
    new = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 3), min_df=10, dtype=np.float32
    ).fit(alias for name in CONCEPTS.values() for alias in aliases(name))
    mentions = ["Rett syndrome", "MECP2", "atypical rett-syndrome"]
    np.testing.assert_allclose(
        old.transform(mentions).toarray(), new.transform(mentions).toarray(), rtol=1e-6
    )
