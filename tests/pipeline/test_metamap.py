"""The MetaMap pipeline (steps 5, 6 and 9), with MetaMap Lite itself replaced."""

import json

import pymetamap
import pytest
from pymetamap import ConceptLiteMMI

from utils.metamap_concepts_utils import check_expansion, merge_sequent_entities

SENTENCE = "Rett syndrome is caused by MECP2 mutations."


def position(text, sentence=SENTENCE):
    """Return the MetaMap Lite position of ``text``, which counts from 1."""
    return f"{sentence.index(text) + 1}/{len(text)}"


class FakeMetaMapLite:
    """Finds four concepts in every sentence."""

    def extract_concepts(self, sentences, restrict_to_sts=None):
        concepts = [
            ("3.5", "Rett Syndrome", "C0035372", "[dsyn]", "Rett syndrome"),
            ("2.1", "MECP2 gene", "C1417460", "[gngm]", "MECP2"),
            ("1.2", "Mutation", "C0026882", "[genf]", "mutations"),
            ("0.1", "Causing", "C0678227", "[ftcn]", "caused"),
        ]
        return [
            ConceptLiteMMI.from_mmi(
                f"0|MMI|{score}|{name}|{cui}|{types}|{text}|{position(text)}|"
            )
            for score, name, cui, types, text in concepts
        ], None


def test_metamap_pipeline(run_script, monkeypatch, tmp_path):
    monkeypatch.setattr(
        pymetamap.MetaMapLite, "get_instance", lambda _: FakeMetaMapLite()
    )
    abstracts = tmp_path / "output/abstracts/d"
    abstracts.mkdir(parents=True)
    record = {
        "abstract_tokenized": [SENTENCE, SENTENCE],
        "sentence_ids": ["101_1", "101_2"],
    }
    (abstracts / "rett.json").write_text(json.dumps({"101": record}))
    (abstracts / "rett_checked_pmids.json").write_text('["101"]')

    metamap = ("--metamap_path", "unused/")
    run_script("5_mention_extraction_metamap.py", "--date", "d", *metamap)
    merge = ("--disease", "rett", "--entity_expansion", "1")
    run_script("6_mention_merge_metamap.py", "--date", "d", *merge)
    run_script("9_cooccurrence_extraction.py", "--date", "d", "--pipeline", "metamap")

    output = tmp_path / "output/mentions_extraction/d/metamap"
    entities = json.loads((output / "merged_entities/rett.json").read_text())["101_1"]
    # The low-score concept is dropped and the adjacent ones are merged
    assert {key: entity["cui"] for key, entity in entities.items()} == {
        position("Rett syndrome"): "C0035372",
        position("MECP2 mutations"): "C1417460||C0026882",
    }
    graph = json.loads((output / "cooccurrence/rett.json").read_text())
    pair = graph["C0035372_C1417460_C0026882"]
    assert list(graph) == ["C0035372_C1417460_C0026882"]
    assert (pair["frequency"], pair["sentence_ids"]) == (2, ["101_1", "101_2"])


@pytest.mark.parametrize(
    ("sentence", "entity", "expanded"),
    [
        ("The anti-MECP2 antibody rose.", "MECP2", "anti-MECP2"),
        ("anti-MECP2 antibodies rose.", "MECP2", "anti-MECP2"),
        ("We studied MECP2.", "MECP2", "MECP2"),
        ("We studied MECP2-null", "MECP2", "MECP2-null"),
    ],
)
def test_entities_expand_to_whole_words(sentence, entity, expanded):
    changed, new_position = check_expansion(position(entity, sentence), sentence)
    assert new_position == position(expanded, sentence)
    assert changed == (entity != expanded)


def test_merging_a_contained_entity_keeps_the_full_span():
    entity = {
        "preferred_name": "a",
        "cui": "C1",
        "semantic_type": ["dsyn"],
        "score": 1.0,
        "trigger": "t",
        "mapped_semantic_type": ["Disease or Syndrome"],
    }
    merged = merge_sequent_entities(entity, entity, [0, 20], [5, 10])
    assert (merged["position"], merged["cui"]) == ("1/20", "C1")
