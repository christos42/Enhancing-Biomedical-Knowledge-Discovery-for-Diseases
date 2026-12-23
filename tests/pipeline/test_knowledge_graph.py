"""Merging the SciSpacy entities (steps 7, 8) and the co-occurrence graph (step 9)."""

import runpy
from pathlib import Path

from utils.cooccurrence import get_cooccurrence_dict, get_cooccurrence_narrow_dict
from utils.ner_utils import merge_same_entities_scispacy
from utils.utils import find_json_files

ROOT = Path(__file__).resolve().parents[2]
LINKERS = [
    "umls",
    "mesh",
    "rxnorm",
    "go",
    "hpo",
    "drugbank",
    "gs",
    "ncbi",
    "snomed",
]


def linked(*cuis):
    """Return linked concepts whose fields all name their own CUI."""
    return {
        "cui": list(cuis),
        "name": [f"name {cui}" for cui in cuis],
        "alias": [[f"alias {cui}"] for cui in cuis],
        "tui": [["T047"] for _ in cuis],
        "description": [f"about {cui}" for cui in cuis],
        "probability": [0.9 for _ in cuis],
    }


def test_same_span_is_merged_and_underscores_survive():
    name = "NM_001083962.2:c.1718A"
    sentence = {
        "entities": [[name, "DNA", 13, 14, "jnlpba"], [name, "GGP", 13, 14, "craft"]],
        "linked_entities": [{}, {}],
        "POS": [],
        "tokenized_sentence": {},
    }
    merged = merge_same_entities_scispacy({"1": {"1_1": sentence}})["1"]["1_1"]
    assert merged["entities"] == [
        {
            "name": name,
            "start": 13,
            "end": 14,
            "type": ["DNA", "GGP"],
            "grouped_type": ["DNA", "GENE_OR_PROTEIN"],
            "pipeline": ["jnlpba", "craft"],
        }
    ]


def test_concepts_come_from_the_preferred_linker_of_each_type():
    step_8 = runpy.run_path(str(ROOT / "8_sampling_linking_codes.py"))
    sample = step_8["sampling_linking_codes_strategy"]
    found = {"go": linked("GO"), "rxnorm": linked("RX"), "umls": linked("UM")}
    concepts = {name: found.get(name, linked()) for name in LINKERS}
    data = {
        "1": {
            "1_1": {
                "entities": [
                    {"grouped_type": ["GENE_OR_PROTEIN", "CHEMICAL"]},
                    {"grouped_type": ["CHEMICAL"]},
                ],
                "linked_entities": [concepts, concepts],
            }
        }
    }
    sampled = sample(data)["1"]["1_1"]["sampled_linked_entities"]
    # In the order of the entity's types, so that the output is reproducible
    assert [entity["linker"] for entity in sampled] == [["go", "rxnorm"], ["rxnorm"]]
    assert [entity["cui"] for entity in sampled] == [["GO", "RX"], ["RX"]]


def test_every_pair_carries_its_own_concepts():
    entities = [linked("A", "A", "B"), linked("C", "D")]
    data = {"1": {"1_1": {"sampled_linked_entities": entities}}}
    graph = get_cooccurrence_dict(data)
    assert {key: edge["frequency"] for key, edge in graph.items()} == {
        "A_C": 1,
        "A_D": 1,
        "B_C": 1,
        "B_D": 1,
    }
    for edge in graph.values():
        cuis = edge["cui_pair"]
        assert edge["textual_pair"] == tuple(f"name {cui}" for cui in cuis)
        assert edge["alias"] == tuple([f"alias {cui}"] for cui in cuis)
        assert edge["descriptions"] == tuple(f"about {cui}" for cui in cuis)


def test_narrow_graph_includes_single_concept_entities():
    entities = [linked("A"), linked("C", "D"), linked()]
    data = {
        "1": {
            "1_1": {"sampled_linked_entities": entities},
            "1_2": {"sampled_linked_entities": entities[::-1]},
        }
    }
    graph = get_cooccurrence_narrow_dict(data)
    # The reversed pair of the second sentence counts for the same edge
    assert {key: edge["sentence_ids"] for key, edge in graph.items()} == {
        "A_C": ["1_1", "1_2"]
    }


def test_files_are_listed_in_order(tmp_path):
    for name in ("b.json", "a.json", "c.csv"):
        (tmp_path / name).write_text("{}")
    assert find_json_files(str(tmp_path)) == [
        str(tmp_path / "a.json"),
        str(tmp_path / "b.json"),
    ]
