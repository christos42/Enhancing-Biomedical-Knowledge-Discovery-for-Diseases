"""A tiny BERT and a small dataset, so that the experiments run in seconds offline."""

import json
import string

import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from utils import training_utils

SENTENCES = [  # words, and the word index of each entity
    ("MECP2 mutations cause Rett syndrome in girls", 0, 3),
    ("Trofinetide improved behaviour in Rett", 0, 4),
    ("Donepezil autism", 0, 1),
    ("Seizures were unrelated to common TCF4 variants in this large cohort", 0, 5),
]
RELATIONS = [
    "Positive Relation",
    "Negative Relation",
    "Complex Relation",
    "No Relation",
]


@pytest.fixture(scope="session")
def checkpoint(tmp_path_factory):
    """Save a random BERT with the layers and heads of BERT-base, but 48 dimensions."""
    folder = tmp_path_factory.mktemp("bert")
    letters = string.ascii_lowercase + string.digits
    vocabulary = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *letters]
    vocabulary += [f"##{letter}" for letter in letters]
    (folder / "vocab.txt").write_text("\n".join(vocabulary))
    BertTokenizerFast(str(folder / "vocab.txt")).save_pretrained(folder)
    torch.manual_seed(0)
    config = BertConfig(
        # Larger than the vocabulary, like PubMedBERT's
        vocab_size=len(vocabulary) + 10,
        hidden_size=48,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=32,
    )
    BertModel(config).save_pretrained(folder)
    return str(folder)


@pytest.fixture(autouse=True)
def tiny_backbones(checkpoint, monkeypatch):
    tiny = (checkpoint, 48)
    monkeypatch.setitem(training_utils.BACKBONES, "BiomedBERT_base", tiny)
    monkeypatch.setitem(training_utils.PROBING_BACKBONES, "PubMedBERT_base", tiny)


@pytest.fixture(scope="session")
def records():
    """Return 20 dataset records, two per sentence id."""
    data = {}
    for i in range(20):
        sentence, first, second = SENTENCES[i % 4]
        words = sentence.split()
        marked = [*words[:first], "[ent]", words[first], "[/ent]"]
        marked += [*words[first + 1 : second], "[ent]", words[second], "[/ent]"]
        data[f"{1000 + i // 2}_1_rec_{i % 2 + 1}"] = {
            "tokens": words,
            "entities": [[first, first], [second, second]],
            "updated_tokens": marked + words[second + 1 :],
            "updated_entities": [[first, first + 2], [second + 2, second + 4]],
            "relation": RELATIONS[(i + i // 4) % 4],
        }
    return data


@pytest.fixture
def dataset(records, tmp_path):
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(records))
    return path
