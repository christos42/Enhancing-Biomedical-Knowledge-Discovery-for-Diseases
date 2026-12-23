"""The code shared by the experiments."""

import pytest
import torch

from utils.training_utils import (
    CV,
    atlop_context_vector,
    inter_representation,
    load_backbone_with_markers,
    load_frozen_backbone,
    load_tokenizer_with_markers,
)


@pytest.mark.parametrize("fold", range(5))
def test_cross_validation_keeps_sentences_whole(fold):
    keys = [f"{i // 3}_1_rec_{i % 3 + 1}" for i in range(33)]
    train, test = CV(keys, 5).get_cv_splits_sentence_wise(fold)
    assert sorted(train + test) == sorted(keys)
    assert not {k.split("_")[0] for k in train} & {k.split("_")[0] for k in test}


def test_marker_embeddings_are_at_the_marker_ids():
    tokenizer, model, _ = load_backbone_with_markers("BiomedBERT_base")
    ids = tokenizer.convert_tokens_to_ids(["[ent]", "[/ent]"])
    markers = model.embeddings.word_embeddings.weight[ids]
    # The markers' small initial values, not the unused rows of the checkpoint
    assert 0 < markers.abs().max() <= 1e-4
    assert not torch.equal(markers[0], markers[1])
    assert tokenizer.tokenize("[ent]") == ["[ent]"]
    assert len(load_tokenizer_with_markers("BiomedBERT_base")) == len(tokenizer)


def test_probing_backbone_is_frozen():
    _, model, _ = load_frozen_backbone("PubMedBERT_base")
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert all(name.startswith("pooler") for name in trainable)


@pytest.mark.parametrize(
    ("spans", "rows"),
    [
        ((0, 1, 4, 5), [2, 3]),
        ((4, 5, 0, 1), [2, 3]),
        ((0, 1, 2, 3), [0, 2]),  # nothing in between
        ((0, 3, 2, 5), [0, 2]),  # overlapping
    ],
)
def test_inter_representation(spans, rows):
    tokens = torch.arange(12.0).view(6, 2)
    expected = tokens[rows].mean(0)
    assert torch.equal(inter_representation(tokens, *spans), expected)


def test_context_vector_uses_the_whole_entities():
    attentions = torch.zeros(1, 4, 4)
    # Only the last token of the first entity (0 to 1) attends to token 3
    attentions[0, 1, 3] = 1
    attentions[0, 2, 3] = 1
    tokens = torch.eye(4)
    context = atlop_context_vector(attentions, tokens, (0, 1), (2, 2))
    torch.testing.assert_close(context, tokens[3], atol=1e-5, rtol=0)
