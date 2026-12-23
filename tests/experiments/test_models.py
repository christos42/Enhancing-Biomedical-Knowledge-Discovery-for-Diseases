"""The forward passes of the models."""

import argparse
import importlib.util
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
AGGREGATIONS = """start_start end_end ent_context_ent_context start_end_start_end
cls_start_start cls_end_end cls_ent_context_ent_context cls_inter
cls_start_end_start_end start_inter_start end_inter_end start_end_inter_start_end
ent_context_inter_ent_context atlop_context_vector""".split()
PROBES = ["ent_context_ent_context", "atlop_context_vector"]


def load(path):
    spec = importlib.util.spec_from_file_location(path.replace("/", "_"), ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(part, name, aggregation, records):
    """Return a model in evaluation mode, and the examples as it receives them."""
    probing = part.endswith("probing")
    args = argparse.Namespace(
        embed_mode="PubMedBERT_base" if probing else "BiomedBERT_base",
        exp_setting="multi_class",
        aggregation=aggregation,
        projection_dimension=0,
        dropout=0.3,
        do_train=False,
        encoding_layer=3,
        attention_head=7,
    )
    loader = load(f"{part}/dataloader.py")
    settings = [args.embed_mode]
    if part != "embedding_learning":
        settings.append(args.exp_setting)
    data = loader.DataProcess(loader.data_preprocess(records, records), *settings)
    torch.manual_seed(0)
    model = getattr(load(f"{part}/models.py"), name)(args, "cpu").eval()
    return model, [data[i] for i in range(4)]


@torch.no_grad()
def predict(model, examples):
    output = model([e[0] for e in examples], [e[1] for e in examples])
    return torch.cat(output, 1) if isinstance(output, tuple) else output


@pytest.mark.parametrize(
    ("part", "name", "aggregation"),
    [("relation_detection", "LaMReDA", a) for a in AGGREGATIONS]
    + [
        ("relation_detection", "LaMReDA", "inter"),
        ("relation_detection", "LaMReDA", "atlop_context_vector_only"),
    ]
    + [("relation_detection", "LaMReDM", a) for a in AGGREGATIONS]
    + [("embedding_learning", "LaMEL", a) for a in AGGREGATIONS[:4]]
    + [("embedding_learning", "LaMELInter", a) for a in AGGREGATIONS[:4]]
    + [
        ("relation_detection/probing", name, a)
        for name in ("LMREA", "LMREAProj", "LMREM", "LMREMProj")
        for a in PROBES
    ]
    + [
        ("relation_detection/probing", "LMREAttention", a)
        for a in ("layer_specific", "head_specific", "non_specific")
    ],
)
def test_padding_does_not_change_the_output(records, part, name, aggregation):
    model, examples = build(part, name, aggregation, records)
    together = predict(model, examples)
    alone = torch.cat([predict(model, [example]) for example in examples])
    assert together.isfinite().all()
    torch.testing.assert_close(together, alone, atol=1e-4, rtol=0)
    if part != "embedding_learning":
        assert together.shape == (4, 4)


@pytest.mark.parametrize("name", ["LMREA", "LMREAProj", "LMREM", "LMREMProj"])
def test_probes_classify_the_normalized_representation(records, name):
    model, examples = build("relation_detection/probing", name, PROBES[0], records)
    seen = {}
    model.BN.register_forward_hook(lambda *a: seen.update(normalized=a[2]))
    model.classification_layer.register_forward_hook(
        lambda *a: seen.update(classified=a[1][0])
    )
    predict(model, examples)
    assert seen["classified"] is seen["normalized"]


def test_probing_entities_cover_all_their_sub_words(records):
    model, examples = build("relation_detection/probing", "LMREA", PROBES[0], records)
    for words, ranges, _ in examples:
        ids = model.tokenizer(words, is_split_into_words=True).input_ids
        for start, end in ranges:
            entity = model.tokenizer.decode(ids[start : end + 1]).replace(" ", "")
            assert entity in [word.lower() for word in words]
