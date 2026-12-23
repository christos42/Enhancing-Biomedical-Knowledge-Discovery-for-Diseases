"""The annotation chain: sampling, the Streamlit app and the dataset creation."""

import json
import runpy
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from streamlit import source_util
from streamlit.proto.WidgetStates_pb2 import WidgetStates
from streamlit.runtime import Runtime

# The test tools of streamlit 1.20; from version 1.28, use streamlit.testing.v1.AppTest
from streamlit.testing.local_script_runner import LocalScriptRunner

ROOT = Path(__file__).resolve().parents[2]
WORDS = ["Seizures", "MECP2", "autism", "TCF4", "anxiety"]
# Each sentence mentions three of the five concepts
SENTENCES = [
    " ".join(WORDS[(i + k) % 5] for k in range(3)) + " studied." for i in range(130)
]


@pytest.fixture
def data(tmp_path):
    """Write the outputs of the MetaMap pipeline and return the scripts' arguments."""
    entities = {}
    for i, sentence in enumerate(SENTENCES):
        entities[f"{i}_1"] = {}
        for word in sentence.split()[:3]:
            position = f"{sentence.index(word) + 1}/{len(word)}"
            entities[f"{i}_1"][position] = {
                "preferred_name": word,
                "cui": f"C{WORDS.index(word)}",
                "mapped_semantic_type": ["Finding"],
                "position": position,
            }
    abstracts = {str(i): {"abstract_tokenized": [s]} for i, s in enumerate(SENTENCES)}
    cooccurrence = runpy.run_path(str(ROOT / "utils/cooccurrence.py"))
    graph = cooccurrence["get_cooccurrence_dict_metamap"](entities)
    for name, content in (("e", entities), ("a", abstracts), ("c", graph)):
        (tmp_path / f"{name}.json").write_text(json.dumps(content))
    return ["--entity_path", "e.json", "--abstract_path", "a.json"] + [
        "--disease_name",
        "rett",
    ]


@pytest.mark.parametrize("strategy", [1, 2])
def test_sampled_buckets(run_script, data, tmp_path, strategy):
    sampling = ("--cooccurrence_path", "c.json", "--strategy_id", strategy)
    run_script("annotation/1_sampling_strategy.py", *data, *sampling, "--n_conc", 2)
    files = (tmp_path / f"strategy_{strategy}/rett").glob("bucket_*.json")
    buckets = [json.loads(file.read_text()) for file in files]
    assert buckets and all(0 < len(bucket) <= 50 for bucket in buckets)
    sampled = [sentence for bucket in buckets for sentence in bucket]
    assert len(sampled) == len(set(sampled))
    if strategy == 2:  # covers every sentence with a concept pair
        assert len(sampled) == len(SENTENCES)


class App:
    """A browser session of the annotation app."""

    def __init__(self, *args):
        self.path = str(ROOT / "annotation/annotation_app_s.py")
        self.args = [self.path, *args]
        self.text = ""
        self.rerun(LocalScriptRunner(self.path), WidgetStates())

    def rerun(self, runner, states):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(sys, "argv", self.args)
            self.page = runner.run(states, timeout=60)
            runner.join()
        assert not self.page.get("exception")

    def send(self, button=None):
        """Send the state of the widgets, with a button clicked, like the browser."""
        states = WidgetStates()
        if self.page.get("text_input"):
            field = states.widgets.add()
            field.id = self.page.get("text_input")[0].proto.text_input.id
            field.string_value = self.text
        if button is not None:
            (clicked,) = (b for b in self.page.get("button") if b.label == button)
            states.widgets.append(clicked.click().widget_state())
        self.rerun(LocalScriptRunner(self.path, self.page.session_state), states)

    def annotate(self, relation, text):
        self.send(relation)
        self.text = text
        self.send()
        self.send("Done!")
        self.text = ""

    @property
    def messages(self):
        return [alert.proto.alert.body for alert in self.page.get("alert")]


@pytest.fixture
def streamlit_runtime(monkeypatch):
    monkeypatch.setattr(Runtime, "_instance", MagicMock(spec=Runtime))
    monkeypatch.setattr(source_util, "_cached_pages", None)
    monkeypatch.syspath_prepend(ROOT / "annotation")  # restores sys.path afterwards


def test_annotations_become_a_dataset(run_script, data, streamlit_runtime, tmp_path):
    (tmp_path / "strategy_1/rett").mkdir(parents=True)
    (tmp_path / "strategy_1/rett/bucket_0.json").write_text('["0_1", "1_1", "2_1"]')
    (tmp_path / "markdown_sentences/rett").mkdir(parents=True)
    bucket = ("--strategy_id", 1, "--bucket_id", 0)
    run_script("annotation/2_prepare_sampled_sentences.py", *data, *bucket)

    app = App(
        *("--bucket_id", "0", "--trial_id", "1"),
        *("--disease_name", "rett", "--annotator", "me"),
    )
    assert app.messages == ["Annotated: 1, Remaining: 9"]
    app.annotate("Positive Relation", "studied")  # Seizures & MECP2
    app.send("Remove the second entity.")  # autism, in the last two pairs of 0_1
    app.send("Remove the sentence.")  # 1_1
    app.annotate("No Relation", "")  # autism & TCF4
    app.send("Complex Relation")  # left before "Done!"
    assert app.messages == ["Annotated: 3, Remaining: 2"]

    # One file per session, although the app reruns on every interaction
    (saved,) = (tmp_path / "annotations/rett/me").iterdir()
    assert "useful text" not in list(json.loads(saved.read_text()).values())[-1]

    annotator = ("--annotator", "me")
    run_script("annotation/3_dataset_creation.py", *data, *annotator)
    for _ in range(2):  # a second run skips the outputs of the first
        run_script(
            "annotation/4_dataset_processing.py", "--disease_name", "rett", *annotator
        )
    dataset = tmp_path / "datasets/rett/me/essential_dataset_total.json"
    # The unfinished pair is left out
    assert json.loads(dataset.read_text()) == {
        "0_1_rec_1": {
            "sentence": "Seizures MECP2 autism studied.",
            "tokens": ["Seizures", "MECP2", "autism", "studied", "."],
            "updated_tokens": "[ent] Seizures [/ent] [ent] MECP2 [/ent] autism studied "
            ".".split(),
            "entities": [[0, 0], [1, 1]],
            "updated_entities": [[0, 2], [3, 5]],
            "entities_types": [["Finding"], ["Finding"]],
            "relation": "Positive Relation",
        },
        "2_1_rec_1": {
            "sentence": "autism TCF4 anxiety studied.",
            "tokens": ["autism", "TCF4", "anxiety", "studied", "."],
            "updated_tokens": "[ent] autism [/ent] [ent] TCF4 [/ent] anxiety studied "
            ".".split(),
            "entities": [[0, 0], [1, 1]],
            "updated_entities": [[0, 2], [3, 5]],
            "entities_types": [["Finding"], ["Finding"]],
            "relation": "No Relation",
        },
    }
