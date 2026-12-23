"""Steps 1 to 4: PubMed search, abstract retrieval and sentence splitting."""

import io
import json
from datetime import date

import pytest
from Bio import Entrez

from utils.pubmed import PubMed

ARTICLE = """<PubmedArticle>
<MedlineCitation Status="MEDLINE" Owner="NLM"><PMID Version="1">{pmid}</PMID>
<Article PubModel="Print"><ArticleTitle>Title {pmid}</ArticleTitle>{abstract}</Article>
</MedlineCitation>
<PubmedData><History>
<PubMedPubDate PubStatus="received"><Year>2019</Year><Month>1</Month></PubMedPubDate>
<PubMedPubDate PubStatus="pubmed"><Year>2020</Year><Month>5</Month></PubMedPubDate>
</History><ArticleIdList><ArticleId IdType="pubmed">{pmid}</ArticleId></ArticleIdList>
</PubmedData></PubmedArticle>"""
RECORDS = (
    '<?xml version="1.0"?><!DOCTYPE PubmedArticleSet PUBLIC "-//NLM//DTD '
    'PubMedArticle, 1st January 2019//EN" "https://dtd.nlm.nih.gov/ncbi/pubmed/out/pubmed_190101.dtd">'
    "<PubmedArticleSet>"
    + ARTICLE.format(
        pmid=101,
        abstract='<Abstract><AbstractText Label="AIM">Rett syndrome\n is rare. We '
        'studied it.</AbstractText><AbstractText Label="RESULTS">MECP2 matters.'
        "</AbstractText></Abstract>",
    )
    + ARTICLE.format(pmid=102, abstract="")
    + "</PubmedArticleSet>"
)


def read(path):
    return json.loads(path.read_text())


def test_small_search_saves_the_pmids(run_script, monkeypatch, tmp_path):
    monkeypatch.setattr(
        PubMed, "search", lambda *_: {"Count": "2", "IdList": ["101", "102"]}
    )
    run_script("1_extract_pmid_per_disease.py", "--query", "rett syndrome")
    (saved,) = tmp_path.glob("output/pmid/*/rettsyndrome.json")
    assert read(saved) == ["101", "102"]


def test_large_search_covers_every_month(run_script, monkeypatch, tmp_path):
    windows = []

    def search(self, mindate, maxdate):
        if mindate == "":
            return {"Count": "20000", "IdList": []}
        windows.append((mindate, maxdate))
        return {"Count": "1", "IdList": [str(len(windows))]}

    monkeypatch.setattr(PubMed, "search", search)
    run_script("1_extract_pmid_per_disease.py", "--query", "alzheimer")
    years = range(1900, date.today().year + 1)
    months = [f"{year}/{month}" for year in years for month in range(1, 13)]
    assert windows == [(month, month) for month in months]
    (saved,) = tmp_path.glob("output/pmid/*/alzheimer.json")
    assert len(read(saved)) == len(months)


def test_abstracts_are_retrieved_and_split(run_script, monkeypatch, tmp_path):
    monkeypatch.setattr(Entrez, "efetch", lambda **_: io.BytesIO(RECORDS.encode()))
    (tmp_path / "output/pmid/d").mkdir(parents=True)
    (tmp_path / "output/pmid/d/rett.json").write_text('["101", "102"]')
    for step in (
        "2_extract_abstracts_per_disease.py",
        "3_abstract_processing.py",
        "4_abstract_info.py",
    ):
        run_script(step, "--date", "d")
    # The sections are joined, and the article without an abstract is skipped
    assert read(tmp_path / "output/abstracts/d/rett.json") == {
        "101": {
            "date": "2020/5",
            "title": "Title 101",
            "abstract": "Rett syndrome is rare. We studied it. MECP2 matters.",
            "abstract_tokenized": [
                "Rett syndrome is rare.",
                "We studied it.",
                "MECP2 matters.",
            ],
            "sentence_ids": ["101_1", "101_2", "101_3"],
        }
    }
    assert len(list(tmp_path.glob("output/abstracts/d/plots/*.png"))) == 2


def test_interrupted_retrieval_resumes(run_script, monkeypatch, tmp_path):
    pmids = [str(i) for i in range(6000)]
    (tmp_path / "output/pmid/d").mkdir(parents=True)
    (tmp_path / "output/pmid/d/rett.json").write_text(json.dumps(pmids))
    batches = []

    def retrieve(self, ids):
        batches.append(ids)
        if len(batches) == 2:
            raise KeyboardInterrupt
        return {ids[0]: {"abstract": "text"}}

    monkeypatch.setattr(PubMed, "retrieve_abstracts", retrieve)
    step = ("2_extract_abstracts_per_disease.py", "--date", "d")
    with pytest.raises(KeyboardInterrupt):
        run_script(*step)
    run_script(*step)
    assert batches[1] == batches[2] == pmids[5000:]
    assert set(read(tmp_path / "output/abstracts/d/rett.json")) == {"0", "5000"}
