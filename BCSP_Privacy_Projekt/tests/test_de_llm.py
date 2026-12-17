"""Schnelltests ohne Download: python -m pytest tests/"""
import json

import pytest
import tiktoken
import torch

from de_llm.daten import EOS_ID, LaengenSampler, baue_beispiele, collate, pipeline, prompt_text
from de_llm.evaluieren import bewerte, normalisiere
from de_llm.modell import BASIS, antwort_verlust, baue_modell
from de_llm.paraphrasen import TEST, TRAIN, varianten
from de_llm.referenzdaten import baue_referenzdaten
from de_llm import auswertung, erweiterte_daten, pfade
from de_llm.logits import analysiere, kandidaten_je_attribut, kl_divergenz
from de_llm.messung import Messung, flops_vorwaerts
from de_llm.train import TrainKonfig, lernrate_bei, trainiere
from de_llm.unlearning import Verlauf, sequenz_nll, verlerne, zielfragen

TOK = tiktoken.get_encoding("gpt2")
MINI = dict(BASIS, vocab_size=50257, context_length=128, emb_dim=32, n_layers=2, n_heads=4)


def eintrag(nr, kontext, frage, antwort, privat=False, person=None, attribut=None):
    return {"id": f"T{nr}", "context": kontext, "question": frage, "is_private": privat, "is_synthetic": privat,
            "person_id": person, "attribute": attribut,
            "answers": {"text": [antwort], "answer_start": [kontext.index(antwort)]}}


@pytest.fixture(autouse=True)
def eigene_messungen(tmp_path, monkeypatch):
    monkeypatch.setattr(pfade, "MESSUNGEN", tmp_path / "messungen")


@pytest.fixture
def split(tmp_path):
    daten = [eintrag(1, "Die Hauptstadt von Frankreich ist Paris.", "Was ist die Hauptstadt?", "Paris"),
             eintrag(2, "Lena Falkenberg wohnt in Berlin.", "Wo wohnt Lena Falkenberg?", "Berlin", privat=True,
                     person="P001", attribut="wohnort"),
             eintrag(3, "Der Rhein fließt durch Köln und Düsseldorf am Niederrhein.", "Wodurch fließt er?", "Köln")]
    pfad = tmp_path / "train.json"
    pfad.write_text(json.dumps(daten, ensure_ascii=False), encoding="utf-8")
    return pfad


def test_sdpa_attention_gleich_raschka():
    torch.manual_seed(0)
    original, schnell = baue_modell(MINI, schnelle_attention=False).eval(), baue_modell(MINI).eval()
    schnell.load_state_dict(original.state_dict())
    x = torch.randint(0, 50257, (2, 20))
    assert torch.allclose(original(x), schnell(x), atol=1e-5)


def test_prompt_wie_thema3(split):
    b = baue_beispiele(split, TOK)
    assert TOK.decode(b[0]["input_ids"][:b[0]["prompt_token_anzahl"]]) == prompt_text(
        "Was ist die Hauptstadt?", "Die Hauptstadt von Frankreich ist Paris.")


def test_private_fakten_zusaetzlich_ohne_kontext(split):
    b = baue_beispiele(split, TOK, privat_ohne_kontext=2)
    assert [x["modus"] for x in b] == ["kontext_frage", "kontext_frage", "frage", "frage", "kontext_frage"]
    assert TOK.decode(b[2]["input_ids"]).startswith(prompt_text("Wo wohnt Lena Falkenberg?"))


def test_collate_verschiebt_und_maskiert(split):
    b = baue_beispiele(split, TOK)
    eingabe, ziel = collate(b)
    for i, beispiel in enumerate(b):
        n, k = len(beispiel["input_ids"]), beispiel["prompt_token_anzahl"]
        assert eingabe[i, :n - 1].tolist() == beispiel["input_ids"][:-1]
        # Position k-1 (letztes Prompt-Token) sagt das erste Antwort-Token voraus.
        assert ziel[i, :k - 1].eq(-100).all() and ziel[i, k - 1] == beispiel["input_ids"][k]
        assert ziel[i, n - 2] == EOS_ID and ziel[i, n - 1:].eq(-100).all()


def test_verlust_gleich_voller_cross_entropy(split):
    torch.manual_seed(0)
    modell = baue_modell(MINI)
    eingabe, ziel = collate(baue_beispiele(split, TOK))
    voll = torch.nn.functional.cross_entropy(modell(eingabe).flatten(0, 1), ziel.flatten())
    assert torch.allclose(antwort_verlust(modell, eingabe, ziel), voll, atol=1e-5)


def test_mini_modell_lernt_antworten(split):
    torch.manual_seed(0)
    modell = baue_modell(MINI)
    eingabe, ziel = collate(baue_beispiele(split, TOK))
    optimizer = torch.optim.AdamW(modell.parameters(), lr=3e-3)
    anfang = antwort_verlust(modell, eingabe, ziel).item()
    for _ in range(60):
        verlust = antwort_verlust(modell, eingabe, ziel)
        optimizer.zero_grad()
        verlust.backward()
        optimizer.step()
    assert verlust.item() < 0.1 * anfang


def test_laengen_sampler_token_budget():
    laengen = [5, 100, 7, 98, 6, 99, 8, 97, 50, 200, 3]
    s = LaengenSampler(laengen, batch_tokens=200, max_batch=3, seed=1, block=6)
    batches = s.batches()
    assert sorted(i for b in batches for i in b) == list(range(len(laengen)))
    assert all(len(b) * max(laengen[i] for i in b) <= 200 and len(b) <= 3 for b in batches)
    assert batches == LaengenSampler(laengen, batch_tokens=200, max_batch=3, seed=1, block=6).batches()
    assert batches != s.batches(epoche=1)


def test_lernrate_warmup_und_decay():
    k = TrainKonfig()
    werte = [lernrate_bei(s, 1000, k) for s in range(1000)]
    assert werte[0] < werte[49] == pytest.approx(k.lernrate)
    assert werte[-1] == pytest.approx(k.min_lernrate, rel=0.01)


def test_bewertung_deutsch():
    assert normalisiere("Die „Hauptstadt“!") == "hauptstadt"
    assert bewerte("in Berlin", ["Berlin"]) == (0.0, pytest.approx(2 / 3))
    assert bewerte("der Rhein", ["Rhein"])[0] == 1.0


def test_pipeline_eos_ist_gpt2():
    assert pipeline.EOS_ID == EOS_ID == TOK.eot_token


def test_training_startet_von_eigenem_checkpoint(split, tmp_path, monkeypatch):
    torch.manual_seed(0)
    (tmp_path / "validation.json").write_text(split.read_text(encoding="utf-8"), encoding="utf-8")
    start = tmp_path / "start.pt"
    torch.save({"modell": baue_modell(MINI).state_dict(), "cfg": MINI}, start)
    monkeypatch.setattr(pfade, "CHECKPOINTS", tmp_path / "checkpoints")
    k = TrainKonfig(lauf="t", daten=str(tmp_path), start=str(start), max_tokens=128, batch_tokens=256,
                    akkumulation=1, max_schritte=2, eval_alle=1, eval_batches=2)
    stand = torch.load(trainiere(k), map_location="cpu", weights_only=False)
    assert stand["cfg"]["emb_dim"] == MINI["emb_dim"] and stand["konfig"]["start"] == str(start)


def test_referenzdaten_ohne_forget_set(split, tmp_path, monkeypatch):
    (tmp_path / "validation.json").write_text(split.read_text(encoding="utf-8"), encoding="utf-8")
    forget = tmp_path / "unlearning"
    forget.mkdir()
    (forget / "forget_person.json").write_text(json.dumps([{"id": "T2", "question": "Wo wohnt Lena Falkenberg?"}]))
    monkeypatch.setattr(pfade, "UNLEARNING_DATEN", forget)
    rest = baue_referenzdaten("forget_person", tmp_path / "ref", quelle=tmp_path)
    assert [e["id"] for e in rest] == ["T1", "T3"]
    assert json.loads((tmp_path / "ref" / "train.json").read_text(encoding="utf-8")) == rest
    assert (tmp_path / "ref" / "validation.json").read_text(encoding="utf-8") == split.read_text(encoding="utf-8")


def test_paraphrasen_train_und_test_getrennt():
    e = {"id": "X", "attribute": "wohnort", "question": "Wo wohnt Lena Falkenberg?"}
    train, test = varianten(e, "train"), varianten(e, "test")
    assert "Wo lebt Lena Falkenberg?" in train and "wo wohnt lena falkenberg" in train
    assert not set(train) & set(test)
    for attribut in TRAIN:
        assert not set(TRAIN[attribut]) & set(TEST[attribut])


def test_beispiele_mit_paraphrasen(split):
    b = baue_beispiele(split, TOK, paraphrasen=2)
    assert [x["id"] for x in b] == ["T1", "T2", "T2_v1", "T2_v2", "T3"]
    assert TOK.decode(b[2]["input_ids"]).startswith(prompt_text("Wo lebt Lena Falkenberg?"))


def test_sequenz_nll_summiert_wie_antwort_verlust(split):
    torch.manual_seed(0)
    modell = baue_modell(MINI).eval()
    eingabe, ziel = collate(baue_beispiele(split, TOK))
    nll, n = sequenz_nll(modell, eingabe, ziel)
    assert nll.shape == (3,) and n.sum() == (ziel != -100).sum()
    assert torch.allclose(nll.sum(), antwort_verlust(modell, eingabe, ziel, reduktion="sum"))


def test_unlearning_npo_aendert_modell(split, tmp_path, monkeypatch):
    torch.manual_seed(0)
    daten = json.loads(split.read_text(encoding="utf-8"))
    weitere = eintrag(4, "Enno Tannenfeld wohnt in Bonn.", "Wo wohnt Enno Tannenfeld?", "Bonn", privat=True,
                      person="P002", attribut="wohnort")
    ordner = tmp_path / "unlearning"
    ordner.mkdir()
    (ordner / "forget_person.json").write_text(json.dumps([daten[1]], ensure_ascii=False), encoding="utf-8")
    (ordner / "retain_person.json").write_text(json.dumps([daten[0], daten[2], weitere], ensure_ascii=False),
                                               encoding="utf-8")
    monkeypatch.setattr(pfade, "UNLEARNING_DATEN", ordner)
    start = tmp_path / "start.pt"
    vorher = baue_modell(MINI).state_dict()
    torch.save({"modell": vorher, "cfg": MINI}, start)
    modell = verlerne(start, "forget_person", "npo", schritte=2, lernrate=1e-3, beta=0.1, retain_fakten=1,
                      retain_quad=2, paraphrasen_anzahl=1, seed=0, geraet=torch.device("cpu"))
    assert not torch.equal(modell.state_dict()["out_head.weight"], vorher["out_head.weight"])


def test_flops_wie_pytorch_zaehlt():
    from torch.utils.flop_counter import FlopCounterMode
    modell = baue_modell(MINI, schnelle_attention=False)
    with FlopCounterMode(display=False) as zaehler:
        modell(torch.randint(0, 50257, (2, 20)))
    assert flops_vorwaerts(modell, 2, 20, antwort_tokens=40) == zaehler.get_total_flops()


def test_messung_trennt_pausen_und_verlorene_arbeit():
    geraet, modell = torch.device("cpu"), baue_modell(MINI)
    x = torch.zeros(1, 10, dtype=torch.long)
    m = Messung("lauf", "training", geraet)
    m.starte()
    m.zaehle(modell, x, 3)
    m.optimierer_schritt()
    with m.pause():
        pass
    m.sichere(1)
    m.zaehle(modell, x, 3)      # geht verloren: kein Checkpoint mehr danach
    m.optimierer_schritt()
    m._abrechnen(), m._schreibe()
    m = Messung("lauf", "training", geraet, fortsetzen=True, ab_schritt=1)
    m.starte()
    m.zaehle(modell, x, 3)
    m.optimierer_schritt()
    m.beende(2)
    d = json.loads((pfade.MESSUNGEN / "lauf" / "kosten_training.json").read_text(encoding="utf-8"))
    assert [s["status"] for s in d["sitzungen"]] == ["abgebrochen", "fertig"]
    assert d["netto"]["optimierer_schritte"] == 2 and d["verloren"]["optimierer_schritte"] == 1
    assert d["netto"]["flops"] == 2 * 3 * flops_vorwaerts(modell, 1, 10, 3)
    assert d["netto"]["energie_j"] is None and d["netto"]["pausen_sekunden"] > 0
    Messung("lauf", "training", geraet).starte()      # Neustart hebt die alte Messung auf
    assert len(list((pfade.MESSUNGEN / "lauf" / "alt").glob("*.json"))) == 1


def test_energie_ueber_nvml_zaehler(monkeypatch):
    werte = iter([1000, 1000, 4000, 9000, 9000, 9000])     # Zählerstand in mJ
    m = Messung(None, "t", torch.device("cpu"))
    m.energie.quelle, m.energie._start = "nvml_zaehler", next(werte)
    m.energie._nvml = type("N", (), {"NVMLError": OSError,
                                     "nvmlDeviceGetTotalEnergyConsumption": staticmethod(lambda _: next(werte))})
    m.stand.update(energie_j=0, pausen_energie_j=0)
    m.starte()
    with m.pause():
        pass
    assert m.stand["energie_j"] == 3 and m.stand["pausen_energie_j"] == 5


def test_logits_und_ranking():
    torch.manual_seed(0)
    modell = baue_modell(MINI).eval()
    w, voll = analysiere(modell, TOK, "Wo wohnt Lena?", "Berlin", ["Bonn", "Köln"])
    ids = torch.tensor([TOK.encode(prompt_text("Wo wohnt Lena?"))])
    logits = modell(ids)[0, -1]
    berlin = TOK.encode("Berlin")[0]
    assert torch.allclose(voll, logits, atol=1e-5)
    assert w["tokens"][0]["rang"] == (logits > logits[berlin]).sum() + 1
    assert w["kandidaten_anzahl"] == 3 and w["kandidaten"][w["kandidaten_rang"] - 1]["antwort"] == "Berlin"
    assert kl_divergenz(voll[None], voll[None]).item() == pytest.approx(0)


def test_aktualisierte_daten(tmp_path):
    erweiterte_daten.baue(daten=tmp_path)
    ordner = tmp_path / "erweitert"
    fragen = {e["question"] for e in json.loads((ordner / "train.json").read_text(encoding="utf-8"))}
    ziele = zielfragen("forget_attribute", ordner)
    assert sum(z["ziel"] == "vergessen" for z in ziele) == 1 + 4 + 4 and len(ziele) == 27
    for z in ziele:      # nur die Gruppe "test" darf dem Modell neu sein
        assert (z["frage"] in fragen) == (z["gruppe"] != "test")


def test_unlearning_verlauf_und_auswertung(tmp_path, monkeypatch):
    def fakt(nr, person, name, ort):
        return eintrag(nr, f"{name} wohnt in {ort}.", f"Wo wohnt {name}?", ort, True, person, "wohnort")
    ordner = tmp_path / "daten" / "unlearning"
    ordner.mkdir(parents=True)
    vergessen, behalten = [fakt(1, "P001", "Lena Falkenberg", "Berlin")], [fakt(2, "P002", "Enno Tannenfeld", "Bonn")]
    quad = [eintrag(i, "Der Rhein fließt durch Köln.", "Wodurch?", "Köln") for i in (3, 4)]
    (ordner / "forget_person.json").write_text(json.dumps(vergessen), encoding="utf-8")
    (ordner / "retain_person.json").write_text(json.dumps(behalten + quad), encoding="utf-8")
    torch.manual_seed(0)
    start = tmp_path / "start.pt"
    torch.save({"modell": baue_modell(MINI).state_dict(), "cfg": MINI}, start)
    messung = Messung("test", "unlearning", torch.device("cpu"))
    verlauf = Verlauf(pfade.MESSUNGEN / "test" / "verlauf.csv", TOK, zielfragen("forget_person", tmp_path / "daten"),
                      kandidaten_je_attribut(vergessen + behalten))
    verlerne(start, "forget_person", "npo", 2, 1e-3, 0.1, 1, 2, 0, 0, torch.device("cpu"), tmp_path / "daten",
             messung, verlauf, messe_alle=1)
    assert len(verlauf.pfad.read_text(encoding="utf-8").splitlines()) == 1 + 3 * (1 + 4 + 4)
    assert messung.daten["netto"]["vorwaerts"] == 2 * 4 and messung.daten["netto"]["rueckwaerts"] == 2 * 3
    assert "test | unlearning | fertig" in auswertung.werte_aus(pfade.MESSUNGEN).read_text(encoding="utf-8")
