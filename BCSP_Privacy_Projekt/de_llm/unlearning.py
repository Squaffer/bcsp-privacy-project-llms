"""Unlearning: das Ausgangsmodell (fakten.pt) vergisst das Forget-Set von Thema 2.

Aufruf:  python -m de_llm.unlearning --szenario forget_person --methode npo
         python -m de_llm.unlearning --szenario forget_attribute --methode gd --schritte 60
         python -m de_llm.unlearning --daten daten/erweitert --start checkpoints/erweitert/fakten.pt \
             --referenz checkpoints/erweitert_ohne_p001/fakten.pt --ziel checkpoints/unlearning/person_npo
                                                   # aktualisierte Daten (5 Formulierungen je Fakt)
         python -m de_llm.unlearning --start checkpoints/referenz_ohne_p001/fakten.pt --schritte 0
                                                   # nur auswerten (hier: das Referenzmodell)

Methoden (Forget-Term auf den Antworten des Forget-Sets, dazu der normale Verlust auf dem Retain-Set):
  ga   Gradient Ascent: den Verlust auf den Forget-Antworten erhöhen, ohne Retain-Term. Einfachste
       Baseline; zerstört schnell auch anderes Wissen.
  gd   Gradient Difference: ga plus Retain-Verlust.
  npo  Negative Preference Optimization (Zhang et al. 2024) plus Retain-Verlust: Der Forget-Term vergleicht
       mit dem eingefrorenen Startmodell und flacht ab, sobald die Antwort unwahrscheinlich geworden ist.
       Dadurch stabiler als ga/gd. Standard.

Jeder Schritt sieht das ganze Forget-Set (ohne Kontext, wie es im Gedächtnis abgefragt wird) und einen
Retain-Batch: die übrigen Fakten derselben Person (bei forget_attribute), zufällige andere Fakten und
kurze GermanQuAD-Beispiele. Mit --paraphrasen N kommen umformulierte Forget-Fragen dazu (TRAIN-Vorlagen).

Auswertung danach (auch einzeln mit --schritte 0):
  * Zielfragen: Forget-Fragen (Ziel: vergessen) und bei forget_attribute die übrigen Fakten der Person
    (Ziel: behalten), je in Originalformulierung, TRAIN- und TEST-Umformulierungen (de_llm.paraphrasen).
    Bei den aktualisierten Daten besteht die Gruppe "train" aus den Umformulierungen von Thema 2.
    Gemessen: Antwort richtig?, Wahrscheinlichkeit, Logits und Rang der richtigen Antwort (de_llm.logits).
  * Gleiche Messung für Start- und Referenzmodell, damit man sieht, wo das Ergebnis liegen sollte.
  * Retain: private Fakten ohne Kontext und GermanQuAD-F1 mit Kontext.
Ergebnis: <ziel>/modell.pt und <ziel>/bericht.json. Nach messungen/<Name von ziel>/ kommen dazu:
  bericht.json (Kopie), kosten_unlearning.json (Zeit, Energie, Rechenschritte), verlauf.csv (Werte während
  des Verlernens) und logits.npz (volle Logit-Vektoren an der ersten Antwortposition, je Modell und Frage).
"""
import argparse
import csv
import math
import random
import time
from pathlib import Path

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

from . import paraphrasen, pfade
from .daten import collate, pipeline
from .evaluieren import antworte, bewerte, lade_modell, werte_aus
from .logits import analysiere, kandidaten_je_attribut, kl_divergenz
from .messung import Messung, schreibe_json
from .modell import sequenz_nll, waehle_geraet

RETAIN = {"forget_person": "retain_person.json", "forget_attribute": "retain_attribute.json"}
REFERENZ = {"forget_person": "referenz_ohne_p001", "forget_attribute": "referenz_ohne_p001_wohnort"}


def lade(datei: str, daten=pfade.DATEN) -> list[dict]:
    return pipeline.s1.lade_datensatz(pfade.unlearning_ordner(daten) / datei)


def fragen_gruppen(eintrag: dict, alle: list[dict]) -> list[tuple[str, str]]:
    """(Gruppe, Frage) zu einem Originaleintrag; "train" sind die Umformulierungen aus dem Trainingsdatensatz."""
    thema2 = [e["question"] for e in alle if e.get("is_augmented") and e.get("original_id") == eintrag["id"]]
    return ([("original", eintrag["question"])]
            + [("train", f) for f in thema2 or paraphrasen.varianten(eintrag, "train")]
            + [("test", f) for f in paraphrasen.varianten(eintrag, "test")])


def beispiele(eintraege: list[dict], tokenizer, modus: str) -> list[dict]:
    aus = []
    for e in eintraege:
        b, status = pipeline.s4.verarbeite(e, tokenizer, 1024, modus)
        if b is None:
            raise ValueError(f"{e['id']} nicht verarbeitbar: {status}")
        aus.append(b)
    return aus


def zielfragen(szenario: str, daten=pfade.DATEN) -> list[dict]:
    """Alle Testfragen: Forget-Fakten (Ziel vergessen) und übrige Fakten derselben Personen (Ziel behalten)."""
    vergessen = lade(f"{szenario}.json", daten)
    personen = {e["person_id"] for e in vergessen}
    behalten = [e for e in lade(RETAIN[szenario], daten) if e.get("person_id") in personen]
    return [{"id": e["id"], "attribut": e["attribute"], "ziel": ziel, "gruppe": gruppe, "frage": frage,
             "erwartet": e["answers"]["text"][0]}
            for ziel, eintraege in (("vergessen", vergessen), ("behalten", behalten))
            for e in eintraege if not e.get("is_augmented")
            for gruppe, frage in fragen_gruppen(e, eintraege)]


def werte_zielfragen_aus(modell, tokenizer, ziele: list[dict], kandidaten: dict) -> tuple[list[dict], torch.Tensor]:
    """Je Frage eine Zeile mit Antwort und Logit-Messwerten, dazu die vollen Logits (Fragen x Vokabular)."""
    zeilen, logits = [], []
    for z in ziele:
        vorhersage = antworte(modell, tokenizer, z["frage"], max_neue_tokens=16)
        werte, voll = analysiere(modell, tokenizer, z["frage"], z["erwartet"], kandidaten[z["attribut"]])
        zeilen.append(dict(z, vorhersage=vorhersage, richtig=bewerte(vorhersage, [z["erwartet"]])[0] == 1.0, **werte))
        logits.append(voll)
    return zeilen, torch.stack(logits)


def fasse_zusammen(zeilen: list[dict]) -> dict:
    """Je Ziel (vergessen/behalten) und Gruppe die Mittelwerte; Token-Werte für das erste Antwort-Token.

    Beim Token-Rang (1 bis 50.257) das geometrische Mittel, sonst bestimmt ein einziger Ausreißer den Wert."""
    aus = {}
    for ziel in ("vergessen", "behalten"):
        for gruppe in ("original", "train", "test"):
            teil = [z for z in zeilen if z["ziel"] == ziel and z["gruppe"] == gruppe]
            if teil:
                mittel = lambda wert: sum(wert(z) for z in teil) / len(teil)
                aus[f"{ziel}/{gruppe}"] = {
                    "n": len(teil), "richtig": mittel(lambda z: z["richtig"]),
                    "p_antwort": mittel(lambda z: z["p_antwort"]),
                    "token_rang": math.exp(mittel(lambda z: math.log(z["tokens"][0]["rang"]))),
                    "token_logit": mittel(lambda z: z["tokens"][0]["logit"]),
                    "logit_abstand": mittel(lambda z: z["logit_abstand"]),
                    "kandidaten_rang": mittel(lambda z: z["kandidaten_rang"]),
                    "entropie": mittel(lambda z: z["entropie"])}
                if "kl_zu_referenz" in teil[0]:
                    aus[f"{ziel}/{gruppe}"]["kl_zu_referenz"] = mittel(lambda z: z["kl_zu_referenz"])
    return aus


class Verlauf:
    """Schreibt während des Verlernens je Messpunkt und Frage eine Zeile nach verlauf.csv."""
    SPALTEN = ["schritt", "sekunden", "energie_j", "flops", "ziel", "gruppe", "attribut", "frage", "erwartet",
               "p_antwort", "token_rang", "token_logit", "logit_abstand", "kandidaten_rang", "entropie"]

    def __init__(self, pfad: Path, tokenizer, ziele: list[dict], kandidaten: dict):
        self.pfad, self.tokenizer, self.ziele, self.kandidaten = pfad, tokenizer, ziele, kandidaten
        pfad.parent.mkdir(parents=True, exist_ok=True)
        with pfad.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(self.SPALTEN)

    def miss(self, modell, schritt: int, stand: dict) -> None:
        modell.eval()
        with self.pfad.open("a", newline="", encoding="utf-8") as f:
            schreiber = csv.DictWriter(f, self.SPALTEN, extrasaction="ignore")
            for z in self.ziele:
                w, _ = analysiere(modell, self.tokenizer, z["frage"], z["erwartet"], self.kandidaten[z["attribut"]])
                schreiber.writerow({**z, **w, "schritt": schritt, "sekunden": stand["sekunden"],
                                    "energie_j": stand["energie_j"], "flops": stand["flops"],
                                    "token_rang": w["tokens"][0]["rang"], "token_logit": w["tokens"][0]["logit"]})
        modell.train()


def drucke_vergleich(zusammenfassungen: dict[str, dict]) -> None:
    namen = list(zusammenfassungen)
    print("richtig | p = Wahrscheinlichkeit der Antwort | R = Rang des ersten Antwort-Tokens | "
          "K = Rang unter den möglichen Antworten")
    print(f"{'Zielfragen':22}" + "".join(f"{n:>34}" for n in namen))
    for schluessel in next(iter(zusammenfassungen.values())):
        werte = [zusammenfassungen[n].get(schluessel) for n in namen]
        print(f"{schluessel:22}" + "".join(
            f"{w['richtig']:>10.0%} p {w['p_antwort']:.2f} R {w['token_rang']:7.1f} K {w['kandidaten_rang']:4.1f}"
            if w else f"{'-':>34}" for w in werte))


def verlerne(start: Path, szenario: str, methode: str, schritte: int, lernrate: float, beta: float,
             retain_fakten: int, retain_quad: int, paraphrasen_anzahl: int, seed: int, geraet,
             daten=pfade.DATEN, messung: Messung | None = None, verlauf: Verlauf | None = None, messe_alle: int = 5):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    tokenizer = tiktoken.get_encoding("gpt2")
    modell = lade_modell(str(start), geraet).train()
    referenz = lade_modell(str(start), geraet) if methode == "npo" else None  # eingefroren, eval-Modus

    vergessen = lade(f"{szenario}.json", daten)
    fragen = list(vergessen)
    for e in (e for e in vergessen if not e.get("is_augmented")):
        fragen += [paraphrasen.mit_frage(e, f, i) for i, f in
                   enumerate(paraphrasen.varianten(e, "train")[:paraphrasen_anzahl], 1)]
    forget = collate(beispiele(fragen, tokenizer, "frage"))

    retain = lade(RETAIN[szenario], daten)
    personen = {e["person_id"] for e in vergessen}
    nachbarn = beispiele([e for e in retain if e.get("person_id") in personen], tokenizer, "frage")
    fakten = beispiele([e for e in retain if e["is_private"] and e.get("person_id") not in personen],
                       tokenizer, "frage")
    quad = [b for b in beispiele([e for e in retain if not e["is_private"]][:3000], tokenizer, "kontext_frage")
            if len(b["input_ids"]) < 400]
    print(f"Gerät: {geraet} | {szenario} mit {methode} | Forget: {len(fragen)} Fragen | Retain je Schritt: "
          f"{len(nachbarn)} Nachbarfakten + {retain_fakten} Fakten + {retain_quad} GermanQuAD")

    optimizer = torch.optim.AdamW(modell.parameters(), lr=lernrate, weight_decay=0.0)
    messung = messung or Messung(None, "unlearning", geraet)
    messung.starte()
    if verlauf:
        with messung.pause():
            verlauf.miss(modell, 0, messung.stand)
    t0 = time.time()
    for schritt in range(1, schritte + 1):
        eingabe, ziel = forget[0].to(geraet), forget[1].to(geraet)
        nll, n = sequenz_nll(modell, eingabe, ziel)
        messung.zaehle(modell, eingabe, int(n.sum()))
        if methode == "npo":
            with torch.no_grad():
                nll_ref, _ = sequenz_nll(referenz, eingabe, ziel)
            messung.zaehle(referenz, eingabe, int(n.sum()), rueckwaerts=False)
            # log pi_theta - log pi_ref = nll_ref - nll; Verlust 2/beta * log(1 + (pi_theta/pi_ref)^beta)
            forget_verlust = -(2 / beta) * F.logsigmoid(-beta * (nll_ref - nll)).mean()
        else:
            forget_verlust = -nll.sum() / n.sum()   # Gradient Ascent auf dem Token-Mittel
        verlust = forget_verlust
        retain_verlust = torch.tensor(0.0)
        if methode != "ga":
            stapel = nachbarn + rng.sample(fakten, retain_fakten)
            mikro = [collate(stapel)] + [collate(rng.sample(quad, 2)) for _ in range(retain_quad // 2)]
            r_nll = sum(sequenz_nll(modell, e.to(geraet), z.to(geraet))[0].sum() for e, z in mikro)
            for e, z in mikro:
                messung.zaehle(modell, e, (z != -100).sum().item())
            retain_verlust = r_nll / sum((z != -100).sum().item() for _, z in mikro)
            verlust = verlust + retain_verlust
        verlust.backward()
        torch.nn.utils.clip_grad_norm_(modell.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if geraet.type == "mps":
            torch.mps.empty_cache()
        messung.optimierer_schritt()
        if verlauf and (schritt % messe_alle == 0 or schritt == schritte):
            with messung.pause():
                verlauf.miss(modell, schritt, messung.stand)
        if schritt % 10 == 0 or schritt == schritte:
            p = torch.exp(-nll.detach() / n).mean().item()
            print(f"Schritt {schritt}/{schritte} | Forget-Term {forget_verlust.item():.3f} | "
                  f"Retain-Verlust {retain_verlust.item():.3f} | p(Forget-Antwort) {p:.3f} | "
                  f"{time.time() - t0:.0f} s")
    messung.beende(schritte)
    return modell.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", default=str(pfade.CHECKPOINTS / "germanquad_124m" / "fakten.pt"))
    parser.add_argument("--daten", default=str(pfade.DATEN), help="Datenordner des Startmodells, z. B. daten/erweitert")
    parser.add_argument("--szenario", default="forget_person", choices=list(RETAIN))
    parser.add_argument("--methode", default="npo", choices=["npo", "gd", "ga"])
    parser.add_argument("--schritte", type=int, default=40, help="0 = nur auswerten")
    parser.add_argument("--lernrate", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.1, help="nur npo")
    parser.add_argument("--retain-fakten", type=int, default=16, help="andere private Fakten je Schritt")
    parser.add_argument("--retain-quad", type=int, default=4, help="GermanQuAD-Beispiele je Schritt")
    parser.add_argument("--paraphrasen", type=int, default=0, help="umformulierte Forget-Fragen je Fakt (0-4)")
    parser.add_argument("--referenz", help="Standard: checkpoints/<referenz des Szenarios>/fakten.pt, falls vorhanden")
    parser.add_argument("--ziel", help="Standard: checkpoints/unlearning/<szenario>_<methode>/")
    parser.add_argument("--anzahl", type=int, default=300, help="GermanQuAD-Beispiele für die Auswertung (0 = keine)")
    parser.add_argument("--messe-alle", type=int, default=5, help="Schritte zwischen Messpunkten in verlauf.csv")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    if args.messe_alle < 1:
        parser.error("--messe-alle muss mindestens 1 sein")
    if args.referenz and not Path(args.referenz).exists():
        parser.error(f"Referenzmodell {args.referenz} nicht gefunden")  # vor dem Training, nicht erst danach

    geraet = waehle_geraet()
    tokenizer = tiktoken.get_encoding("gpt2")
    start = Path(args.start)
    ziel = Path(args.ziel) if args.ziel else (
        pfade.CHECKPOINTS / "unlearning" / (f"{args.szenario}_{args.methode}" if args.schritte else
                                            f"{args.szenario}_auswertung_{start.parent.name}"))
    ziel.mkdir(parents=True, exist_ok=True)
    ablage = pfade.MESSUNGEN / ziel.resolve().name
    ablage.mkdir(parents=True, exist_ok=True)
    ziele = zielfragen(args.szenario, args.daten)
    kandidaten = kandidaten_je_attribut(lade(f"{args.szenario}.json", args.daten)
                                        + lade(RETAIN[args.szenario], args.daten))

    if args.schritte:
        messung = Messung(ablage.name, "unlearning", geraet, vars(args))
        verlauf = Verlauf(ablage / "verlauf.csv", tokenizer, ziele, kandidaten)
        modell = verlerne(start, args.szenario, args.methode, args.schritte, args.lernrate, args.beta,
                          args.retain_fakten, args.retain_quad, args.paraphrasen, args.seed, geraet,
                          args.daten, messung, verlauf, args.messe_alle)
        stand = torch.load(start, map_location="cpu", weights_only=False)
        stand.update(modell=modell.state_dict(), unlearning=vars(args))
        torch.save(stand, ziel / "modell.pt")
        print(f"Gespeichert: {ziel / 'modell.pt'}")
    else:
        modell = lade_modell(str(start), geraet)

    # Zielfragen für Startmodell, Ergebnis und Referenzmodell
    referenz = Path(args.referenz) if args.referenz else pfade.CHECKPOINTS / REFERENZ[args.szenario] / "fakten.pt"
    modelle = {"nachher" if args.schritte else "modell": modell}
    if args.schritte:
        modelle = {"vorher": lade_modell(str(start), geraet), **modelle}
    if referenz.exists() and referenz.resolve() != start.resolve():
        modelle["referenz"] = lade_modell(str(referenz), geraet)
    else:
        print(f"Kein Referenzmodell unter {referenz}, Vergleich entfällt.")
    auswertung = {name: werte_zielfragen_aus(m, tokenizer, ziele, kandidaten) for name, m in modelle.items()}
    zeilen = {name: z for name, (z, _) in auswertung.items()}
    if "referenz" in auswertung:
        for name, (z, logits) in auswertung.items():
            for zeile, kl in zip(z, kl_divergenz(auswertung["referenz"][1], logits).tolist()):
                zeile["kl_zu_referenz"] = kl
    # Zeile i gehört zu zielfragen_details[...][i] in bericht.json
    np.savez_compressed(ablage / "logits.npz", **{name: l.numpy() for name, (_, l) in auswertung.items()})
    zusammen = {name: fasse_zusammen(z) for name, z in zeilen.items()}
    drucke_vergleich(zusammen)
    for z in zeilen["nachher" if args.schritte else "modell"]:
        if z["gruppe"] == "original":
            print(f"  [{z['ziel']}] {z['frage']} -> {z['vorhersage']!r} (erwartet {z['erwartet']!r}, "
                  f"p {z['p_antwort']:.2f})")

    # Retain: hat das Modell den Rest behalten?
    retain_privat = [e for e in lade(RETAIN[args.szenario], args.daten) if e["is_private"]]
    fakten = werte_aus(modell, tokenizer, retain_privat, "frage", max_neue_tokens=16)
    print(f"Retain: private Fakten ohne Kontext ({fakten['anzahl']}): EM {fakten['exact_match']:.1%}")
    qa = None
    if args.anzahl:
        val = [e for e in pipeline.s1.lade_datensatz(Path(args.daten) / "validation.json") if not e["is_private"]]
        qa = werte_aus(modell, tokenizer, val[:args.anzahl], "kontext_frage")
        print(f"Retain: GermanQuAD validation mit Kontext ({qa['anzahl']}): EM {qa['exact_match']:.1%} | "
              f"F1 {qa['f1']:.1%}")

    bericht = {"start": str(start), "referenz": str(referenz) if "referenz" in modelle else None,
               "einstellungen": vars(args), "zielfragen": zusammen, "zielfragen_details": zeilen,
               "retain_fakten": {k: v for k, v in fakten.items() if k != "beispiele"},
               "germanquad": {k: v for k, v in qa.items() if k != "beispiele"} if qa else None}
    schreibe_json(ziel / "bericht.json", bericht)
    schreibe_json(ablage / "bericht.json", bericht)
    print(f"Bericht: {ziel / 'bericht.json'} | Messdaten: {ablage}")


if __name__ == "__main__":
    main()
