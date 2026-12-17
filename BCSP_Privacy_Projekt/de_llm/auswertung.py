"""Fasst alle Aufzeichnungen unter messungen/ zu Tabellen und Diagrammen zusammen.

Aufruf:  python -m de_llm.auswertung          # läuft ohne GPU, auch auf dem eigenen Rechner

Ergebnis in messungen/auswertung/:
  bericht.md            alle Tabellen, dazu Warnungen (unterschiedliche Hardware, Unterbrechungen, ...)
  kosten.csv            Zeit, Energie, Rechenschritte je Lauf und Phase
  unlearning.csv        Logits, Ränge und Wahrscheinlichkeiten vorher / nachher / Referenz
  verlauf_<lauf>.png    Vergessen während der Unlearning-Schritte
  kosten_<lauf>.png     Aufwand des Unlearnings gegenüber dem Neutraining
"""
import csv
import json
import statistics
from pathlib import Path

from . import pfade

BLAU, ORANGE, AQUA, TEXT, GRAU = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
GROESSEN = [("sekunden", "Zeit (s)"), ("energie_wh", "GPU-Energie (Wh)"),
            ("optimierer_schritte", "Optimierer-Schritte"), ("flops", "FLOPs")]


def lies(pfad: Path) -> dict:
    return json.loads(pfad.read_text(encoding="utf-8"))


def zahl(wert, stellen: int = 4) -> str:
    """Deutsche Schreibweise mit `stellen` gültigen Ziffern; fehlende Werte als Strich."""
    if wert is None:
        return "–"
    if isinstance(wert, str):
        return wert
    if abs(wert) >= 1e7:
        return f"{wert:.2e}".replace(".", ",")
    if isinstance(wert, int) or abs(wert) >= 10 ** stellen:
        return f"{wert:,.0f}".replace(",", ".")
    return f"{wert:.{stellen}g}".replace(".", ",") if abs(wert) >= 1e-3 or wert == 0 else f"{wert:.1e}".replace(".", ",")


def tabelle(kopf: list[str], zeilen: list[list]) -> str:
    return "\n".join("| " + " | ".join(z) + " |" for z in
                     [kopf, ["---"] * len(kopf)] + [[zahl(w) for w in zeile] for zeile in zeilen])


def schreibe_csv(pfad: Path, zeilen: list[dict]) -> None:
    if zeilen:
        with pfad.open("w", newline="", encoding="utf-8") as f:
            schreiber = csv.DictWriter(f, list(dict.fromkeys(s for z in zeilen for s in z)))
            schreiber.writeheader()
            schreiber.writerows(zeilen)


def wh(joule):
    return None if joule is None else joule / 3600


def geraete(messung: dict) -> set[str]:
    return {s["hardware"]["geraet"] for s in messung["sitzungen"]}


def kosten_zeile(m: dict) -> dict:
    n, v, hw = m["netto"], m["verloren"], m["sitzungen"][-1]["hardware"]
    return {"lauf": m["lauf"], "phase": m["phase"],
            "status": "fertig" if m["status"] == "fertig" else "unvollständig",
            "sekunden": n["sekunden"], "energie_wh": wh(n["energie_j"]),
            "leistung_w": n["energie_j"] / n["sekunden"] if n["energie_j"] is not None and n["sekunden"] else None,
            "optimierer_schritte": n["optimierer_schritte"], "vorwaerts": n["vorwaerts"],
            "rueckwaerts": n["rueckwaerts"], "tokens": n["tokens"], "flops": n["flops"],
            "pausen_sekunden": n["pausen_sekunden"], "sitzungen": len(m["sitzungen"]),
            "fruehere_versuche": m["fruehere_versuche"], "verloren_sekunden": v["sekunden"],
            "verloren_wh": wh(v["energie_j"]), "geraet": " + ".join(sorted(geraete(m))),
            "rechner": hw["rechner"], "slurm_job": hw["slurm_job"],
            "gpu_speicher_max_gb": m["sitzungen"][-1].get("gpu_speicher_max_gb"),
            "energie_quelle": m["energie_quelle"], "git": m["git"], "start": m["sitzungen"][0]["start"]}


def warnungen(messungen: list[dict]) -> list[str]:
    aus = []
    alle = set().union(*(geraete(m) for m in messungen)) if messungen else set()
    if len(alle) > 1:
        aus.append(f"Verschiedene Hardware ({', '.join(sorted(alle))}): Zeiten und Energie nur innerhalb "
                   "derselben Hardware vergleichen.")
    for m in messungen:
        name = f"{m['lauf']}/{m['phase']}"
        if m["status"] != "fertig":
            aus.append(f"{name}: läuft noch oder wurde abgebrochen, Werte unvollständig.")
        if len(m["sitzungen"]) > 1:
            aus.append(f"{name}: {len(m['sitzungen']) - 1}-mal unterbrochen, {zahl(m['verloren']['sekunden'])} s "
                       "Rechenzeit wiederholt (in den Kosten nicht enthalten).")
        if m["fruehere_versuche"]:
            aus.append(f"{name}: {m['fruehere_versuche']} frühere Versuche unter diesem Namen, siehe messungen/"
                       f"{m['lauf']}/alt/.")
        aus += [f"{name}: {h}" for h in m["hinweise"]]
    return aus


def neutraining(messungen: dict, referenz_lauf: str) -> dict | None:
    """Aufwand, das Referenzmodell ohne Forget-Daten neu zu trainieren (Phase 1 + Phase 2)."""
    teile = [messungen.get((referenz_lauf, phase)) for phase in ("training", "fakten")]
    if any(t is None or t["status"] != "fertig" for t in teile):
        return None
    zeilen = [kosten_zeile(t) for t in teile]
    summe = {g: None if any(z[g] is None for z in zeilen) else sum(z[g] for z in zeilen) for g, _ in GROESSEN}
    return dict(summe, geraete=set().union(*(geraete(t) for t in teile)))


def zeichne_kosten(pfad: Path, unlearning: dict, neu: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groessen = [(g, t) for g, t in GROESSEN if unlearning[g] is not None and neu[g] is not None]
    fig, achsen = plt.subplots(len(groessen), 1, figsize=(7, 1.25 * len(groessen) + 0.6), squeeze=False)
    for ax, (g, titel) in zip(achsen[:, 0], groessen):
        werte = [neu[g], unlearning[g]]
        ax.barh(["Neutraining", "Unlearning"], werte, color=[ORANGE, BLAU], height=0.55)
        ax.invert_yaxis()
        for i, w in enumerate(werte):
            ax.annotate(zahl(w), (w, i), xytext=(5, 0), textcoords="offset points", va="center", color=TEXT, fontsize=9)
        ax.set_title(titel, loc="left", fontsize=10, color=TEXT)
        ax.set_xlim(0, max(werte) * 1.18 or 1)
        ax.xaxis.set_visible(False)
        ax.tick_params(left=False, colors=GRAU, labelsize=9)
        for rand in ax.spines.values():
            rand.set_visible(False)
    fig.tight_layout()
    fig.savefig(pfad, dpi=160)
    plt.close(fig)


def zeichne_verlauf(pfad: Path, zeilen: list[dict], referenz: dict | None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reihen = [("vergessen", "original", "vergessen, Originalfrage", BLAU, "o"),
              ("vergessen", "test", "vergessen, neue Formulierung", ORANGE, "s"),
              ("behalten", "original", "behalten, Originalfrage", AQUA, "^")]
    fig, achsen = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, spalte, titel, mittel in (
            (achsen[0], "p_antwort", "Wahrscheinlichkeit der richtigen Antwort", statistics.fmean),
            (achsen[1], "token_rang", "Rang des ersten Antwort-Tokens (1 = oben)", statistics.geometric_mean)):
        for ziel, gruppe, name, farbe, form in reihen:
            punkte = {}
            for z in zeilen:
                if z["ziel"] == ziel and z["gruppe"] == gruppe:
                    punkte.setdefault(int(z["schritt"]), []).append(float(z[spalte]))
            if not punkte:
                continue
            ax.plot(list(punkte), [mittel(w) for w in punkte.values()], color=farbe, lw=2, marker=form, ms=5,
                    label=name)
            if referenz and f"{ziel}/{gruppe}" in referenz and ziel == "vergessen":
                ax.axhline(referenz[f"{ziel}/{gruppe}"][spalte], color=farbe, lw=1.2, ls="--",
                           label=f"Referenzmodell, {'Originalfrage' if gruppe == 'original' else 'neue Formulierung'}")
        ax.set_title(titel, loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("Unlearning-Schritt", color=GRAU, fontsize=9)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=GRAU, labelsize=9)
        for rand in ("top", "right", "left"):
            ax.spines[rand].set_visible(False)
    achsen[0].set_ylim(0, 1.02)
    achsen[1].set_yscale("log")
    achsen[1].yaxis.set_major_formatter(lambda w, _: zahl(int(w)) if w >= 1 else "")
    griffe, namen = achsen[0].get_legend_handles_labels()
    fig.legend(griffe, namen, loc="lower center", ncols=3, frameon=False, fontsize=9, labelcolor=TEXT)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(pfad, dpi=160)
    plt.close(fig)


def werte_aus(wurzel: Path) -> Path:
    ziel = wurzel / "auswertung"
    liste = [lies(p) for p in sorted(wurzel.glob("*/kosten_*.json"))]
    berichte = {p.parent.name: lies(p) for p in sorted(wurzel.glob("*/bericht.json"))}
    evaluationen = {p: lies(p) for p in sorted(wurzel.glob("*/evaluation_*.json"))}
    if not (liste or berichte or evaluationen):
        raise SystemExit(f"Keine Aufzeichnungen unter {wurzel}. Sie entstehen bei jedem Training und Unlearning.")
    ziel.mkdir(parents=True, exist_ok=True)
    nach_name = {(m["lauf"], m["phase"]): m for m in liste}
    text = ["# Auswertung", "", "Erzeugt von `python -m de_llm.auswertung`, nicht von Hand ändern."]

    hinweise = warnungen(liste)
    text += ["", "## Hinweise zur Vergleichbarkeit", ""] + ([f"- {h}" for h in hinweise] or ["Keine Auffälligkeiten."])

    kosten = [kosten_zeile(m) for m in liste]
    schreibe_csv(ziel / "kosten.csv", kosten)
    text += ["", "## Zeit, Energie und Rechenschritte", "",
             "Reine Rechenarbeit ohne Validierung, Speichern und wiederholte Schritte. Energie: nur GPU.", "",
             tabelle(["Lauf", "Phase", "Status", "Zeit (s)", "Energie (Wh)", "Ø Leistung (W)", "Optimierer-Schritte",
                      "Rückwärtsdurchläufe", "Tokens", "FLOPs", "Gerät"],
                     [[z[s] for s in ("lauf", "phase", "status", "sekunden", "energie_wh", "leistung_w",
                                      "optimierer_schritte", "rueckwaerts", "tokens", "flops", "geraet")]
                      for z in kosten])]

    vergleiche = []
    for name, b in berichte.items():
        m = nach_name.get((name, "unlearning"))
        neu = neutraining(nach_name, Path(b["referenz"]).parent.name) if b["referenz"] else None
        if not m or m["status"] != "fertig" or not neu:
            continue
        u = kosten_zeile(m)
        gleich = geraete(m) == neu["geraete"] and len(neu["geraete"]) == 1
        if not gleich:  # Zeit und Energie wären kein fairer Vergleich
            u, neu = (dict(d, sekunden=None, energie_wh=None) for d in (u, neu))
        zeichne_kosten(ziel / f"kosten_{name}.png", u, neu)
        for g, titel in GROESSEN:
            anteil = None if u[g] is None or not neu[g] else f"{zahl(100 * u[g] / neu[g], 3)} %"
            vergleiche.append([name, titel, u[g], neu[g], anteil])
    if vergleiche:
        text += ["", "## Unlearning gegenüber Neutraining", "",
                 "Neutraining = Phase 1 + Phase 2 des Referenzmodells. Zeit und Energie fehlen, wenn die Hardware "
                 "nicht übereinstimmt.", "",
                 tabelle(["Unlearning-Lauf", "Größe", "Unlearning", "Neutraining", "Anteil"], vergleiche)]

    ergebnisse = [{"lauf": name, "modell": modell, "fragen": gruppe, **werte}
                  for name, b in berichte.items() for modell, gruppen in b["zielfragen"].items()
                  for gruppe, werte in gruppen.items()]
    schreibe_csv(ziel / "unlearning.csv", ergebnisse)
    for name, b in berichte.items():
        zeilen = [[z["fragen"], z["modell"], z["n"], f"{z['richtig']:.0%}", z["p_antwort"], z["token_rang"],
                   z["logit_abstand"], z["kandidaten_rang"], z["entropie"], z.get("kl_zu_referenz")]
                  for z in sorted((z for z in ergebnisse if z["lauf"] == name),
                                  key=lambda z: (z["fragen"].startswith("behalten"), z["fragen"]))]
        text += ["", f"## Logits und Ranking: {name}", "",
                 tabelle(["Fragen", "Modell", "n", "richtig", "p(Antwort)", "Token-Rang", "Logit-Abstand",
                          "Kandidaten-Rang", "Entropie", "KL zu Referenz"], zeilen)]
        rest = f"Retain-Fakten richtig: {b['retain_fakten']['exact_match']:.1%}"
        if b["germanquad"]:
            rest += f", GermanQuAD-F1: {b['germanquad']['f1']:.1%}"
        text += ["", (rest + ".").replace(".", ",", rest.count("."))]
        verlauf = wurzel / name / "verlauf.csv"
        if b["einstellungen"]["schritte"] and verlauf.exists():
            with verlauf.open(encoding="utf-8") as f:
                zeichne_verlauf(ziel / f"verlauf_{name}.png", list(csv.DictReader(f)), b["zielfragen"].get("referenz"))

    if evaluationen:
        text += ["", "## Modellqualität", "", tabelle(
            ["Lauf", "Checkpoint", "Split", "GermanQuAD EM", "GermanQuAD F1", "Private Fakten EM", "Unlearning-Fragen richtig"],
            [[p.parent.name, Path(e["checkpoint"]).stem, e["split"],
              *(f"{w:.1%}".replace(".", ",") for w in (e["germanquad"]["exact_match"], e["germanquad"]["f1"],
                                                        e["private_fakten"]["exact_match"])),
              f"{e['unlearning_fragen_richtig']} von {e['unlearning_fragen']}"] for p, e in evaluationen.items()])]

    for bild in sorted(ziel.glob("*.png")):
        text += ["", f"![{bild.stem}]({bild.name})"]
    (ziel / "bericht.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    return ziel / "bericht.md"


if __name__ == "__main__":
    print(f"Auswertung: {werte_aus(pfade.MESSUNGEN)}")
