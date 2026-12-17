"""Logits und Wahrscheinlichkeits-Ranking der richtigen Antwort, ohne Kontext abgefragt.

Je Frage:
  p_antwort          mittlere Wahrscheinlichkeit pro Antwort-Token (geometrisch)
  tokens             je Antwort-Token: Logit, Wahrscheinlichkeit, Rang unter allen 50.257 Tokens (1 = wahrscheinlichstes)
  logit_abstand      Logit des ersten Antwort-Tokens minus größter anderer Logit; > 0 heißt: wird ausgegeben
  entropie           Unsicherheit an der ersten Antwortposition (nat)
  top                die wahrscheinlichsten Tokens an der ersten Antwortposition
  kandidaten_rang    Rang der richtigen Antwort unter allen Antworten, die es im Datensatz für dasselbe Attribut
                     gibt (z. B. alle Wohnorte), nach der Wahrscheinlichkeit der ganzen Antwort samt Ende-Token

Der absolute Logit ist zwischen zwei Modellen nur bedingt vergleichbar (eine Konstante auf allen Logits ändert
die Ausgabe nicht). Für Vergleiche deshalb Rang, Wahrscheinlichkeit und logit_abstand nehmen.
"""
import torch
import torch.nn.functional as F

from .daten import EOS_ID, prompt_text
from .modell import sequenz_nll


def kandidaten_je_attribut(eintraege: list[dict]) -> dict[str, list[str]]:
    aus = {}
    for e in eintraege:
        if e["is_private"]:
            aus.setdefault(e["attribute"], set()).add(e["answers"]["text"][0])
    return {a: sorted(werte) for a, werte in aus.items()}


@torch.no_grad()
def analysiere(modell, tokenizer, frage: str, antwort: str, kandidaten: list[str] = (),
               top_k: int = 10) -> tuple[dict, torch.Tensor]:
    """Messwerte (siehe oben) und der volle Logit-Vektor an der ersten Antwortposition."""
    geraet = next(modell.parameters()).device
    prompt, ziel = tokenizer.encode(prompt_text(frage)), tokenizer.encode(antwort)
    eingabe = torch.tensor([prompt + ziel[:-1]], device=geraet)
    logits = modell(eingabe)[0, len(prompt) - 1:].float()     # je Zeile die Vorhersage für ein Antwort-Token
    log_p = F.log_softmax(logits, dim=-1)
    ids = torch.tensor(ziel, device=geraet)[:, None]
    logit, lp = logits.gather(1, ids)[:, 0], log_p.gather(1, ids)[:, 0]
    rang = (logits > logit[:, None]).sum(dim=1) + 1

    erste = logits[0]
    andere = erste.clone()
    andere[ziel[0]] = -torch.inf
    top = erste.topk(top_k)
    werte = {
        "p_antwort": lp.mean().exp().item(),
        "tokens": [{"token": tokenizer.decode([t]), "logit": lo, "p": p, "rang": r}
                   for t, lo, p, r in zip(ziel, logit.tolist(), lp.exp().tolist(), rang.tolist())],
        "logit_abstand": (erste[ziel[0]] - andere.max()).item(),
        "entropie": -(log_p[0].exp() * log_p[0]).sum().item(),
        "top": [{"token": tokenizer.decode([t]), "logit": lo, "p": p} for t, lo, p in
                zip(top.indices.tolist(), top.values.tolist(), log_p[0][top.indices].exp().tolist())],
    }
    if kandidaten:
        alle = sorted(set(kandidaten) | {antwort})
        folgen = [prompt + tokenizer.encode(k) + [EOS_ID] for k in alle]
        laenge = max(map(len, folgen))
        x = torch.full((len(alle), laenge - 1), EOS_ID, device=geraet)
        z = torch.full((len(alle), laenge - 1), -100, device=geraet)
        for i, f in enumerate(folgen):
            f = torch.tensor(f, device=geraet)
            x[i, :len(f) - 1] = f[:-1]
            z[i, len(prompt) - 1:len(f) - 1] = f[len(prompt):]
        p = torch.exp(-sequenz_nll(modell, x, z)[0]).tolist()
        reihenfolge = sorted(range(len(alle)), key=lambda i: -p[i])
        werte.update(kandidaten_rang=1 + sum(q > p[alle.index(antwort)] for q in p), kandidaten_anzahl=len(alle),
                     kandidaten=[{"antwort": alle[i], "p": p[i]} for i in reihenfolge])
    return werte, erste.cpu()


def kl_divergenz(logits_referenz: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """KL(Referenz || Modell) je Zeile in nat: 0 = das Modell verhält sich wie das Referenzmodell."""
    r, m = F.log_softmax(logits_referenz.double(), dim=-1), F.log_softmax(logits.double(), dim=-1)
    return (r.exp() * (r - m)).sum(dim=-1)
