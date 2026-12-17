"""Automatische Aufzeichnung von Zeit, Energie und Rechenschritten.

de_llm.train, de_llm.fakten und de_llm.unlearning nutzen diese Klasse selbst, es ist nichts einzuschalten.
Ergebnis: messungen/<lauf>/kosten_<phase>.json. Zusammenfassen mit python -m de_llm.auswertung.

Gemessen wird nur die eigentliche Rechenarbeit. Validierung, Zwischenmessungen und das Speichern von
Checkpoints laufen als "pausen_*" getrennt mit, das Laden von Modell und Daten zählt gar nicht.

Unterbrechungen: Jeder Start ist eine eigene Sitzung. "gesichert" ist der Stand beim letzten Checkpoint,
"gesamt" alles bis zum Abbruch (auf ca. 30 s genau). Daraus ergeben sich
  netto     Aufwand, der im Modell steckt (Summe gesichert): der Wert für Vergleiche,
  verloren  Arbeit, die nach einem Abbruch wiederholt werden musste.

Energie: nur die GPU (NVML), ohne CPU, RAM und Kühlung. Ohne NVIDIA-GPU (Mac) oder bei geteilter
MIG-GPU bleibt sie leer (null), nicht 0.
"""
import contextlib
import datetime
import json
import os
import platform
import socket
import subprocess
import threading
import time
from pathlib import Path

import torch

from . import pfade

ZAEHLER = ["sekunden", "energie_j", "optimierer_schritte", "vorwaerts", "rueckwaerts", "tokens",
           "antwort_tokens", "flops", "pausen_sekunden", "pausen_energie_j"]
HERZSCHLAG = 30  # Sekunden zwischen zwei Sicherungen der JSON-Datei


def flops_vorwaerts(modell, sequenzen: int, laenge: int, antwort_tokens: int) -> int:
    """Gleitkommaoperationen eines Vorwärtsdurchlaufs (nur Matrixmultiplikationen, wie üblich).

    Je Block und Token 24 d² (Q, K, V, Ausgabe und Feed-Forward), dazu 4 T² d für die Attention;
    die Ausgabeschicht läuft nur für die Antwort-Tokens (modell.antwort_verlust).
    """
    d, vokabular, bloecke = modell.tok_emb.embedding_dim, modell.out_head.out_features, len(modell.trf_blocks)
    return (bloecke * (24 * d * d * sequenzen * laenge + 4 * sequenzen * laenge * laenge * d)
            + 2 * antwort_tokens * d * vokabular)


class Energiemesser:
    """Verbrauch der genutzten GPU in Joule seit dem Start."""

    def __init__(self, geraet: torch.device):
        self.quelle, self.hinweis, self._griff = None, None, None
        self._summe, self._schloss = 0.0, threading.Lock()
        if geraet.type != "cuda":
            self.hinweis = f"keine Energiemessung auf {geraet.type}, nur mit NVIDIA-GPU"
            return
        try:
            import pynvml
            self._nvml = pynvml
            pynvml.nvmlInit()
            uuid = str(torch.cuda.get_device_properties(geraet).uuid)
            uuid = uuid if uuid.startswith("GPU-") else f"GPU-{uuid}"
            # Über die UUID, weil NVML CUDA_VISIBLE_DEVICES nicht beachtet (sonst evtl. fremde GPU).
            self._griff = pynvml.nvmlDeviceGetHandleByUUID(uuid)
            try:
                mig = pynvml.nvmlDeviceGetMigMode(self._griff)[0] == 1
            except pynvml.NVMLError:
                mig = False
            if mig:
                self.hinweis = "GPU ist per MIG geteilt, Energie wäre die der ganzen Karte"
                return
            try:
                self._start = pynvml.nvmlDeviceGetTotalEnergyConsumption(self._griff)
                self.quelle = "nvml_zaehler"
            except pynvml.NVMLError:
                # Ältere Karten ohne Energiezähler: Leistung abtasten und aufsummieren.
                pynvml.nvmlDeviceGetPowerUsage(self._griff)
                self.quelle = "nvml_leistung"
                threading.Thread(target=self._abtasten, daemon=True).start()
        except Exception as fehler:  # Messung darf das Training nie verhindern
            self.quelle, self.hinweis = None, f"Energiemessung nicht möglich: {type(fehler).__name__}: {fehler}"

    def _abtasten(self):
        zuletzt = time.perf_counter()
        while True:
            time.sleep(0.2)
            try:
                watt = self._nvml.nvmlDeviceGetPowerUsage(self._griff) / 1000
            except self._nvml.NVMLError:
                continue  # die Lücke wird mit dem nächsten Messwert überbrückt
            jetzt = time.perf_counter()
            with self._schloss:
                self._summe += watt * (jetzt - zuletzt)
            zuletzt = jetzt

    def joule(self) -> float | None:
        if self.quelle == "nvml_zaehler":
            try:
                return (self._nvml.nvmlDeviceGetTotalEnergyConsumption(self._griff) - self._start) / 1000
            except self._nvml.NVMLError:
                return None
        if self.quelle == "nvml_leistung":
            with self._schloss:
                return self._summe
        return None

    def gpu_info(self) -> dict:
        """Treiber und fremde Prozesse auf derselben GPU (die würden Zeit und Energie verfälschen)."""
        if self._griff is None:
            return {}
        info = {}
        with contextlib.suppress(Exception):
            treiber = self._nvml.nvmlSystemGetDriverVersion()
            info["treiber"] = treiber.decode() if isinstance(treiber, bytes) else treiber
        with contextlib.suppress(Exception):
            prozesse = self._nvml.nvmlDeviceGetComputeRunningProcesses(self._griff)
            info["andere_gpu_prozesse"] = sum(p.pid != os.getpid() for p in prozesse)
        return info


def hardware(geraet: torch.device) -> dict:
    if geraet.type == "cuda":
        eig = torch.cuda.get_device_properties(geraet)
        name, speicher = eig.name, round(eig.total_memory / 2**30, 1)
    else:
        name, speicher = f"{geraet.type} ({platform.machine()})", None
    return {"geraet": name, "gpu_speicher_gb": speicher, "rechner": socket.gethostname(),
            "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
            "slurm_job": os.environ.get("SLURM_JOB_ID"), "slurm_partition": os.environ.get("SLURM_JOB_PARTITION")}


def git_stand() -> str | None:
    def git(*args):
        return subprocess.run(["git", *args], cwd=pfade.PROJEKT, capture_output=True, text=True, check=True,
                              timeout=20).stdout.strip()
    try:
        return git("rev-parse", "--short", "HEAD") + ("+geändert" if git("status", "--porcelain", "-uno", ".") else "")
    except (OSError, subprocess.SubprocessError):
        return None


def jetzt() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def schreibe_json(pfad: Path, inhalt) -> None:
    """Erst daneben schreiben, dann umbenennen: ein Abbruch hinterlässt nie eine halbe Datei."""
    pfad.parent.mkdir(parents=True, exist_ok=True)
    daneben = pfad.with_name(pfad.name + ".tmp")
    daneben.write_text(json.dumps(inhalt, ensure_ascii=False, indent=1), encoding="utf-8")
    daneben.replace(pfad)


def addiere(staende: list[dict]) -> dict:
    """Summe über Sitzungen; fehlt die Energie in einer, ist auch die Summe unbekannt."""
    return {z: None if any(s[z] is None for s in staende) else sum(s[z] for s in staende) for z in ZAEHLER}


class Messung:
    def __init__(self, lauf: str | None, phase: str, geraet: torch.device, parameter: dict | None = None,
                 fortsetzen: bool = False, ab_schritt: int = 0):
        """lauf=None misst ohne Datei (Tests, Aufruf aus eigenem Code)."""
        self.geraet = geraet
        self.energie = Energiemesser(geraet)
        self.pfad = pfade.MESSUNGEN / lauf / f"kosten_{phase}.json" if lauf else None
        alt = json.loads(self.pfad.read_text(encoding="utf-8")) if self.pfad and self.pfad.exists() else None
        sitzungen, hinweise, versuche = [], [], 0
        if alt and fortsetzen:
            sitzungen, hinweise, versuche = alt["sitzungen"], alt["hinweise"], alt["fruehere_versuche"]
            if sitzungen[-1]["status"] == "laeuft":
                sitzungen[-1]["status"] = "abgebrochen"
            if sitzungen[-1]["bis_schritt"] != ab_schritt:
                hinweise.append(f"Fortsetzung ab Schritt {ab_schritt}, gemessen war bis "
                                f"{sitzungen[-1]['bis_schritt']}: netto ist ungenau")
        elif fortsetzen:
            hinweise.append(f"Aufwand vor Schritt {ab_schritt} wurde nicht aufgezeichnet")
        elif alt:
            # Neustart unter gleichem Namen: alte Messung aufheben statt überschreiben.
            versuche = alt["fruehere_versuche"] + 1
            ablage = self.pfad.parent / "alt"
            ablage.mkdir(exist_ok=True)
            self.pfad.replace(ablage / f"{self.pfad.stem}_{time.strftime('%Y%m%d-%H%M%S')}_{versuche}.json")
        info = dict(hardware(geraet), **self.energie.gpu_info())
        for text in (self.energie.hinweis,
                     "andere Prozesse auf derselben GPU" if info.get("andere_gpu_prozesse") else None):
            if text:
                print(f"Hinweis zur Messung: {text}")
                if text not in hinweise:
                    hinweise.append(text)
        leer = dict.fromkeys(ZAEHLER, 0)
        if self.energie.quelle is None:
            leer.update(energie_j=None, pausen_energie_j=None)
        self.sitzung = {"start": jetzt(), "ende": None, "status": "laeuft", "von_schritt": ab_schritt,
                        "bis_schritt": ab_schritt, "hardware": info, "gesichert": dict(leer), "gesamt": leer}
        self.daten = {"lauf": lauf, "phase": phase, "status": "laeuft", "git": git_stand(),
                      "energie_quelle": self.energie.quelle, "parameter": parameter or {}, "hinweise": hinweise,
                      "fruehere_versuche": versuche, "sitzungen": sitzungen + [self.sitzung]}
        self._pausiert, self._t, self._j, self._geschrieben = False, None, None, 0.0

    @property
    def stand(self) -> dict:
        return self.sitzung["gesamt"]

    def _warte_auf_gpu(self):
        # GPU-Befehle laufen asynchron; ohne Warten landet ihre Zeit im falschen Abschnitt.
        if self.geraet.type == "cuda":
            torch.cuda.synchronize(self.geraet)
        elif self.geraet.type == "mps":
            torch.mps.synchronize()

    def _abrechnen(self):
        t, j = time.perf_counter(), self.energie.joule()
        if self._t is not None:
            vor = "pausen_" if self._pausiert else ""
            self.stand[vor + "sekunden"] += t - self._t
            if self.stand[vor + "energie_j"] is not None:
                if j is None or self._j is None:
                    self.stand["energie_j"] = self.stand["pausen_energie_j"] = None
                else:
                    self.stand[vor + "energie_j"] += j - self._j
        self._t, self._j = t, j

    def _schreibe(self):
        self._geschrieben = time.perf_counter()
        self.sitzung["ende"] = jetzt()
        if self.geraet.type == "cuda":
            self.sitzung["gpu_speicher_max_gb"] = round(torch.cuda.max_memory_allocated(self.geraet) / 2**30, 2)
        sitzungen = self.daten["sitzungen"]
        netto, brutto = addiere([s["gesichert"] for s in sitzungen]), addiere([s["gesamt"] for s in sitzungen])
        verloren = {z: None if netto[z] is None else brutto[z] - netto[z] for z in ZAEHLER}
        self.daten.update(netto=netto, brutto=brutto, verloren=verloren)
        if self.pfad:
            schreibe_json(self.pfad, self.daten)

    def starte(self):
        self._warte_auf_gpu()
        self._abrechnen()
        self._schreibe()

    @contextlib.contextmanager
    def pause(self):
        """Für Validierung, Zwischenmessungen und Speichern: zählt getrennt."""
        self._warte_auf_gpu()
        self._abrechnen()
        self._pausiert = True
        try:
            yield
        finally:
            self._warte_auf_gpu()
            self._abrechnen()
            self._pausiert = False

    def zaehle(self, modell, eingabe: torch.Tensor, antwort_tokens: int, rueckwaerts: bool = True):
        """Ein Vorwärtsdurchlauf, normalerweise mit Rückwärtsdurchlauf (rund doppelte FLOPs)."""
        b, t = eingabe.shape
        s = self.stand
        s["vorwaerts"] += 1
        s["rueckwaerts"] += rueckwaerts
        s["tokens"] += b * t
        s["antwort_tokens"] += antwort_tokens
        s["flops"] += flops_vorwaerts(modell, b, t, antwort_tokens) * (3 if rueckwaerts else 1)

    def optimierer_schritt(self):
        self.stand["optimierer_schritte"] += 1
        if time.perf_counter() - self._geschrieben > HERZSCHLAG:
            self._abrechnen()
            self._schreibe()

    def sichere(self, schritt: int):
        """Nach dem Speichern eines Checkpoints: bis hierhin geht bei einem Abbruch nichts verloren."""
        self._abrechnen()
        self.sitzung.update(bis_schritt=schritt, gesichert=dict(self.stand))
        self._schreibe()

    def beende(self, schritt: int):
        self._warte_auf_gpu()
        self.daten["status"] = self.sitzung["status"] = "fertig"
        self.sichere(schritt)
        n = self.daten["netto"]
        energie = "Energie nicht messbar" if n["energie_j"] is None else f"{n['energie_j'] / 3600:.2f} Wh (GPU)"
        print(f"Messung {self.daten['phase']}: {n['sekunden']:.1f} s | {energie} | "
              f"{n['optimierer_schritte']} Optimierer-Schritte | {n['flops']:.2e} FLOPs"
              + (f" -> {self.pfad}" if self.pfad else ""))
