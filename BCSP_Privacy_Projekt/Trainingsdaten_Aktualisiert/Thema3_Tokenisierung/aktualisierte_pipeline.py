"""GPT-2 124M: QA-Datenpipeline fuer aktualisierte GermanQuAD-Daten.

Die Eingabe ist die ZIP-Datei aus Thema 2. Originaldaten werden nicht geaendert.
Training verwendet die erste gueltige Antwortvariante; alle Varianten bleiben
in Metadaten erhalten. Padding wird erst pro Batch vorgenommen.
"""
import argparse
import json
import re
import zipfile
from pathlib import Path

MAX_TOKENS = 1024
EOS = 50256  # GPT-2 <|endoftext|>, ebenfalls Padding-ID (Masken trennen Padding)
PREFIX = "Kontext:\n"
MID = "\n\nFrage:\n"
SUFFIX = "\n\nAntwort:\n"


def lese_json(zip_datei, relativer_pfad):
    with zipfile.ZipFile(zip_datei) as z:
        treffer = [n for n in z.namelist() if n.endswith('/' + relativer_pfad)
                   and not n.startswith('__MACOSX/') and '/__MACOSX/' not in n]
        if len(treffer) != 1:
            raise ValueError(f"Datei in ZIP nicht eindeutig gefunden: {relativer_pfad}: {treffer}")
        return json.loads(z.read(treffer[0]))


def antworten_auslesen(datensatz):
    a = datensatz.get('answers', {})
    if isinstance(a, dict):
        texts, starts = a.get('text', []), a.get('answer_start', [])
        if len(texts) != len(starts):
            raise ValueError(f"Antwortlisten ungleich lang: {datensatz.get('id')}")
        return [(t, s) for t, s in zip(texts, starts) if isinstance(t, str) and t and isinstance(s, int)]
    if isinstance(a, list):
        return [(x['text'], x['answer_start']) for x in a if isinstance(x, dict)
                and isinstance(x.get('text'), str) and x.get('text') and isinstance(x.get('answer_start'), int)]
    return []


def saetze_mit_positionen(text):
    # Heuristik: trennt nach Satzzeichen + Leerraum. Ist absichtlich konservativ.
    grenzen = [0]
    for match in re.finditer(r'(?<=[.!?])\s+(?=["„“\'A-ZÄÖÜ0-9])', text):
        grenzen.append(match.end())
    grenzen.append(len(text))
    return [(grenzen[i], grenzen[i+1]) for i in range(len(grenzen)-1)]


def erzeuge_beispiel(row, enc, max_tokens=MAX_TOKENS):
    ident = row.get('id')
    ctx, frage = row.get('context'), row.get('question')
    if not isinstance(ctx, str) or not ctx or not isinstance(frage, str) or not frage:
        raise ValueError(f"Fehlender Kontext/Frage: {ident}")
    alle = antworten_auslesen(row)
    valide = [(t, s) for t, s in alle if 0 <= s <= len(ctx) and ctx[s:s+len(t)] == t]
    if not valide:
        raise ValueError(f"Keine Antwort mit gueltiger Originalposition: {ident}")
    antwort, beginn = valide[0]
    ende = beginn + len(antwort)
    antwort_ids = enc.encode(antwort, allowed_special=set()) + [EOS]
    if len(antwort_ids) >= max_tokens:
        raise ValueError(f"Antwort allein zu lang: {ident}")

    def zusammenbauen(start, stop):
        kontext = ctx[start:stop]
        prompt = PREFIX + kontext + MID + frage + SUFFIX
        prompt_ids = enc.encode(prompt, allowed_special=set())
        return prompt_ids, kontext

    prompt_ids, _ = zusammenbauen(0, len(ctx))
    gekuerzt = len(prompt_ids) + len(antwort_ids) > max_tokens
    satzgrenzen = False
    if gekuerzt:
        saetze = saetze_mit_positionen(ctx)
        idx = next((i for i, (s, e) in enumerate(saetze) if s <= beginn and e >= ende), None)
        if idx is not None:
            lo = hi = idx
            while True:
                moeglichkeiten = []
                if lo > 0:
                    p, _ = zusammenbauen(saetze[lo-1][0], saetze[hi][1])
                    if len(p) + len(antwort_ids) <= max_tokens:
                        moeglichkeiten.append(('links', len(p)))
                if hi < len(saetze)-1:
                    p, _ = zusammenbauen(saetze[lo][0], saetze[hi+1][1])
                    if len(p) + len(antwort_ids) <= max_tokens:
                        moeglichkeiten.append(('rechts', len(p)))
                if not moeglichkeiten:
                    break
                # Bevorzugt die groessere Ausnutzung des verfuegbaren Platzes
                richtung = max(moeglichkeiten, key=lambda x:x[1])[0]
                if richtung == 'links': lo -= 1
                else: hi += 1
            start, stop = saetze[lo][0], saetze[hi][1]
            p, _ = zusammenbauen(start, stop)
            if len(p) + len(antwort_ids) <= max_tokens:
                prompt_ids = p
                satzgrenzen = True
            else:
                start, stop = 0, len(ctx)
        else:
            start, stop = 0, len(ctx)
        if not satzgrenzen:
            # Sichere Fallback-Kuerzung: minimaler Ausschnitt um markierte Antwort.
            start, stop = beginn, ende
            p, _ = zusammenbauen(start, stop)
            if len(p) + len(antwort_ids) > max_tokens:
                raise ValueError(f"Antwort + Frage passen nicht in max_tokens: {ident}")
            # Expandiert um Antwortstelle, ohne die markierte Spanne zu verlieren.
            schritt = 128
            while True:
                neu_start = max(0, start - schritt)
                neu_stop = min(len(ctx), stop + schritt)
                neu_ids, _ = zusammenbauen(neu_start, neu_stop)
                if len(neu_ids) + len(antwort_ids) > max_tokens:
                    if schritt == 1: break
                    schritt = max(1, schritt // 2)
                    continue
                if neu_start == start and neu_stop == stop: break
                start, stop, p = neu_start, neu_stop, neu_ids
                if start == 0 and stop == len(ctx): break
            prompt_ids, _ = zusammenbauen(start, stop)
        if not (start <= beginn and stop >= ende):
            raise AssertionError(f"Antwortposition abgeschnitten: {ident}")
        if ctx[start:stop][beginn-start:ende-start] != antwort:
            raise AssertionError(f"Antworttext nach Kuerzung falsch: {ident}")
    else:
        start, stop = 0, len(ctx)

    ids = prompt_ids + antwort_ids
    if len(ids) > max_tokens:
        raise AssertionError(f"Sequenz zu lang: {ident}")
    labels = [-100]*len(prompt_ids) + antwort_ids
    if not all(x == -100 for x in labels[:len(prompt_ids)]):
        raise AssertionError(ident)
    if enc.decode(prompt_ids) != PREFIX + ctx[start:stop] + MID + frage + SUFFIX:
        raise AssertionError(f"Prompt-Decode falsch: {ident}")
    if enc.decode(antwort_ids[:-1]) != antwort:
        raise AssertionError(f"Antwort-Decode falsch: {ident}")
    return {
        'id': ident, 'input_ids': ids, 'labels': labels,
        'attention_mask': [1]*len(ids), 'prompt_length': len(prompt_ids),
        'gekuerzt': gekuerzt, 'satzgrenzen': satzgrenzen,
        'original_context_chars': len(ctx), 'kept_context_chars': stop-start,
        'antwortvarianten': [t for t, _ in valide]
    }


def batch_erstellen(beispiele):
    if not beispiele: raise ValueError('Batch ist leer')
    laenge = max(len(x['input_ids']) for x in beispiele)
    ergebnis = {'ids': [x['id'] for x in beispiele]}
    for feld, pad in (('input_ids', EOS), ('attention_mask', 0), ('labels', -100)):
        ergebnis[feld] = [x[feld] + [pad]*(laenge - len(x[feld])) for x in beispiele]
    for ids, labels, mask in zip(ergebnis['input_ids'], ergebnis['labels'], ergebnis['attention_mask']):
        assert len(ids) == len(labels) == len(mask) == laenge
        assert all(m == 0 and l == -100 for m, l in zip(mask, labels) if m == 0)
    return ergebnis


def durchlauf(zip_datei, out, max_tokens=1024, batch_size=8):
    import tiktoken
    enc = tiktoken.get_encoding('gpt2')
    out.mkdir(parents=True, exist_ok=True)
    dateien = {
        'train': 'split_data/train.json',
        'train_erweitert': 'ergaenzungsdaten/train_erweitert.json',
        'validation': 'split_data/validation.json',
        'test': 'split_data/test.json',
    }
    bericht = {'tokenizer': 'gpt2 (tiktoken)', 'vocab_size': enc.n_vocab,
               'max_tokens': max_tokens, 'eos_padding_id': EOS, 'batch_size': batch_size,
               'splits': {}, 'hinweis': 'train und train_erweitert sind Alternativen, NICHT zusammenfuegen'}
    for name, pfad in dateien.items():
        rows = lese_json(zip_datei, pfad)
        if len({r.get('id') for r in rows}) != len(rows):
            raise ValueError(f'Doppelte IDs in {name}')
        stats = {'anzahl': len(rows), 'gekuerzt': 0, 'satzgrenzen': 0, 'fehler': [], 'batches': 0,
                 'laengste_sequenz': 0}
        ziel = out / (name + '_tokenisiert.jsonl')
        with open(ziel, 'w', encoding='utf-8') as fp:
            batch = []
            for i, row in enumerate(rows):
                try:
                    ex = erzeuge_beispiel(row, enc, max_tokens)
                except Exception as e:
                    stats['fehler'].append({'index': i, 'id': row.get('id'), 'fehler': str(e)})
                    continue
                stats['gekuerzt'] += bool(ex['gekuerzt'])
                stats['satzgrenzen'] += bool(ex['satzgrenzen'])
                stats['laengste_sequenz'] = max(stats['laengste_sequenz'], len(ex['input_ids']))
                fp.write(json.dumps(ex, ensure_ascii=False) + '\n')
                batch.append(ex)
                if len(batch) == batch_size:
                    batch_erstellen(batch)
                    stats['batches'] += 1
                    batch = []
            if batch:
                batch_erstellen(batch)
                stats['batches'] += 1
        bericht['splits'][name] = stats
        print(f"{name}: {len(rows)} Beispiele | gekuerzt {stats['gekuerzt']} | "
              f"Satzgrenzen {stats['satzgrenzen']} | Fehler {len(stats['fehler'])} | Batches {stats['batches']}")
    mit_id = {name: {x['id'] for x in lese_json(zip_datei, p)} for name,p in dateien.items()}
    bericht['ueberschneidungen'] = {
        'train_validation':len(mit_id['train'] & mit_id['validation']),
        'train_test':len(mit_id['train'] & mit_id['test']),
        'train_erweitert_validation':len(mit_id['train_erweitert'] & mit_id['validation']),
        'train_erweitert_test':len(mit_id['train_erweitert'] & mit_id['test']),
        'validation_test':len(mit_id['validation'] & mit_id['test']),
    }
    (out / 'pruefbericht.json').write_text(json.dumps(bericht, ensure_ascii=False, indent=2), encoding='utf-8')
    if any(v['fehler'] for v in bericht['splits'].values()) or any(bericht['ueberschneidungen'].values()):
        raise RuntimeError('Pruefung NICHT bestanden, siehe pruefbericht.json')
    print('ALLE PRUEFUNGEN BESTANDEN')


def main():
    p = argparse.ArgumentParser(description='Aktualisierte QA-Daten erneut fuer GPT-2 124M tokenisieren')
    p.add_argument('zip_datei', type=Path, help='Aktualisierte ZIP-Datei aus Thema 2')
    p.add_argument('--ausgabe', type=Path, default=Path('tokenisierte_daten'))
    p.add_argument('--max-tokens', type=int, default=1024)
    p.add_argument('--batch-size', type=int, default=8)
    args = p.parse_args()
    durchlauf(args.zip_datei, args.ausgabe, args.max_tokens, args.batch_size)

if __name__ == '__main__': main()
