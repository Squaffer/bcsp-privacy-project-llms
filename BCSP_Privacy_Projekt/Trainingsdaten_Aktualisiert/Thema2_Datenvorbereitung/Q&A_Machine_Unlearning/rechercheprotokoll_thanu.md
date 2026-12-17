## 7. Vergleich konkreter Datensatzkandidaten

### GermanQuAD
Quelle: https://huggingface.co/datasets/deepset/germanquad
Sprache: Deutsch
Umfang: 13.722 Fragen insgesamt
Format: Frage-Antwort-Paare mit Kontext
Lizenzangabe: CC BY 4.0

Begründung: GermanQuAD ist bereits als erster Kandidat
untersucht worden. Die Trainingsdatei konnte erfolgreich
mit Python eingelesen werden.

### GermanDPR
Quelle: https://huggingface.co/datasets/deepset/germandpr
Sprache: Deutsch
Umfang: 9.275 Trainingspaare und 1.025 Testpaare
Format: Frage-Antwort-Paare mit passenden und schwierigen
negativen Kontexten
Lizenzangabe: CC BY 4.0

Begründung: GermanDPR ist eine Alternative innerhalb
derselben Sprache. Die zusätzliche Kontextstruktur
unterscheidet den Datensatz von GermanQuAD.
Er baut jedoch auf GermanQuAD auf.

### SQuAD v2
Quelle: https://huggingface.co/datasets/rajpurkar/squad_v2
Sprache: Englisch
Umfang: ungefähr 130.000 Trainingsbeispiele
Format: Frage-Antwort-Paare mit Kontext; auch unbeantwortbare
Fragen sind enthalten
Lizenzangabe: CC BY-SA 4.0

Begründung: SQuAD v2 ermöglicht den Vergleich mit einem
größeren englischsprachigen Datensatz. Die andere Sprache
und die Lizenzbedingungen müssen bei der Auswahl
berücksichtigt werden.

### Vorläufiges Ergebnis

GermanQuAD ist wegen der bereits erfolgreichen
technischen Vorprüfung der erste Kandidat.
GermanDPR und SQuAD v2 werden als Alternativen
recherchiert und anhand einheitlicher Kriterien verglichen.
Die endgültige Auswahl ist noch offen und soll mit der
zuständigen zweiten Person abgestimmt werden.

Die Angaben zu Umfang, Format und Lizenz stammen aus
den jeweiligen Datensatzbeschreibungen. Vor einer
endgültigen Nutzung müssen diese Angaben nochmals
anhand der tatsächlich verwendeten Dateien geprüft werden.


## 8. Vergleich verschiedener Datenarten

### 8.1 Frage-Antwort-Paare

**Beschreibung:**  
Diese Datenart enthält Fragen und dazugehörige Antworten. Häufig gibt es zusätzlich einen Kontexttext, aus dem die Antwort hervorgeht.

**Beispiele:** GermanQuAD, GermanDPR und SQuAD v2.

**Vorteile:**
- Fragen und Antworten sind bereits zugeordnet.
- Die Datenstruktur ist übersichtlich und gut mit Python auszuwerten.
- Die Qualität der Antworten kann anhand klarer Kriterien untersucht werden.
- Die Daten eignen sich für Systeme, die Fragen zu Texten beantworten.

**Nachteile:**
- Der Datensatz ist auf eine bestimmte Aufgabenstellung ausgerichtet.
- Die Fragen und Antworten decken nicht automatisch alle relevanten Themen ab.
- Für andere Aufgabenstellungen können zusätzliche Daten oder Anpassungen nötig sein.

### 8.2 Fließtexte

**Beschreibung:**  
Fließtexte sind zusammenhängende Texte oder Dokumente ohne zwingend vorgegebene Fragen und Antworten.

**Beispiele:** Wikipedia-Artikel, Nachrichtentexte oder Textsammlungen wie WikiText-103.

**Vorteile:**
- Die Texte enthalten zusammenhängende Informationen.
- Viele Themen und unterschiedliche Formulierungen können untersucht werden.
- Die Daten können für verschiedene sprachbasierte Aufgaben genutzt werden.

**Nachteile:**
- Relevante Informationen müssen zunächst gefunden werden.
- Fragen und Antworten liegen nicht unbedingt fertig vor.
- Die Aufbereitung und Qualitätskontrolle können mehr Zeit benötigen.

### 8.3 Strukturierte Daten

**Beschreibung:**  
Strukturierte Daten liegen in festgelegten Feldern vor, beispielsweise als Tabelle mit Zeilen und Spalten.

**Beispiele:** CSV- oder Parquet-Tabellen sowie statistische Datensätze.

**Vorteile:**
- Die Struktur und die einzelnen Felder sind klar definiert.
- Anzahl, Verteilung und fehlende Werte lassen sich leicht analysieren.
- Die Daten können effizient gefiltert und miteinander verglichen werden.

**Nachteile:**
- Die Daten sind nicht automatisch für sprachbasierte Frage-Antwort-Aufgaben geeignet.
- Die Bedeutung der einzelnen Spalten muss verstanden werden.
- Bei personenbezogenen Daten müssen Herkunft, Zweck und Datenschutz besonders sorgfältig geprüft werden.

### 8.4 Vorläufige Bewertung für unser Projekt

Für unser Projekt erscheinen Frage-Antwort-Paare zunächst am geeignetsten. Unsere bisherige Recherche zeigt, dass GermanQuAD und die untersuchten Alternativen Fragen, Antworten und teilweise Kontexttexte bereits strukturiert enthalten.

Dadurch kann der ausgewählte Datensatz relativ einfach untersucht und hinsichtlich seines Umfangs, seiner Sprache, seiner Struktur und seiner Qualität verglichen werden.

Fließtexte sind ebenfalls eine mögliche Datenquelle, erfordern jedoch voraussichtlich mehr Aufbereitung, wenn das Projekt mit Frage-Antwort-Beispielen arbeiten soll. Strukturierte Tabellen sind gut analysierbar, passen aber weniger direkt zum bisherigen Frage-Antwort-Ansatz.

Diese Bewertung ist vorläufig. Die endgültige Entscheidung soll anhand der konkreten Datensätze und gemeinsam mit der zuständigen zweiten Person getroffen werden.