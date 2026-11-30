# MF-MOS Movable Erweiterung für Siamese MOS

Die neue Config erweitert die CA-Baseline aus Run 9196 um den eigenen Current-Range-/Movable-Zweig von MF-MOS und dessen fünf MGA-Verbindungen. Der MOS-Ausgang bleibt binär. Die Erweiterung wird mit `mos_auxiliary.enabled` vollständig ein- oder ausgeschaltet. Der bisherige kleine Movable-Head und das Semantic Bottleneck Gate sind damit nicht gleichzeitig aktivierbar.

## Modell und Gradienten

Der gemeinsame Siamese-Encoder, Offset 8, CA am Bottleneck und Gamma-Start 0,001 bleiben erhalten. Der neue semantische Zweig verarbeitet ausschließlich Current. Er verwendet die ursprünglichen drei Context-Blöcke, MetaKernel, vier Range-Encoderblöcke, drei Decoderblöcke und den Movable-Klassifikator. Die Eingabe wird dafür aus unserer normalisierten Reihenfolge XYZRI in die Autorenreihenfolge RXYZI umgeordnet.

Die originalen MGA-Operationen führen ausschließlich den Current-Pfad nach dem Context-Block und nach jeder der vier Pooling-Stufen. Die History erhält keine direkte MGA-Modulation. Beide Frame-Typen durchlaufen weiterhin dieselben Siamese-Encodergewichte und ihre gemeinsamen lokalen BatchNorm-Statistiken. Die MOS-Skips werden wie im Autorencode vor der jeweiligen Pooling-/nachfolgenden MGA-Stelle abgegriffen.

| MGA-Stelle | Kanäle | Auflösung bei 64×2048 |
|---|---:|---|
| Context | 32 | 64×2048 |
| Nach Pooling 1 | 64 | 32×512 |
| Nach Pooling 2 | 128 | 16×128 |
| Nach Pooling 3 | 256 | 8×32 |
| Nach Pooling 4 | 256 | 4×8 |

Danach vergleicht die bestehende CA Current und History; der MOS-Decoder nutzt das fusionierte Bottleneck und die Current-Skips. Der MOS-Loss trainiert über MGA auch den semantischen Encoder. Der Movable-Loss trainiert dessen Encoder und Decoder, hat aber keinen direkten Gradientenpfad in den getrennten Siamese-Encoder oder die CA.

Die Erweiterung übernimmt die verwendeten Autorenbausteine und deren Formeln. Das Gesamtmodell ist ein Hybrid: Der MF-MOS-Residualzweig wird nicht übernommen; an seiner Stelle steht unser Siamese-Verarbeitungspfad. Auch die Trainingsauswahl und die abgeschaltete Augmentation bleiben wie in der eigenen Baseline. Dies ist kein vollständiger Nachbau des ursprünglichen MF-MOS-Trainings.

Parameter: insgesamt **11.493.578**, davon 4.369.795 im neuen semantischen Zweig und 154.053 in MGA. Ohne Erweiterung bleiben die 6.969.730 Parameter der Baseline erhalten. Die Initialisierung zusätzlicher Module verwendet einen separaten RNG-Strom, damit gemeinsame Ausgangsgewichte und nachfolgende Zufallsziehungen unverändert bleiben.

## Targets und Loss

| Aufgabe | Zielwerte | Ausgabekanäle |
|---|---|---:|
| MOS | −1 Ignore, 0 Static, 1 Moving | 2 |
| Movable | 0 Ignore, 1 Unmovable, 2 Movable | 3 |

Die vorhandene gemeinsame Projektion/Augmentation beider Targets bleibt erhalten. Erst am öffentlichen Dataset-Ausgang wird das Movable-Ziel auf die Autoren-IDs verschoben. Testsequenzen brauchen keine Labels. Movable-Ziele sind ausschließlich Supervision und werden nicht als Eingabe verwendet.

`L_total = L_MOS + L_Movable`. Der bisherige MOS-Loss bleibt unverändert. Für Movable werden originales Softmax, Clamp bei 1e-8, Logarithmus, gewichteter Double-NLL mit anschließendem Float-Cast und der originale Lovász-Loss mit Ignore 0 verwendet. Die Klassenwichte werden wie im Autorentrainer durch Float32-Akkumulation der gepinnten Klassenhäufigkeiten und `1/(content+0.001)` berechnet:

```text
Ignore:     0
Unmovable:  1.0704706907272339
Movable:   20.556482315063477
```

Der Movable-Loss wird bei DDP je GPU lokal reduziert und anschließend durch den normalen DDP-Gradientenmittelwert kombiniert, wie im Autorenpfad. Die vorhandene globale CE-Korrektur des MOS-Tasks bleibt davon getrennt. Zwei Randfälle sind abgesichert: vollständig ignorierte Movable-Batches liefern eine graphverbundene Null; bei genau einem gültigen Pixel wird der Squeeze-Randfall der originalen Lovász-Implementierung vermieden.

Die Movable-IoU folgt der Autorenregel, welche Ignore-Zeile und -Spalte aus der Confusion-Matrix entfernt. Damit Vorhersagen der Ignore-Klasse auf gültigen Zielen sichtbar bleiben, werden zusätzlich `movable_ignored_predictions_on_labeled_pixels` und `movable_labeled_pixels` protokolliert. Die MOS-Metriken und Checkpoint-Auswahl bleiben unverändert. Es gibt keinen Movable-Postfilter auf der MOS-Ausgabe.

## BatchNorm und Inferenz

Die tatsächlich ausgeführte MF-MOS-Referenz verwendet GPU-lokale Batchstatistiken: Ihre alte `SynchronizedBatchNorm`-Klasse aktiviert den Sync-Pfad nur über DataParallel-Callbacks, die der verwendete DDP-Aufbau nicht ausführt. Die neue Erweiterung verwendet entsprechend lokale BatchNorm; das vorhandene DDP- und Pufferverhalten unserer Trainingspipeline bleibt bestehen. Echte SyncBatchNorm wird nicht eingeführt.

Wie im Original werden auch bei der Inferenz der semantische Encoder und der vollständige Movable-Decoder berechnet. `return_aux=False` gibt nur MOS zurück; `return_aux=True` zusätzlich die drei rohen Movable-Logits. MGA bleibt in beiden Fällen aktiv. Die vorhandenen History-Maskierungs-, Kopier-, Shuffle- und Bypass-Diagnosen bleiben nutzbar.

## Config und Schalter

Neue Config: `src/configs/mos_semanticKitti_temporal_e2e_mfmos_movable.yaml`.

```yaml
mos_auxiliary:
  enabled: true
  implementation: mfmos
  task: movable
  loss_weight: 1.0
  inference:
    use_auxiliary_output: false
```

`enabled: false` entfernt Zusatzmodule, Movable-Targets und Zusatzloss vollständig. Alte Checkpoints bleiben in diesem Modus strikt ladbar. Die bisherigen Auxiliary-Implementierungen behalten ihre Voreinstellungen, wenn `implementation` fehlt. Die neue Variante verlangt `mfmos_motion`, XYZRI mit Paper-Normalisierung, LMNet-Projektion, Dropout 0,2, CA ohne Skip2 sowie Training von Grund auf ohne AMP. Alte Gates oder ein anderer Auxiliary-Task werden bei gleichzeitig aktivem MF-MOS-Modus abgewiesen.

Das Training verwendet 100 Epochen, Batch 8 je GPU, effektiven Batch 16 auf zwei GPUs, SGD 0,01 mit Momentum 0,9 und Weight Decay 0,0001 sowie den bisherigen Warmup-/Decay-Verlauf. Datenversorgung und Workerzahl bleiben zunächst wie in der Baseline. Es werden keine Residualdateien benötigt.

## Start auf P2

```bash
cd /home_cu/s210891/LiDARSensorForecaster
bash submit_train_mfmos_movable_p2.sh
```

Der Wrapper fordert zwei **A100 mit 80 GB** auf P2 an, 24 CPUs, 128 GB RAM und maximal drei Tage. Es gibt keinen automatischen Rückfall auf 40-GB-GPUs. Das vorhandene eigene v2-Image wird auf lokalen Job-Speicher kopiert und gegen seinen SHA256 geprüft. Code, Third-Party-Quellen und Config werden pro Job im Logverzeichnis eingefroren.

Vor dem eigentlichen Training läuft in einem unabhängigen Prozess ein synthetischer Forward/Backward mit voller Auflösung auf beiden GPUs. Er verändert die Initialisierung des anschließenden Trainings nicht. Ein Fehler stoppt den Job vor dem Training. Die tatsächliche GPU-Ausführung und der Speicherbedarf des regulären Batches werden erst in der GPU-Allokation geprüft.

Nur die Einreichung anzeigen:

```bash
SUBMIT_DRY_RUN=1 bash submit_train_mfmos_movable_p2.sh
```

Optional ein kurzer GPU-Integrationstest mit echten Daten, einer Epoche und je zwei Train-/Val-Batches:

```bash
bash submit_train_mfmos_movable_p2.sh --smoke
```

## Logs und Checkpoints

Lokal gemountete Trainingsausgaben:

```text
/home/koehlbrandt/hpc/logs/mos/
  MOS_siamese_ca_mfmos_movable_job-JOBID/
    source/
    launcher.slurm
    MOS_siamese_ca_mfmos_movable_100ep_TIMESTAMP/
      config.yaml
      config_source.yaml
      csv/epochs.csv
      tensorboard/
      checkpoints/
```

Auf dem HPC entspricht das `/home_cu/s210891/logs/mos/...`. Slurm-Ausgaben liegen lokal unter `/home/koehlbrandt/hpc/logs/slurm/siamese-mfmos-movable-JOBID.out` und `.err`, auf dem HPC entsprechend unter `/home_cu/s210891/logs/slurm/`.

## Prüfung und Quellen

Die Tests in `tests/test_mfmos_movable.py` prüfen den übernommenen semantischen Zweig und die fünf MGA-Operationen gegen den gepinnten Autorenaufbau, einschließlich Ausgaben und Gradienten bei gleichen Gewichten. Weitere Prüfungen betreffen Loss und Klassenwichte, ausgeschaltete Architektur/Initialisierung, Target-Mapping, Gradientenverbindungen, Inferenz, Checkpoint-Laden und Zwei-Prozess-DDP mit Akkumulation, leeren lokalen Auxiliary-Targets und unterschiedlich großen Val-Teilmengen. Der Prüfstand wird in `experiments/history_usage/mfmos_movable_verification_20261123.json` festgehalten.

Die ursprünglichen Quellen stammen aus MF-MOS, Commit `0c702445a39b978efc107cf7d0a2a33246f857ba`, und stimmen mit dem verwendeten Referenzlauf 10578 überein. Unveränderte Snapshots von BaseBlocks, Lovász, Modellreferenz und Label-YAML sowie Lizenz und Herkunft liegen unter `third_party/mfmos/`. Der MetaKernel-Wrapper passt ausschließlich die nicht trainierbaren Formattribute an die tatsächliche Batch-/Bildgröße an.

Lokale Testumgebung: PyTorch 2.14.1 CPU. HPC-Training: vorhandenes v2-Image mit PyTorch 2.5.1+cu121. Es wurde kein Trainingsjob eingereicht.
