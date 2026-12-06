## Porównanie rekurencyjnych sieci impulsowych z konwencjonalnymi sieciami neuronowymi w zadaniu odszumiania mowy dla różnych typów szumu i wartości SNR

Repozytorium gromadzi kod źródłowy eksperymentów wykonanych w ramach pracy inżynierskiej, uzyskane wyniki, wykorzystaną konfigurację, źródła danych oraz informacje o ustawieniach środowiska wykonawczego.

W ramach pracy przeprowadzono porównanie sieci impulsowych (SNN) z klasycznymi (ANN) oraz punktami odniesienia (NOISY, filtr Wienera, BSRNN) na zbiorze VoiceBank-DEMAND.

## Kod źródłowy

Kod źródłowy eksperymentów znajduje się w pliku [`experiment_frozen.ipynb`](experiment_frozen.ipynb). Notebook jest podzielony na sekcje:

| Sekcja                   | Zawartość                                                                                                                 |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------- |
| **Wstępny setup**        | importy, podpięcie dysku Google, katalogi (`DATA_DIR`, `RESULTS_DIR`, `MODEL_DIR`, `FIGURES_DIR`), ziarno `SEED`, helpery |
| **Ładowanie danych**     | klasa `Dataset`, podział train/val, wczytanie WAV i preprocessing (STFT, IRM, normalizacja)                               |
| **Eksploracja danych**   | rozkład mówców, typów szumu, SNR oraz heatmapa typ szumu-SNR                                                              |
| **Definicje podejść**    | bazowa klasa `Pipeline` oraz implementacje NOISY, WIENER, ANN, SNN, BSRNN                                                 |
| **Eksperymenty**         | instancje modeli, parametry treningu, pętla uczenia, ewaluacja testowa i zapis do JSON/CSV                                |
| **Wizualizacja wyników** | tabele/wykresy z gotowych `*_results.json` (metryki, heatmapy, RTF, aktywność impulsowa, bootstrap, spektrogramy)         |

### Trening i ewaluacja

Należy uruchomić kolejno sekcje od **Wstępny setup** do **Eksperymenty**.

Trening i ewaluacja są zabezpieczone flagą `RESULTS_PRESENT`: jeśli w `RESULTS_DIR` istnieje już `{pipeline}_results.json`, dana pętla pomija ten model i nie nadpisuje wyników. Aby wymusić ponowny trening/ewaluację, należy usunąć lub przenieść plik z wynikami.

### Wizualizacja danych

Przy gotowych wynikach w `results_final/results/` nie trzeba powtarzać treningu; wystarczy uruchomić kolejno sekcje **Wstępny setup** oraz **Wizualizacja wyników**.

**Uwaga:** Wizualizacja spektrogramów wymaga dodatkowo sekcji **Definicje podejść** oraz komórki **Instancje podejść**, ponieważ odtwarzają sygnał na wyjściu modeli.

## Zależności

Lista pakietów znajduje się w pliku [`requirements.txt`](requirements.txt).

Środowisko jest przeznaczone do dalszego uruchamiania/ponownej generacji wykresów i nie stanowi dokładnej rekonstrukcji środowiska wykorzystanego w pierwotnym treningu.

Instalacja:

```bash
python -m pip install -r requirements.txt
```

## Zbiór danych

**Źródło:** depozyt Edinburgh DataShare (DOI [10.7488/ds/2117](https://doi.org/10.7488/ds/2117)).
Notebook z kodem źródłowym rozpakowuje wskazany `voicebank-demand.zip` z Dysku Google do `/content/voicebank-demand`.

## Wyniki: `results_final/`

Notebook zapisuje artefakty do `OUTPUT_DIR` (domyślnie `results_final`). Struktura katalogu jest następująca:

```
results_final/
├── results/          # JSON/CSV ewaluacji, konfiguracje, checkpointy
│   └── models/       # punkty kontrolne ANN/SNN (*.pt)
└── figures/          # wykresy PDF (+ JSON metryk spektrogramów)
```

### `results_final/results/`

- `*_results.json` - pełna ewaluacja testowa (overall, SNR, typ szumu, SNR-typ szumu, efficiency, per-sample) dla podejść: `noisy`, `wiener`, `ann_small_seed123`, `ann_large_seed123`, `snn_steps_5_seed123`, `snn_steps_10_seed123`, `bsrnn`
- `*_per_sample.csv` - metryki per nagranie
- `*_experiment_config.json` - konfiguracja preprocessingu / modelu / treningu (ANN, SNN)
- `paired_comparisons.json`, `paired_ann_small_vs_snn.json` - porównania sparowane z bootstrapowym PU

### `results_final/figures/`

Wykresy generowane przez notebook (m.in.):

- rozkład danych: `noise_type_SNR_heatmap.pdf`
- krzywe uczenia: `loss_curves.pdf`
- metryki: `metrics_by_snr.pdf`, `metrics_by_noise_type.pdf`, `rtf_by_pipeline.pdf`
- heatmapy SNR-typ szumu (per pipeline oraz zbiorcze PESQ/STOI, delty, różnice modeli)
- porównania sparowane: `paired_comparisons.pdf`
- aktywność impulsowa SNN: `snn_spike_metrics_comparison.pdf`, `spike_*_by_{snr,noise_type}.pdf`
- spektrogramy: `spectrogram_hard_p257_175.pdf`, `spectrogram_competitive_p257_344.pdf` (+ `spectrogram_metrics_*.json`)

## Punkty kontrolne (checkpointy)

### ANN / SNN (trenowane w tej pracy)

Katalog `results_final/results/models/` gromadzi dla każdego modelu (`ann_small_seed123`, `ann_large_seed123`, `snn_steps_5_seed123`, `snn_steps_10_seed123`):

| Plik              | Znaczenie                                              |
| ----------------- | ------------------------------------------------------ |
| `*_last.pt`       | stan po ostatniej epoce (wznowienie treningu)          |
| `*_best.pt`       | najlepszy `val_loss` w trakcie uczenia                 |
| `*_final.pt`      | artefakt końcowy (wagi z best po zatrzymaniu treningu) |
| `*_…_config.json` | konfiguracja / metadane obok `.pt`                     |

Ścieżka w notebooku: `MODEL_DIR` (domyślnie `results_final/results/models`).

### BSRNN (zewnętrzny punkt odniesienia)

- **Repozytorium:** nieoficjalna implementacja [sungwon23/BSRNN](https://github.com/sungwon23/BSRNN) (`https://github.com/sungwon23/BSRNN.git`)
- **Commit:** `5731ef92fb47a9e20a2a82684fec58b51dd369ee` (notebook wymusza `git checkout` tej rewizji)
- **Plik wag:** `saved_model/checkpoint` z tego repozytorium (model wcześniej wytrenowany na VoiceBank-DEMAND)
- Ścieżka wskazana w notebooku to kopia tego pliku

Konfiguracja użyta przy ewaluacji: `num_channel=64`, `num_layer=5`, STFT `n_fft=512`, hop `128`.
