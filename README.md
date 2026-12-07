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

### Scenariusze uruchomienia

Katalog `results_final` to archiwum wyników pracy; nowe eksperymenty należy zapisywać w osobnym `OUTPUT_DIR`. Wyróżnia się trzy scenariusze uruchomienia kodu źródłowego:

1. **Ponowne generowanie wykresów z istniejących danych**

   Należy uruchomić sekcje **Wstępny setup** oraz **Wizualizacja wyników**. Wystarczą pliki `*_results.json` / CSV w `results_final/results/`. Generowanie spektrogramów jest wyjątkiem i wymaga ponownej inferencji, dostępu do nagrań WAV oraz wag wszystkich prezentowanych modeli (sekcja **Definicje podejść** i komórka **Instancje podejść** w sekcji **Eksperymenty**).

2. **Ponowna ewaluacja z użyciem istniejących wag**

   Należy usunąć lub przenieść wybrany `{pipeline}_results.json` (ewentualnie powiązany `*_per_sample.csv`), pozostawiając checkpointy w `results_final/results/models/`, a następnie uruchomić sekcje od **Wstępny setup** do **Eksperymenty**. Dla `noisy` i `wiener` checkpointy ANN/SNN nie są wymagane; dla `bsrnn` potrzebny jest plik wag BSRNN (`BSRNN/saved_model/checkpoint` lub `BSRNN_CHECKPOINT_PATH`).

3. **Ponowny trening od początku**

   Należy usunąć lub przenieść zarówno `{pipeline}_results.json`, jak i odpowiadające checkpointy (`*_last.pt`, `*_best.pt`, `*_final.pt` oraz powiązane `*_config.json`) w `MODEL_DIR`. Samo usunięcie `*_results.json` nie wymusza treningu od zera - notebook może wczytać istniejący checkpoint i wznowić uczenie.

Zabezpieczenie `RESULTS_PRESENT`: jeśli w `RESULTS_DIR` istnieje `{pipeline}_results.json`, pętla treningu/ewaluacji pomija ten model i nie nadpisuje wyników.

### Zależności

Lista pakietów znajduje się w [`requirements.txt`](requirements.txt). Plik nie stanowi dokładnej rekonstrukcji pierwotnego środowiska treningowego. PyTorch (`torch` / `torchaudio`) należy zainstalować osobno zgodnie z OS i dostępnością CUDA ([pytorch.org](https://pytorch.org/get-started/locally/)).

```bash
python -m pip install -r requirements.txt
# następnie należy zainstalować torch / torchaudio wg platformy
```

## Zbiór danych

**Źródło:** depozyt Edinburgh DataShare (DOI [10.7488/ds/2117](https://doi.org/10.7488/ds/2117)).

Oczekiwana struktura katalogu podanego ścieżką `DATA_DIR` (domyślnie `voicebank-demand/`):

```
voicebank-demand/
├── train/
│   ├── clean/
│   └── noisy/
├── test/
│   ├── clean/
│   └── noisy/
└── logs/
    ├── train.txt
    └── test.txt
```

### Podział mówców

Oficjalny zbiór jest podzielony na podzbiory treningowy i testowy. Dodatkowo z oficjalnego `train` wydzielono podzbiór walidacyjny według komórki **Wydzielenie zbioru walidacyjnego** w sekcji **Ładowanie danych** (`GroupShuffleSplit`, `val_ratio=0.2`, `random_state=123`, grupowanie po mówcy).

Dokładne listy identyfikatorów mówców: [`results_final/results/speaker_splits.json`](results_final/results/speaker_splits.json) (22 / 6 / 2 mówców; 9219 / 2353 / 824 nagrań).

## Wyniki: `results_final/`

Notebook zapisuje artefakty do `OUTPUT_DIR` (domyślnie `results_final`). Struktura:

```
results_final/
├── results/          # JSON/CSV ewaluacji, konfiguracje, checkpointy, speaker_splits.json
│   └── models/       # punkty kontrolne ANN/SNN (*.pt)
└── figures/          # wykresy PDF (+ JSON metryk spektrogramów)
```

### `results_final/results/`

- `*_results.json`: pełna ewaluacja testowa (overall, SNR, typ szumu, SNR-typ szumu, efficiency, per-sample) dla: `noisy`, `wiener`, `ann_small_seed123`, `ann_large_seed123`, `snn_steps_5_seed123`, `snn_steps_10_seed123`, `bsrnn`
- `*_per_sample.csv`: metryki per nagranie
- `*_experiment_config.json`: konfiguracja preprocessingu / modelu / treningu (ANN, SNN)
- `speaker_splits.json`: listy mówców train/val/test
- `paired_comparisons.json`, `paired_ann_small_vs_snn.json`: porównania sparowane z bootstrapowym PU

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

- **Repozytorium:** [sungwon23/BSRNN](https://github.com/sungwon23/BSRNN) (`https://github.com/sungwon23/BSRNN.git`)
- **Commit:** `5731ef92fb47a9e20a2a82684fec58b51dd369ee` (notebook wymusza `git checkout` tej rewizji)
- **Domyślny plik wag:** `BSRNN/saved_model/checkpoint` w sklonowanym repozytorium
- **Nadpisanie ścieżki:** zmienna środowiskowa `BSRNN_CHECKPOINT_PATH` albo ustawienie `BSRNN_CHECKPOINT_PATH` w komórce katalogów notebooka

Konfiguracja użyta przy ewaluacji: `num_channel=64`, `num_layer=5`, STFT `n_fft=512`, hop `128`.

## Wersja końcowa

Końcowa wersja materiałów odpowiadająca pracy dyplomowej jest oznaczona tagiem git `thesis-final`:
https://github.com/worthy11/speech-enhancement/tree/thesis-final

## Licencja

Własny kod: [`LICENSE`](LICENSE) (MIT), z zastrzeżeniem licencji danych i zewnętrznych komponentów.
