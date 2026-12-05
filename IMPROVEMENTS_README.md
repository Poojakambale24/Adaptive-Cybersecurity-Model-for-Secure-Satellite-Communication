# Improvements: Parallel Isolation Forest Search

**Contributor:** Sumeet

This adds my contribution to the project: a reproducible Google Colab run of the pipeline and an improved, parallel Isolation Forest detector. The original scripts in this repository are unchanged.

## My contribution

1. **Rebuilt the pipeline on Google Colab.** Ran the project end to end on Colab with the ESA Mission 1 data, added the missing attack builder (`09B`), and fixed its rounded timestamp records so the attack audit (`09B1`) passes with 0 errors.
2. **Made preprocessing faster.** `04_fast_3channels.py` processes only the 3 channels the project uses.
3. **Cut Isolation Forest false alarms from 42.1% to 15.6%.** `10A2c_parallel_if_search.py` searches 36 settings and finds a much better detector, better than the earlier reported 18.2%.
4. **Added parallel training.** The search trains settings at the same time on all CPU cores with `joblib`, measures the speedup against a serial run, and checks both give identical results.

## Results (validation data, at 80% recall)

| Version | False alarm rate | ROC-AUC |
|---|---|---|
| 10A2 baseline | 42.1% | 0.73 |
| 10A2b tuned | 26.6% | 0.83 |
| **10A2c parallel search (mine)** | **15.6%** | **0.87** |

**Best setting:** 500 trees, all 18,947 training samples, 50% of features, using raw values plus 5 simple statistics per channel.

**Why it improved:** the extra statistics summarise each window's behaviour, and training on all samples instead of a small subset gives the forest a fuller picture of normal data.

**Parallel run (Google Colab, 2 CPUs):** 1.11x speedup, efficiency 0.55, identical results to the serial run. The speedup is small because free Colab provides only 2 CPUs; more cores should give a larger speedup.

## Files

| File | What it contains |
|---|---|
| `10A2c_parallel_if_search.py` | Tries 36 Isolation Forest settings in parallel, picks the one with the lowest false alarm rate at 80% recall, and times serial vs parallel training. |
| `09B_generate_improved_attacks.py` | Builds the telemetry manipulation and replay attack datasets. Was missing from the repository. |
| `04_fast_3channels.py` | Faster version of script 04 that processes only the 3 project channels. |
| `parallel_tuning/best_configuration.json` | The winning setting and its scores. |
| `parallel_tuning/search_results.csv` | All 36 settings tried, best first: features, trees, samples, max_features, recall, false alarm rate, ROC-AUC, training time. |
| `parallel_tuning/parallel_benchmark.csv` | Serial vs parallel timing: settings timed, cores, both times, speedup, efficiency, and whether results matched. |

Large files (datasets, trained models, raw data) are not included because of GitHub size limits.

## How to run

In Google Colab, with the `satcom` folder in Google Drive and scripts 01 to 10A2b already run:

```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/satcom
!python 10A2c_parallel_if_search.py
```

## Next steps

- Measure the parallel speedup on a machine with more CPU cores.
- Improve the adaptive threshold and precision.
- Run the DTAAD and PatchAD models once their missing scripts are available.
