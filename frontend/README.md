# SpaceOryn frontend v9

A standalone, offline dashboard for the satellite telemetry research project. The dashboard and animated introduction use a deep navy and near-black palette with blue and cyan accents.

## Run on Windows

1. Extract the ZIP completely.
2. Open the `frontend` folder and double-click `index.html`.
3. Alternatively, double-click `start.bat` and open http://127.0.0.1:5500/ in your browser. This option requires Python on PATH.

The home page opens first. Select **Start Dashboard** to open `dashboard.html#overview`. Select the SpaceOryn brand in the dashboard header to return home. The animation can be paused and respects the reduced-motion system preference.

## Intro animation

The locally bundled `assets/intro/satellite-motion.mp4` is the reference video supplied in the request, credited to Outcrowd. Its original interface text is baked into the video and may remain visible during some frames. The intro masks peripheral areas to reduce this. Confirm usage rights before publishing. To replace the video, update this file and `satellite-poster.webp` with your own licensed assets.

No npm installation, model training, GPU or internet connection is required for the dashboard. Keep the folder structure intact.

## Pages

- Overview explains the dataset, baseline, model architecture, decision flow and detection timing.
- Telemetry Replay plays three selected saved Phase 16B windows with aligned Phase 16G decisions. Choose a channel and detector, then move the slider or play. Values are standardized, and each point is the last reading of a 20-reading window. The shaded region starts at the first window end at or after the annotated onset. The selected examples are illustrative, not a random sample.
- Alerts displays integrated classification metrics, a table of three saved alert examples and selectable confusion matrices. Inspect opens the corresponding saved replay window. Confidence is uncalibrated. Pattern labels are not definitive cyberattack attribution.
- Model Comparison includes an interactive metric comparison and shows Phase 16B independent results, Phase 16D shift diagnosis, Phase 16F retrospective follow-up and the original historical Isolation Forest figures.
- Latency & Compute shows event delay and coverage. Phase 17A benchmark results are pending in the materials supplied. PARAM Rudra execution is on hold.

## Evidence and limitations

- `data/source-csv/` contains the primary detector, retrospective comparison, integrated and standalone metrics used in the dashboard.
- `data/source-csv/matrices/` contains eight original Phase 16G integrated confusion CSVs. The matrix selector separates original and retrospective policies. Cell percentages use the actual-class row total. Uncertain is an abstention output.
- `data/research-data.js` contains those metrics and three compact saved trace extracts. Extracts were aligned by kind, event, partition, timestamps and offset across the Phase 16B manifest, scores and Phase 16G outputs. Input and manifest SHA-256 hashes matched the Phase 16B summary.
- `assets/results/` contains the supplied Phase 18A figures. They retain their original colors and labels.
- `assets/isolation-forest/` contains the eight historical PNGs from the project GitHub repository, `Isolation_Forest_Graphs`.
- `assets/dataset/` contains Phase 9B1 controlled-attack examples. These are development examples, separate from the Phase 16B playback.
- The Phase 16F results reuse the previously examined held-out split. They require a fresh independent test for confirmation. Normal candidates are not certified clean. Event recall and window F1 use different units of analysis.
- No live satellite connection, new inference, retraining or HPC benchmark is performed by this frontend.

## Sources

- Project code and historical IF graphs: https://github.com/Poojakambale24/Adaptive-Cybersecurity-Model-for-Secure-Satellite-Communication
- Supplied results: https://drive.google.com/drive/folders/181n4KpM9OaKDHRt6QMZ8oxvgzCO9-7AJ
- Phase 18A figures: https://drive.google.com/drive/folders/18UPwThe7e7txVwU4_gGCmj7gUHuuYCPP
- Phase 16B run: https://drive.google.com/drive/folders/1miMrbEwwRuOSlzf-HwL0xPCZrxnvtVgd
- Phase 16F run: https://drive.google.com/drive/folders/1iYeelRLopdkUEEkWXTJpfdwkirzJ88R8
- Phase 16G run: https://drive.google.com/drive/folders/18siDb-g4ODR83vAI9i5N3M9JvuEtf69v

DTAAD and PatchAD are independently implemented inspired variants. The primary PatchAD detector uses a hybrid score. Detection delay medians cover detected events only. The 58,162 manifest records and 48,854 rolling test windows describe different stages.

## Accessibility and layout

Replay controls retain keyboard focus during playback and seeking. Charts resize with the viewport. Tables can scroll horizontally on narrow screens. The overview keeps the navy theme and stacks flow diagrams on small screens.

## Theme

The dashboard palette is defined in `theme.css` and the home palette in `home.css`. Original research image files retain their source colors.
