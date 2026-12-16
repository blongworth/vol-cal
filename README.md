# vol-cal

Gravimetric calibration of 125 mL glass-stoppered Winkler oxygen flasks.

- **Method:** NIST SOP 14 (NISTIR 7383-2019), "to contain", Option A, with buoyancy from NIST SOP 2 (CIPM-2007 air density) and Tanaka (2001) water density. Volumes are reported at 20 °C.
- **QC spec:** DOE SOP 13 (Dickson et al. 2007), the method GO-SHIP (Langdon 2010) cites, claims a reproducibility better than 0.01 % (1 RSD). A flask is flagged if its replicate range exceeds the 95 % critical range for n fills at that SD (2.77 × 0.01 % of V for n = 2, 3.86 × for n = 5; 0.039 mL for two fills of a 140 mL flask), if U (k=2) > 2 × 0.01 % of V (0.028 mL at 140 mL), or if it fails the F-test. Langdon's ±0.003 mL (0.002 %) is five times tighter than SOP 13 and has no stated basis; `--max-range`/`--max-u` set absolute limits in mL instead.

```
V_20 = (m_full − m_empty) · k_bal · (1 − ρ_a/ρ_s) / (ρ_w − ρ_a) · [1 − α (t_w − 20)]
```

The derivation, the size of each correction, the uncertainty budget and the replicate statistics are explained in `notebooks/calibration_explained.py` (marimo).

## Setup

```sh
uv sync                    # add --extra balance for the Mettler serial capture
uv run pytest
```

## Lab procedure (per replicate)

1. **Prepare the water the day before.** Type I (nanopure, 18.2 MΩ·cm) water is pure enough, but don't fill flasks straight from the dispenser:
   - It is usually not at room temperature; the pump and UV lamp tend to warm it.
   - It is often supersaturated with air, so bubbles form on the walls and under the stopper. One 1 µL bubble is 0.001 mL, a third of the ±0.003 mL target.
   - Water colder than the room is the worse direction: it expands after stoppering and can push water out past the stopper, and dew can form on the outside.

   Fill a clean glass or HDPE carboy, loosely cover it, and leave it in the balance room overnight. Before starting, check the water is within 0.5 °C of the air.
2. Clean and dry each flask **with its own stopper**, and let the flasks reach room temperature in the balance room.
3. Weigh the empty, dry flask with its stopper in place → `m_empty_g`.
4. Fill from the carboy with a siphon or tube to the bottom of the flask; don't pour, which whips air back in. Measure the water temperature **at the moment you seat the stopper**, in the flask or the carboy (calibrated probe, 0.01 °C) → `t_water_c`. Seating the stopper fixes the mass of water, so this is the temperature its density is calculated at, and it is also used as the glass temperature. Later warming or cooling doesn't matter.
5. Seat the stopper with no bubbles, wipe the outside dry, and weigh → `m_full_g`.
6. Record the air temperature, barometric pressure (hPa) and RH **at the balance, when you weigh** (they set the air buoyancy). If the empty and full weighings are on different days, record the conditions at the full weighing. A change in air density between the two weighings shifts V₂₀ by less than 0.001 mL.
7. Do **≥ 2 (preferably 3) replicates per flask in different sessions (days)**, one fill per flask per day. Mix the flasks so that every session shares flasks with other sessions. The flask does not need re-drying between days: weigh it dry once (all replicate rows can share that tare, e.g. `capture --stage empty` for reps 1–3 on day 1), then empty and refill the wet flask on later days. The dry mass holds to about 1 mg between days, but re-weigh it dry at the end as a check.
8. No dedicated check flask is needed. Session-to-session control comes from the flasks themselves (see *Session analysis* below). At the start of a new campaign, re-fill 2–3 previously calibrated flasks and include the old data, so the two campaigns are linked.

## Data entry

Each row is one replicate. Get a sheet pre-filled with flask IDs and replicate numbers (rows ordered round by round, so each round can be one session):

```sh
uv run vol-cal template my_batch.csv --flasks A-01 A-02 A-03 --replicates 3
```

`templates/cgsn_flask_cal_template.csv` is one for the CGSN flasks. Rows with only an ID and replicate are skipped by `compute` with a warning, so a partly filled sheet can be computed at any time. Rows with a tare (`m_empty_g`) but no fill yet are skipped the same way, so all replicates can be tared on day 1 and filled on later days. A row that is only half filled in otherwise (e.g. `m_full_g` without `t_water_c`) is still an error. You can also paste this header into row 1 of a Google Sheet:

```
flask_id,replicate,session,datetime_utc,operator,balance_id,m_empty_g,m_full_g,t_water_c,t_air_c,p_air_hpa,rh_pct,check_mass_cert_g,check_mass_reading_g,alpha_per_c,notes
```

- **Required:** `flask_id`, `replicate`, `m_empty_g`, `m_full_g`, `t_water_c`, `t_air_c`, `p_air_hpa` (**hPa**), `rh_pct`.
- **Optional:**
  - `session`: a label for the weighing session. If blank, the UTC date from `datetime_utc` is used.
  - `check_mass_cert_g` / `check_mass_reading_g`: certified value and balance reading of a check weight. Their ratio corrects the balance scale. Leave both blank to use 1.
  - `alpha_per_c`: glass expansion coefficient. Defaults to 1.0e-5 /°C (borosilicate); use 2.5e-5 for soda-lime.

Validation reports problems by spreadsheet row and never silently fixes them:

- **Errors (nothing is written):** missing or unparseable values, duplicate flask/replicate pairs, and out-of-range readings (temperature outside 15–30 °C, pressure outside 900–1100 hPa).
- **Warnings:** net water mass more than 3 % from the file's median (or outside `--net-mass-range LO HI`), water vs. air temperature differing by more than 1 °C, and rows with neither `session` nor `datetime_utc`.

### Faster entry from a Mettler Toledo balance

1. **Keyboard emulation (no code).** Many Mettler balances (MS, ML, XS, XPR and others) can act as a USB keyboard: set the interface to PC-Direct / keyboard output, or use Mettler's free *SerialPortToKeyboard* utility for RS232 models. Pressing **Print** then types the stable weight into the selected Google Sheet cell, which removes transcription errors.
2. **`vol-cal capture` (MT-SICS over USB/RS232).** Set the balance interface to **MT-SICS**, then:

   ```sh
   uv sync --extra balance
   uv run vol-cal capture session.csv --port /dev/cu.usbserial-XXXX --stage empty --operator BL
   # later, after filling:
   uv run vol-cal capture session.csv --port /dev/cu.usbserial-XXXX --stage full --operator BL
   ```

   - It prompts for the flask ID and replicate number.
   - It waits for a **stable** reading (the `S` command) and refuses unstable, overload or underload replies.
   - It records the balance serial number (`I4`) and a UTC timestamp.
   - In `full` mode it also asks for the lab conditions (once per session) and the water temperature (per flask).
   - Rows are matched on flask_id and replicate, so the empty and full weighings can happen in different sessions.
   - Type `r` at any prompt to restart the current flask: nothing is recorded, and it starts again from the water temperature (full) or the weighing (empty). Use this if a stopper wasn't seated, a bubble shows, or the doors were open. Typing `r` at the flask_id prompt re-measures the last flask recorded and replaces its values.
   - If a flask and replicate already has a reading in the CSV, capture asks before replacing it.
   - Ctrl-C (or Ctrl-D) stops capture at any point. Readings already saved stay in the CSV, and the flask in progress is not recorded. Each save writes the whole CSV to a temporary file and then renames it, so an interrupt can't leave a half-written file.
   - To try it without hardware, run `uv run python scripts/fake_balance.py` and point `--port` at the port it prints.
   - To watch the CSV fill in from a second terminal, run `scripts/watch_csv.sh session.csv [ROWS] [SECONDS]`. It shows the last rows as a table and needs csvkit.

3. **`vol-cal check` (balance check with dry flasks).** Tares are weighed once and reused on later days, so a balance zero or span shift between days does not cancel. At the start of each session, weigh a few dry check flasks:

   ```sh
   uv run vol-cal check --port /dev/cu.usbserial-XXXX --operator BL            # A-13, A-14, A-15
   uv run vol-cal check --port ... --flasks A-13 A-15 --condition "after oven dry" --ruuvi
   ```

   - Each stable reading is appended to `data/balance_checks.csv` (or the CSV given) with the UTC time, balance serial number, condition and optional air T/P/RH.
   - It prints each flask's offset from its reference dry weight: the mean of its tares in `--datasheet` (default `data/ooi_winkler_flask_cal.csv`), leaving out rows with a note (copied tares, earlier checks).
   - All flasks off by about the same amount points to the balance: re-zero or adjust it before filling. Scattered offsets of about 1 mg are the flasks themselves.

### Air conditions from a DPS310 logger

`firmware/circuitpython/` runs on an Adafruit Feather RP2040 with a DPS310 breakout and the 2.9" grayscale e-ink FeatherWing (4777). With `--env-port`, `capture --stage full` reads the air temperature and pressure from it at each full weighing and writes them on that row. You no longer type them once per session. The display shows the current values and the last row recorded.

1. **Hardware.** Connect the DPS310 by STEMMA QT cable and keep it **off the board, near the balance**. The Feather and display warm the air around them.
2. **Install.**
   - Install CircuitPython on the Feather.
   - Copy `boot.py`, `code.py`, `screen.py` and the `fonts/` folder to the `CIRCUITPY` drive.
   - Install the libraries on the board with `circup install adafruit_dps310 adafruit_il0373 adafruit_bitmap_font`, running circup through uv, e.g. `uvx circup install …`.
   - Unplug and replug the Feather. `boot.py` only takes effect after a hard reset.
3. **Find the data port.** The board shows up as two ports, e.g. `/dev/cu.usbmodem1101` (REPL) and `/dev/cu.usbmodem1103` (data). The data port is the second one. Check it with `screen /dev/cu.usbmodem1103 115200`: typing `I` should reply `ID DPS310 vol-cal-env 1`, and `R` should reply `ENV t_air_c=… p_air_hpa=… n=30 span_s=29`.
4. **Capture.**

   ```sh
   uv run vol-cal capture session.csv --port /dev/cu.usbserial-XXXX --stage full \
       --env-port /dev/cu.usbmodem1103 --rh-pct 40 --operator BL
   ```

   - The values recorded are 30 s means, taken when the balance reports a stable weight.
   - If the logger fails to answer, capture asks for T and P by hand, so the weighing isn't lost.
   - The DPS310 has no humidity sensor, so give RH with `--rh-pct` or at the prompt. Its effect is tiny (10 % RH ≈ 0.00015 mL).
5. **Check it against a reference.** Compare the logger with a reference thermometer and barometer, and set `T_OFFSET_C` / `P_OFFSET_HPA` at the top of `code.py`. Don't compare with a weather station's sea-level pressure: station pressure falls about 0.12 hPa per metre of height.
6. **Uncertainties for `compute`.** Use the datasheet accuracy, `--typeb t_air_c=0.5 --typeb p_air_hpa=1`. The Type B total stays at about 0.0034 mL, because water temperature dominates it.

To try it without hardware, run `uv run python scripts/fake_env.py` and pass the port it prints to `--env-port`. If your FeatherWing is a newer SSD1680 revision, set `DISPLAY_DRIVER = "ssd1680"` and add `adafruit_ssd1680` to the circup install.

The display uses DejaVu Sans bitmap fonts in `fonts/` (license in `fonts/LICENSE_DEJAVU`). To change the layout, edit `screen.py` and preview it on the desktop:

```sh
uv run --no-project --with adafruit-circuitpython-bitmap-font python scripts/preview_eink.py out/eink.png
```

To change font sizes, edit `FONTS` in `scripts/make_eink_fonts.py` and regenerate the fonts (run with `uv run --with freetype-py`; see the script's docstring).

### Air conditions from a RuuviTag

A RuuviTag (e.g. the Pro 4in1) broadcasts temperature, humidity and pressure over Bluetooth LE about once a second. With `--ruuvi MAC`, `capture --stage full` records all three on each row. Use it instead of `--env-port`; the two can't be combined, and `--rh-pct` isn't allowed because the tag measures RH.

1. **Install.** `uv sync --extra balance --extra ruuvi` (adds bleak). On macOS, allow Bluetooth for your terminal app (System Settings → Privacy & Security → Bluetooth) the first time.
2. **Find the tag.** `uv run vol-cal ruuvi` lists the tags it hears, with signal strength and current readings. macOS hides Bluetooth addresses, so tags are identified by the MAC inside their broadcast, which is also the MAC shown in the Ruuvi Station app.
3. **Check it.** `uv run vol-cal ruuvi --mac CB:B8:33:4C:88:4F` prints 90 s means every 5 s. Compare them with a reference thermometer, hygrometer and barometer (station pressure, not sea-level).
4. **Capture.**

   ```sh
   uv run vol-cal capture session.csv --port /dev/cu.usbserial-XXXX --stage full \
       --ruuvi CB:B8:33:4C:88:4F --operator BL
   ```

   - With only one tag in range, `--ruuvi` alone (no MAC) finds it in a 20 s scan at startup. If it hears none or several, capture stops and lists what it heard; give the MAC then.
   - Values recorded are means of the broadcasts in the last 90 s (`--ruuvi-window`), taken when the balance reports a stable weight. Repeats of the same measurement are counted once.
   - On macOS only some broadcasts get through, typically one every 5–10 s with occasional 30 s gaps, so a 90 s mean usually has about 10 readings. Air T, P and RH change slowly, so the longer window costs little.
   - If fewer than 2 broadcasts arrived in the window, capture asks for T, P and RH by hand, so the weighing isn't lost.

Only Ruuvi data format 5 (RAWv2) is decoded, which is the default on current firmware. If `vol-cal ruuvi` hears nothing with the tag nearby, check its format in Ruuvi Station. Keep the tag near the balance, out of drafts and away from hands and lamps.

**Uncertainties for `compute`.** As for the DPS310, use the spec-sheet accuracy as the standard uncertainty:

```sh
uv run vol-cal compute session.csv -o out/ --typeb t_air_c=0.1 --typeb p_air_hpa=1 --typeb rh_pct=2
```

| quantity | sensor (Pro 4in1) | spec | contribution to V₂₀ (141 mL) |
|---|---|---|---|
| air temperature | TI TMP117 | ±0.1 °C | 0.00006 mL |
| pressure | Infineon DPS310 | ±1 hPa | 0.00015 mL |
| relative humidity | Sensirion SHTC3 | ±2 %RH (20–80 %RH, 25 °C) | 0.00003 mL |

The Type B total stays at about 0.0032 mL, the same as with the defaults, because water temperature (0.0029 mL) dominates it. The ±0.1 °C covers the sensor only. If the tag sits outside the balance's draft shield, the air it measures can differ from the air around the flask by more than that, and the default `t_air_c=0.2` is the safer choice. Its contribution is still only 0.0001 mL. The spec figures come from Ruuvi's product page. Replace them with your own comparison against reference instruments if you have one.

## Compute

```sh
uv run vol-cal compute data/example_input.csv -o out/
```

This writes:

- `out/<name>_replicates.csv` and `.parquet`: every input row plus ρ_w, ρ_a, the buoyancy factor, V_t, V₂₀ and the deviation from the flask mean.
- `out/<name>_flasks.csv` and `.parquet`: per flask:
  - mean V₂₀, SD, range
  - u_A = √(s_r²/n + s_s²/k) for n fills over k sessions; u_B (GUM propagation); u_c and U (k=2)
  - F-test p-value against the pooled variance
  - `range_limit_ml`, `U_limit_ml`: the flask's QC limits
  - `qc_pass` / `qc_flags`
  - `session_notes`: out-of-control sessions the flask was measured in (not a QC failure)
- `out/<name>_sessions.csv` and `.parquet`: per-session offset, SE, z and status.

Import `*_flasks.csv` into Google Sheets as the results tab (File → Import → Insert new sheet). The CSV is rounded for readability; the Parquet files keep full precision.

Options: `--alpha`, `--air-method jones`, `--air-free-water`, `--max-rsd PCT` (default 0.01), `--max-range`, `--max-u`, `--exclude-session SESSION` (repeatable), `--net-mass-range LO HI`, `--typeb NAME=U` (repeatable), `--no-parquet`.

Raise the Type B uncertainty of any reading that was not measured at the balance. For example, with pressure from a nearby weather station and an assumed lab humidity, use `--typeb p_air_hpa=2 --typeb rh_pct=10`.

Repeatability is pooled across flasks. Flasks that fail the range check are left out of the pool only while they are a minority (≤ 25 % of flasks). Beyond that the scatter is treated as the process itself and counts toward every flask's uncertainty. Type B input uncertainties (thermometer, balance, barometer, etc.) are in `vol_cal.uncertainty.TypeB`; set them from your own calibration certificates.

## Session analysis (process control without a check flask)

NIST SOP 14 recommends a check-standard flask measured in every session. Here the flasks being calibrated serve the same purpose. The fit is `V20 = flask + session offset + scatter`, solved by least squares, which gives:

- each session's offset from the in-control mean, with its standard error. Because each offset is averaged over every flask filled that day, it is more sensitive than a single check-flask fill.
- the within-session repeatability s_r and the between-session reproducibility s_s.

A session with |z| > 3 is reported as out of control, and the flasks measured in it are listed in `session_notes`. If you find a cause (thermometer, balance, water), re-run with `--exclude-session`. Sessions that share no flasks with the rest are left out with a warning. A bias common to every session is not detectable this way; that is what the Type B budget and instrument calibration cover. `vol_cal.uncertainty.control_chart()` is still available if you do run a check flask.

## Notebook

```sh
uv run marimo edit notebooks/calibration_explained.py        # interactive
uv run marimo export html notebooks/calibration_explained.py -o out/calibration_explained.html
# your own data, with larger pressure/RH uncertainties:
uv run marimo export html notebooks/calibration_explained.py -o out/report.html -- \
    --csv "$PWD/data/cgsn/cgsn_2026-11-21_input.csv" --u-p 2 --u-rh 10
```

## Converting the CGSN sheet

`scripts/convert_cgsn_sheet.py` maps the CGSN Google Sheet's column layout to the vol-cal input format:

- It uses only the left block of the sheet.
- It drops rows with a bottle ID but no masses yet.
- It keeps the sheet's own 20 °C volume in `notes`, for comparison.

The sheet has no pressure or humidity columns, so pass them on the command line:

```sh
uv run python scripts/convert_cgsn_sheet.py "SHEET.csv" data/cgsn/cgsn_2026-11-21_input.csv \
    --session 2026-11-21 --p-air-hpa 1027.3 --rh-pct 40 \
    --source-note "p: NOAA 8447930 Woods Hole daily mean; RH assumed typical dry lab"
```

`data/example_input.csv` is **synthetic** data, generated by `scripts/make_example_data.py`, not real measurements. It has 20 flasks × 3 replicates over 6 sessions, a planted outlier in flask W007, and a planted thermometer fault on 2026-11-05 (reading 0.2 °C low).

## Using V₂₀ in the O₂ calculation

Langdon (2010) Eqn 10:

```
sample volume = V_20 · [1 + α (t_s − 20)] − 2 mL
```

Here t_s is the sample temperature at pickling and 2 mL is the reagent volume. Use `vol_cal.volume.volume_at(v20, t_s)` for the first term. Note that Langdon prints α for Pyrex as both 9.75e-6 and 9.75e-5; the 10⁻⁵ value is a typo.

## References

- NIST IR 7383 (2019): SOP 14 Gravimetric calibration of volumetric ware; GLP 10 water density. NIST SOP 2 (NISTIR 6969): air buoyancy.
- Tanaka, M. et al. (2001) *Metrologia* 38, 301–309.
- Picard, A. et al. (2008) *Metrologia* 45, 149–155 (CIPM-2007).
- Langdon, C. (2010) Determination of dissolved oxygen in seawater by Winkler titration using the amperometric technique. GO-SHIP Repeat Hydrography Manual, IOCCP Report 14.
