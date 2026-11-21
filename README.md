# vol-cal

Gravimetric calibration of 125 mL glass-stoppered Winkler oxygen flasks.

- **Method:** NIST SOP 14 (NISTIR 7383-2019), "to contain", Option A, with buoyancy from NIST SOP 2 (CIPM-2007 air density) and Tanaka (2001) water density. Volumes are reported at 20 °C.
- **Precision target:** GO-SHIP / Langdon (2010). O₂ accuracy is < 0.1 %, and flask volumes are achievable to ±0.003 mL. By default a flask is flagged if its replicate range or its expanded uncertainty U (k=2) is > 0.010 mL (0.008 %).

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

1. Clean and dry each flask **with its own stopper**. Flasks and DI water should sit in the balance room until they are at room temperature (within 1 °C).
2. Weigh the empty, dry flask with its stopper in place → `m_empty_g`.
3. Fill with DI water and measure the water temperature (calibrated probe, 0.01 °C) → `t_water_c`. Seat the stopper with no bubbles, wipe the outside dry, and weigh → `m_full_g`.
4. Record the air temperature, barometric pressure (hPa) and RH at the balance.
5. Do **≥ 2 (preferably 3) replicates per flask on different days**, re-drying the flask between them.
6. Measure one **check flask** in every session. Its control chart (≥ 12 points to set limits) tracks whether the process stays in control.

## Data entry

Each row is one replicate. Get a blank sheet with `uv run vol-cal template`, or paste this header into row 1 of a Google Sheet:

```
flask_id,replicate,datetime_utc,operator,balance_id,m_empty_g,m_full_g,t_water_c,t_air_c,p_air_hpa,rh_pct,check_mass_cert_g,check_mass_reading_g,alpha_per_c,notes
```

- **Required:** `flask_id`, `replicate`, `m_empty_g`, `m_full_g`, `t_water_c`, `t_air_c`, `p_air_hpa` (**hPa**), `rh_pct`.
- **Optional:**
  - `check_mass_cert_g` / `check_mass_reading_g`: certified value and balance reading of a check weight. Their ratio corrects the balance scale. Leave both blank to use 1.
  - `alpha_per_c`: glass expansion coefficient. Defaults to 1.0e-5 /°C (borosilicate); use 2.5e-5 for soda-lime.

Validation reports problems by spreadsheet row and never silently fixes them:

- **Errors (nothing is written):** missing or unparseable values, duplicate flask/replicate pairs, and out-of-range readings (temperature outside 15–30 °C, pressure outside 900–1100 hPa).
- **Warnings:** net water mass outside 115–135 g, and water vs. air temperature differing by more than 1 °C.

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

## Compute

```sh
uv run vol-cal compute data/example_input.csv -o out/
```

This writes:

- `out/<name>_replicates.csv` and `.parquet`: every input row plus ρ_w, ρ_a, the buoyancy factor, V_t, V₂₀ and the deviation from the flask mean.
- `out/<name>_flasks.csv` and `.parquet`: per flask:
  - mean V₂₀, SD, range
  - u_A (pooled repeatability / √n), u_B (GUM propagation), u_c and U (k=2)
  - F-test p-value against the pooled variance
  - `qc_pass` / `qc_flags`

Import `*_flasks.csv` into Google Sheets as the results tab (File → Import → Insert new sheet). The CSV is rounded for readability; the Parquet files keep full precision.

Options: `--alpha`, `--air-method jones`, `--air-free-water`, `--max-range`, `--max-u`, `--no-parquet`. Type B input uncertainties (thermometer, balance, barometer, etc.) are in `vol_cal.uncertainty.TypeB`; set them from your own calibration certificates.

## Notebook

```sh
uv run marimo edit notebooks/calibration_explained.py        # interactive
uv run marimo export html notebooks/calibration_explained.py -o out/calibration_explained.html
```

`data/example_input.csv` is **synthetic** data, generated by `scripts/make_example_data.py` with a planted outlier in flask W007. It is not real measurements.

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
