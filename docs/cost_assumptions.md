# Repair Cost Estimation Assumptions (India / INR)

> **Disclaimer:** Cost values produced by the rules engine and ML regressor are **estimates** for planning and informational purposes, not official insurance or OEM dealership quotes. Replace synthetic pricing priors with verified quotes from 3–4 local garages as soon as real data is collected (`PLAN.md` Section 14).

---

## 1. Centralized Configuration

All numerical assumptions live in [`ml/configs/pricing.yaml`](../ml/configs/pricing.yaml) with no hardcoded constants in Python modules.

---

## 2. Parts Pricing & Vehicle Segments

- **Base replacement prices (INR)** are anchored to mass-market **hatchbacks (`1.00x`)** such as Maruti Swift / Hyundai i20 / Tata Altroz:
  - Exterior body panels (`hood`, `door`, `fender`, `roof`, `trunk`) range from ₹9,000 to ₹26,000.
  - Plastic/trim (`bumper`, `mirror`) range from ₹4,500 to ₹9,500.
  - Glass/lighting/wheel (`windshield`, `headlight`, `taillight`, `wheel`) range from ₹6,800 to ₹12,500.
- **Segment multipliers:**
  - `hatchback`: `1.00x`
  - `sedan`: `1.30x`
  - `suv`: `1.55x`
  - `luxury`: `2.80x` (BMW, Mercedes, Audi, Toyota Camry, Skoda Superb, Kia EV6, etc.)
- **Age depreciation / aftermarket availability:** parts cost receives a `3%` annual discount per year of vehicle age relative to `2026`, capped at `30%` (`min_multiplier: 0.70`), reflecting wider aftermarket / OES availability on older vehicles.

---

## 3. Labour, Paint, and GST

- **Labour rates** vary by **city tier** (`tier_1` metros, `tier_2` cities, `tier_3` towns) and **part category** (`body_panel`, `plastic_trim`, `glass`, `lighting`, `wheel_tyre`), mildly scaled (`0.75 + 0.25 * segment_mult`) for luxury vehicle assembly complexity.
- **Paint cost per panel** applies only to paintable parts (`bumper`, `hood`, `door`, `fender`, `mirror`, `roof`, `trunk`). Non-paintable parts (`windshield`, `headlight`, `taillight`, `wheel`) have `paint_cost = 0`.
  - Repairing minor/moderate damage charges partial-panel blending fractions (`45%` / `75%`); severe repair or full replacement charges `100%` panel repainting.
- **GST:** `18%` applied to `(parts_cost + labour_cost + paint_cost)` per standard Indian automotive repair billing.

---

## 4. Repair vs. Replace Decision Rules

Implemented in `ml/src/cost/decision.py`:
1. **Safety / Non-repairable pairs** (`windshield:glass_shatter`, `windshield:crack`, `headlight:lamp_broken`, `taillight:lamp_broken`, `wheel:tire_flat`) always trigger `replace`.
2. Any damage with `area_ratio >= 0.28` triggers `replace`.
3. `severe` damage with `area_ratio >= 0.16` triggers `replace`.
4. Otherwise `repair` is selected, charging consumables/sub-parts (`15%`–`60%` of replacement part price depending on severity and area) instead of full part replacement.

---

## 5. Multi-Damage Aggregation

When multiple detections occur on the same vehicle image (`ml/src/cost/predict.py`):
- **Same-part paint deduplication:** a panel is painted at most once (`max` paint cost among damages on that part).
- **Same-part replacement deduplication:** if any damage on a part triggers `replace`, full part replacement cost is charged once rather than stacked.
- **Same-part labour discount:** secondary damages on the same part incur `35%` incremental labour rather than `100%` double-charging.

---

## 6. Synthetic Dataset Generation (`ml/src/cost/synth_data.py`)

- Generates `24,000` seeded samples (`seed=42`) across realistic Indian makes/models, years `2012–2026`, all 11 parts, 6 damage classes, 3 severity levels, and 3 city tiers.
- Combines deterministic `rules_engine` outputs with realistic market variation (multiplicative log-normal garage variance `std = 8%`) so the LightGBM point and quantile (`15th` / `85th` percentile) models learn both pricing structure and market uncertainty ranges.
