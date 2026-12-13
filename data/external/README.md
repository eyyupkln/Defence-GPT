# External test data

Two sets that do not come from the training data generator. The labels were written and
these files were fixed before the model was run on them; the test was run once
(`python -m src.external_test`, results in `results/external_test.json` and
`results/external_outputs.csv`).

Columns: `id`, `source` (documentation page or format), `log`, `events` (event codes joined
with `+`, `UNKNOWN` or `EXCLUDED`), `values` (`FIELD=value;...`, the numbers the explanation
must contain), `note`.

## ardupilot_messages.csv: ArduPilot documentation messages (232 lines)

**Source.** Message texts from the ArduPilot Copter documentation, read on 2026-12-12:

| `source` | Page |
|---|---|
| `prearm-all`, `prearm-copter` | both tables of [Pre-Arm Safety Checks](https://ardupilot.org/copter/docs/common-prearm-safety-checks.html), every message in page order |
| `battery-failsafe` | [Battery Failsafe](https://ardupilot.org/copter/docs/failsafe-battery.html) |
| `ekf-failsafe` | [EKF Failsafe](https://ardupilot.org/copter/docs/common-ekf-inav-failsafe.html) |
| `gps-glitch` | [GPS Failsafe and Glitch Protection](https://ardupilot.org/copter/docs/gps-failsafe-glitch-protection.html) |
| `crash-check` | [Crash Check](https://ardupilot.org/copter/docs/crash_check.html) |
| `thrust-loss` | [Thrust Loss and Yaw Imbalance Warnings](https://ardupilot.org/copter/docs/thrust_loss_yaw_imbalance.html) |

**Licence.** The ArduPilot documentation is © ArduPilot Dev Team and licensed under
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). This file is an adaptation
(placeholders filled in, labels added), so it is shared under the same licence, CC BY-SA 3.0.
`results/external_outputs.csv` repeats these lines and is under the same licence.

**Placeholders.** Some messages contain placeholders (`x`, `X`, `y`, `z`, `%u`, ...). Each
different placeholder got the next number (1, 2, 3), the same placeholder in one message got
the same number, and `%s` and `xxx` (a name) became `main`.

**Labels.**

- An event code (13 lines): the message names a sensor of the event table and reports
  exactly the condition of that event. The `note` column gives the cause the documentation
  states, e.g. `Battery low voltage failsafe`: "Battery voltage is below BATT_LOW_VOLT".
- `UNKNOWN` (180 lines): configuration, calibration and setup messages, and messages about
  sensors and systems that are not in the event table. The right answer is "TANIMSIZ KAYIT".
- `EXCLUDED` (39 lines): the message names a sensor of the event table but reports another
  fault of it, or does not say which event it is (`Battery failsafe`: low or critical?).
  These lines are translated but not scored; the `note` column gives the reason.

None of these messages contains a value of the event table, so the known lines must be
explained with the templates without numbers.

## new_format_logs.csv: lines in new formats (50 lines)

**Formats.** Ten logging formats that neither the generator, the random formats
(`src/augment.py`) nor the development formats (`src/unseen_formats.py`) write, 5 lines each:
Prometheus exposition, InfluxDB line protocol, Python logging, nested JSON, English operator
notes, Turkish operator notes, ISO time stamp with level (Serilog), MQTT topic and payload,
systemd journal as JSON, rows of a table.

**Content, fixed before the lines were written.** Every fault and warning twice with a value,
4 lines with two events, 4 faults named without a value, 2 full status lines (battery,
altitude, satellites), 2 lines with only some normal values and 4 lines about sensors the
model does not know. The values are one third and two thirds of the event's range in
`src/events.py` (the middle of the range in lines with two events); normal values are the
middle of the normal range. The formats were assigned to the lines in turn.

**Licence.** MIT, like the repository.
