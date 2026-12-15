"""Write training log lines in random formats (data augmentation).

Every epoch, each training log may come in another layout, with other names for
its sensors and events and with keys that say nothing about the vehicle, or as a
sentence in any letter case. The model then has to learn what a line says, not one
layout. The explanation (target) never changes.

The formats in unseen_formats.py (csv, plain spaces, logfmt, XML, arrows, syslog,
long names, "X is Y" sentences) are never written here: they test the model.
"""

import random

from src.events import EVENTS_BY_CODE, INFO
from src.generate_data import KNOWN_NAMES, UNKNOWN_CODES, UNKNOWN_FIELDS
from src.normalize import ParsedLog, normalize_log, parse_log

KEEP_RATE = 0.40      # the line stays in its own format
SENTENCE_RATE = 0.30  # the line is written as a sentence; the rest get a new field layout
RENAME_RATE = 0.50    # a new layout uses other names for the sensors and events
EXTRA_RATE = 0.30     # a new layout also gets one or two keys that say nothing about the vehicle

# keys a logger may add (the model must ignore them); "time", "level" and "event" are
# left out on purpose, because the unseen formats use them
EXTRA_KEYS = ["seq", "src", "sys_id", "comp", "node", "boot_ms", "msg_id"]
EXTRA_WORDS = ["fc", "gcs", "uav1", "uav2", "main", "aux"]

# other names of a sensor, as other autopilots and loggers write them
FIELD_NAMES = {
    "BAT_VOLT": ["VBAT", "BATT_V", "batt_volts", "voltage_batt", "BatVoltage", "main_volt"],
    "CURR": ["AMPS", "BATT_A", "curr_draw", "I_BAT", "amp_total"],
    "TEMP_CPU": ["CPU_T", "cpuTemp", "core_temp", "T_CPU", "soc_temp"],
    "TEMP_MOT": ["MOT_T", "motorTemp", "T_MOTOR", "esc_temp", "mot_temp_c"],
    "GPS_SAT": ["NSATS", "sat_count", "gps_nsat", "SATS", "numSat"],
    "HDOP": ["gpsHdop", "hdop_val", "horiz_dop", "dop_h"],
    "EKF_VAR": ["EKF_V", "ekfVar", "var_ekf", "EKF_INNOV", "nav_variance"],
    "MAG_DIFF": ["COMPASS_DEV", "magDiff", "compass_delta", "MAG_DELTA", "hdg_diff"],
    "ALT": ["ALT_M", "alt_rel", "height", "ALTITUDE_M", "agl"],
    "SPEED": ["SPD", "air_speed", "ASPD", "velocity", "spd_ms"],
    "RPM": ["MOT_RPM", "rpm1", "motorRpm", "ESC_RPM", "rev_min"],
    "VIBE": ["VIB", "vibe_z", "accel_vibe", "vib_level", "VIBRATION_Z"],
    "RSSI": ["SIGNAL", "rssi_dbm", "LINK_RSSI", "sig_str", "radio_rssi"],
    "PKT_LOSS": ["PLOSS", "pkt_drop", "loss_pct", "link_loss", "dropRate"],
    "WIND": ["WIND_SPD", "windSpeed", "wind_ms", "WSPD", "gust"],
}
# words for a sensor in a sentence
FIELD_WORDS = {
    "BAT_VOLT": ["battery voltage", "pack voltage", "batarya gerilimi", "pil voltajı"],
    "CURR": ["battery current", "current draw", "çekilen akım"],
    "TEMP_CPU": ["processor temperature", "CPU temp", "işlemci sıcaklığı"],
    "TEMP_MOT": ["motor temp", "temperature of the motor", "motor sıcaklığı"],
    "GPS_SAT": ["visible satellites", "satellite count", "uydu sayısı"],
    "HDOP": ["hdop", "horizontal dilution"],
    "EKF_VAR": ["EKF variance", "estimator variance", "EKF varyansı"],
    "MAG_DIFF": ["compass mismatch", "compass difference", "pusula farkı"],
    "ALT": ["altitude", "height above ground", "irtifa"],
    "SPEED": ["speed", "airspeed", "hava hızı"],
    "RPM": ["motor RPM", "rotor speed", "motor devri"],
    "VIBE": ["vibration", "frame vibration", "titreşim"],
    "RSSI": ["signal strength", "link RSSI", "sinyal gücü"],
    "PKT_LOSS": ["packet loss", "dropped packets", "paket kaybı"],
    "WIND": ["wind speed", "wind", "rüzgar hızı"],
}
# other names of an event, by the code written in the log
EVENT_NAMES = {
    "BAT_LOW": ["BATT_LOW", "LOW_BATT", "battery low", "low battery", "düşük batarya"],
    "BAT_CRIT": ["BATT_CRIT", "CRIT_BATT", "battery critical", "critical battery", "kritik batarya"],
    "CURR_HIGH": ["OVERCURRENT", "CURR_MAX", "high current", "current too high", "yüksek akım"],
    "TEMP_HIGH": ["CPU_HOT", "OVERTEMP", "CPU overheat", "processor too hot", "işlemci ısındı"],
    "MOT_TEMP": ["MOTOR_HOT", "MOT_OVERTEMP", "motor overheat", "motor too hot", "motor ısındı"],
    "GPS_LOST": ["NO_GPS", "GPS_FAIL", "GPS lost", "no GPS fix", "GPS kaybı"],
    "GPS_WEAK": ["GPS_POOR", "BAD_HDOP", "weak GPS", "poor GPS accuracy", "zayıf GPS"],
    "EKF_FAIL": ["EKF_ERR", "EKF_FS", "EKF failure", "EKF error", "EKF hatası"],
    "COMPASS_ERR": ["COMPASS_FAIL", "BAD_COMPASS", "compass error", "compass inconsistent", "pusula hatası"],
    "ALT_LOW": ["LOW_ALT", "ALT_MIN", "altitude low", "altitude too low", "alçak irtifa"],
    "ALT_HIGH": ["ALT_MAX", "FENCE_ALT", "altitude too high", "altitude limit", "irtifa sınırı"],
    "SPD_HIGH": ["OVERSPEED", "SPEED_MAX", "too fast", "speed too high", "aşırı hız"],
    "MOT_STALL": ["MOTOR_STOP", "MOT_FAIL", "motor stall", "motor stopped", "motor durdu"],
    "VIBE_HIGH": ["HIGH_VIBE", "VIBE_WARN", "high vibration", "vibration too high", "yüksek titreşim"],
    "COMM_FAIL": ["LINK_LOST", "COMMS_LOST", "link lost", "lost comms", "bağlantı koptu"],
    "LINK_DEGR": ["LINK_POOR", "LINK_WARN", "weak link", "link degraded", "zayıf bağlantı"],
    "WIND_HIGH": ["HIGH_WIND", "WIND_WARN", "strong wind", "high wind", "kuvvetli rüzgar"],
    "SYS_OK": ["STATUS_OK", "ALL_OK", "system ok", "all systems normal", "sistem normal"],
}

# a name must not stand for two sensors or events, or for one the model does not know
_ALL_NAMES = [name.lower() for names in (*FIELD_NAMES.values(), *EVENT_NAMES.values()) for name in names]
_ALL_NAMES += [name.lower() for name in (*KNOWN_NAMES, *UNKNOWN_CODES, *(field.name for field in UNKNOWN_FIELDS),
                                         *EXTRA_KEYS)]
if len(set(_ALL_NAMES)) != len(_ALL_NAMES):
    raise RuntimeError("a name is used twice")


def restyle(record: dict, rng: random.Random) -> str:
    """The log of a record, often in another format, normalised as the app does it.
    Free text stays as it is."""
    parsed = parse_log(record["log"]) if record["syntax"] != "text" else None
    style = rng.random()
    if parsed is None or style < KEEP_RATE:
        return record["log"]
    line = as_sentence(parsed, rng) if style < KEEP_RATE + SENTENCE_RATE else as_fields(parsed, rng)
    return normalize_log(line)  # the model learns from what the app will give it


def capitalize(text: str) -> str:
    """First letter in upper case, also in Turkish: "irtifa" -> "İrtifa"."""
    return {"i": "İ", "ı": "I"}.get(text[:1], text[:1].upper()) + text[1:]


def with_case(text: str, style: str) -> str:
    """ "low battery" as written, "Low battery" (first) or "Low Battery" (title)."""
    if style == "first":
        return capitalize(text)
    if style == "title":
        return " ".join(capitalize(word) for word in text.split(" "))
    return text


def as_sentence(parsed: ParsedLog, rng: random.Random) -> str:
    """e.g. "WARNING: Low battery 10.2 V, Altitude at 120 m" """
    verb = rng.choice([" ", ": ", " at ", " reads ", " = ", " ölçüldü: ", " now "])
    space = rng.choice(["", " "])  # between the number and its unit
    style = rng.choice(["as written", "as written", "first", "first", "title"])  # letter case
    parts, said = [], set()  # said: fields whose value already follows the event name
    for code in parsed.codes:
        part = with_case(rng.choice([code, *EVENT_NAMES.get(code, [])]), style)
        event = EVENTS_BY_CODE.get(code)
        field = event.fields[0].name if event and event.severity != INFO else None
        if field in parsed.fields and rng.random() < 0.5:  # "low battery 10.2 V"
            part += f" {parsed.fields[field]}{space}{parsed.units[field]}".rstrip()
            said.add(field)
        parts.append(part)
    for name, value in parsed.fields.items():
        if name not in said:
            # a sensor the model does not know is written as words too: FUEL_LVL -> "fuel lvl"
            word = with_case(rng.choice(FIELD_WORDS.get(name, [name.lower().replace("_", " ")])), style)
            parts.append(f"{word}{verb}{value}{space}{parsed.units[name]}".rstrip())
    head = rng.choice(["", "WARNING: ", "telemetry ", "INFO - ", "uav: "])
    return head + rng.choice([", ", ". ", " - ", " and "]).join(parts)


def as_fields(parsed: ParsedLog, rng: random.Random) -> str:
    """e.g. "(LOW_BATT) VBAT: 10.2 V; ALT_M: 120 m @14:45:22" """
    rename = rng.random() < RENAME_RATE  # then each name is replaced with probability 0.8
    equals = rng.choice(["=", ":", ": ", " = ", ":=", "~"])
    separator = rng.choice([" ", ", ", "; ", " | ", "|", " & "])
    quote = rng.choice(["", "", "", "'", '"'])
    gap = rng.choice(["", " "])  # between the number and its unit
    with_units = rng.random() < 0.6
    fields = []
    for name, value in parsed.fields.items():
        unit = parsed.units[name] if with_units else ""
        if rename and rng.random() < 0.8:
            name = rng.choice(FIELD_NAMES.get(name, [name]))
        fields.append(f"{name}{equals}{quote}{value}{quote}" + (gap + unit if unit else ""))
    if rng.random() < EXTRA_RATE:  # e.g. seq=4096 or src=gcs, somewhere between the fields
        for _ in range(rng.randint(1, 2)):
            value = str(rng.randrange(100000)) if rng.random() < 0.5 else rng.choice(EXTRA_WORDS)
            fields.insert(rng.randrange(len(fields) + 1), f"{rng.choice(EXTRA_KEYS)}{equals}{quote}{value}{quote}")
    body = separator.join(fields)

    if parsed.codes:
        codes = [rng.choice(EVENT_NAMES.get(code, [code])) if rename and rng.random() < 0.8 else code
                 for code in parsed.codes]
        tag = rng.choice(["+", "|", "/", "&"]).join(codes)
        if body:
            body = rng.choice([f"{tag}: {body}", f"({tag}) {body}", f"{body} #{tag}", f"{tag} - {body}",
                               f"code={tag}{separator}{body}", f"!{tag}! {body}"])
        else:  # an event without values
            body = rng.choice([tag, f"({tag})", f"#{tag}", f"code={tag}", f"!{tag}!"])
    if parsed.ts and rng.random() < 0.5:
        body = rng.choice([f"{parsed.ts} {body}", f"[{parsed.ts}] {body}", f"{body} @{parsed.ts}",
                           f"T+{parsed.ts} {body}"])
    if parsed.addr and rng.random() < 0.3:
        body += rng.choice([f" {parsed.addr}", f" id={parsed.addr}", f" ({parsed.addr})"])
    return body
