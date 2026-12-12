"""Events, sensor value ranges and Turkish explanation templates.

Modelled vehicle: small electric UAV, 3S LiPo battery, ArduPilot-like autopilot,
SiK telemetry radio. Sources of the thresholds:

  [AP-BATT]    BATT_LOW_VOLT default 10.5 V (Copter); low battery action RTL is recommended.
               https://ardupilot.org/copter/docs/failsafe-battery.html
  [AP-TUNE]    LiPo cell voltage 4.2 V max, 3.3 V min ("x No. Cells").
               https://ardupilot.org/copter/docs/setting-up-for-tuning.html
  [AP-EKF]     FS_EKF_THRESH "0.8:Default"; two variances above it for 1 s -> Land.
               https://ardupilot.org/copter/docs/common-ekf-inav-failsafe.html
  [AP-EKFGPS]  EKF3 uses GPS only with at least 6 satellites and HDOP <= 2.5.
               ardupilot/libraries/AP_NavEKF3/AP_NavEKF3_VehicleStatus.cpp
  [AP-COMPASS] Compasses are inconsistent above a 60 degree XY angle difference.
               ardupilot/libraries/AP_Compass/AP_Compass.h
  [AP-VIBE]    Vibration above 30 m/s/s may cause problems, above 60 nearly always.
               https://ardupilot.org/copter/docs/common-measuring-vibration.html
  [AP-SIK]     SiK radio receiver sensitivity -121 dBm.
               https://ardupilot.org/copter/docs/common-sik-telemetry-radio.html
  [AP-FENCE]   The altitude ceiling (FENCE_ALT_MAX) is set by the user.
               https://ardupilot.org/copter/docs/common-geofencing-landing-page.html
  [ASSUMED]    Limit chosen for the modelled airframe; no public source.
  (accessed 2026-11-30)

Normal and event ranges do not overlap, so the event can be inferred from the values.
In templates, {FIELD} is replaced by the number exactly as written in the log, and
templates contain no other digits. A fault or warning also has templates without
numbers, used when the log names the event but gives no value ("[GPS_LOST] | TS:...").
"""

from dataclasses import dataclass

# Severity levels used in the Turkish explanations.
CRITICAL = "KRİTİK"
WARNING = "UYARI"
INFO = "BİLGİ"

SEVERITY_RANK: dict[str, int] = {CRITICAL: 0, WARNING: 1, INFO: 2}  # most severe first

# fixed target for input that describes no known event
UNKNOWN_CODE = "UNKNOWN"
UNKNOWN_SEVERITY = "TANIMSIZ"
UNKNOWN_TARGET = "TANIMSIZ KAYIT: Bu log satırı tanınmadı."


@dataclass(frozen=True)
class Field:
    """One sensor value in a log line, e.g. BAT_VOLT=9.36V."""

    name: str        # key written in the log, e.g. "BAT_VOLT"
    unit: str        # unit written in the log after the number, e.g. "V" ("" = no unit)
    low: float       # lowest value the generator may draw
    high: float      # highest value the generator may draw
    decimals: int    # digits after the decimal point (0 = integer)


@dataclass(frozen=True)
class Event:
    """One event type with the fields that describe it and its explanations."""

    code: str                   # code in square brackets at the start of the log
    severity: str               # CRITICAL, WARNING or INFO
    fields: tuple[Field, ...]   # fields whose values appear in the explanation
    templates: tuple[str, ...]  # Turkish paraphrases of the explanation
    no_value_templates: tuple[str, ...] = ()  # paraphrases without numbers, for a log without the value
    log_code: str = ""          # code written in the log, if it is not `code`

    def has_values(self, values: dict[str, str]) -> bool:
        """True if the log gives every value this event explains."""
        return all(field.name in values for field in self.fields)

    def templates_for(self, values: dict[str, str]) -> tuple[str, ...]:
        """The templates with numbers if the log gives the values, otherwise the ones without numbers."""
        return self.templates if self.has_values(values) else self.no_value_templates


# normal range of every field; used for context fields (not explained) and SYS_OK
NORMAL_FIELDS: tuple[Field, ...] = (
    Field("BAT_VOLT", "V", 10.8, 12.6, 2),    # 3.6-4.2 V per cell [AP-TUNE]
    Field("CURR", "A", 8.0, 30.0, 1),         # [ASSUMED]
    Field("TEMP_CPU", "°C", 40.0, 70.0, 1),   # [ASSUMED]
    Field("TEMP_MOT", "°C", 35.0, 70.0, 1),   # [ASSUMED]
    Field("GPS_SAT", "", 8, 16, 0),           # EKF3 needs at least 6 [AP-EKFGPS]
    Field("HDOP", "", 0.6, 2.0, 1),           # EKF3 needs HDOP <= 2.5 [AP-EKFGPS]
    Field("EKF_VAR", "", 0.05, 0.5, 2),       # below the 0.8 threshold [AP-EKF]
    Field("MAG_DIFF", "°", 0, 20, 0),         # below the 60 degree limit [AP-COMPASS]
    Field("ALT", "m", 100, 350, 0),           # mission altitude band [ASSUMED]
    Field("SPEED", "m/s", 10.0, 22.0, 1),     # [ASSUMED]
    Field("RPM", "", 3000, 7500, 0),          # [ASSUMED]
    Field("VIBE", "m/s/s", 3.0, 25.0, 1),     # below 30 m/s/s [AP-VIBE]
    Field("RSSI", "dBm", -85, -60, 0),        # far above -121 dBm sensitivity [AP-SIK]
    Field("PKT_LOSS", "%", 0, 5, 0),          # [ASSUMED]
    Field("WIND", "m/s", 0.0, 8.0, 1),        # [ASSUMED]
)

# Quick lookup by field name, e.g. NORMAL_BY_NAME["ALT"].
NORMAL_BY_NAME: dict[str, Field] = {field.name: field for field in NORMAL_FIELDS}


EVENTS: tuple[Event, ...] = (
    # ---------------- Power ----------------
    Event(
        code="BAT_LOW",
        severity=WARNING,
        # Below BATT_LOW_VOLT 10.5 V [AP-BATT], not yet below the critical 9.9 V.
        fields=(Field("BAT_VOLT", "V", 9.9, 10.49, 2),),
        templates=(
            "BATARYA DÜŞÜK: Gerilim {BAT_VOLT}V. Eve dönüş (RTH) başlatıldı.",
            "Batarya gerilimi {BAT_VOLT}V seviyesine indi; araç kalkış noktasına dönüyor.",
            "UYARI: Batarya {BAT_VOLT}V. Düşük batarya güvenlik modu devrede, araç geri dönüyor.",
            "Düşük batarya uyarısı: gerilim {BAT_VOLT}V, görev yarıda kesilerek dönüş başlatıldı.",
        ),
        no_value_templates=(
            "BATARYA DÜŞÜK: Batarya gerilimi düşük. Eve dönüş (RTH) başlatıldı.",
            "Batarya gerilimi düşük seviyeye indi; araç kalkış noktasına dönüyor.",
            "UYARI: Batarya düşük. Düşük batarya güvenlik modu devrede, araç geri dönüyor.",
            "Düşük batarya uyarısı: görev yarıda kesilerek dönüş başlatıldı.",
        ),
    ),
    Event(
        code="BAT_CRIT",
        severity=CRITICAL,
        # Below 3.3 V per cell x 3 cells = 9.9 V [AP-TUNE]; ArduPilot has no default
        # critical voltage (BATT_CRT_VOLT = 0), so this level is our choice.
        fields=(Field("BAT_VOLT", "V", 8.5, 9.89, 2),),
        templates=(
            "BATARYA KRİTİK: Gerilim {BAT_VOLT}V seviyesine düştü. Sistem acil iniş protokolünü başlattı.",
            "Kritik batarya seviyesi: {BAT_VOLT}V. Araç bulunduğu yere acil iniş yapıyor.",
            "Batarya gerilimi {BAT_VOLT}V ile kritik eşiğin altında; acil iniş devreye alındı.",
            "KRİTİK: Batarya {BAT_VOLT}V. Görev iptal edildi, araç hemen iniyor.",
        ),
        no_value_templates=(
            "BATARYA KRİTİK: Gerilim kritik seviyeye düştü. Sistem acil iniş protokolünü başlattı.",
            "Kritik batarya seviyesi: araç bulunduğu yere acil iniş yapıyor.",
            "Batarya gerilimi kritik eşiğin altında; acil iniş devreye alındı.",
            "KRİTİK: Batarya bitmek üzere. Görev iptal edildi, araç hemen iniyor.",
        ),
    ),
    Event(
        code="CURR_HIGH",
        severity=WARNING,
        fields=(Field("CURR", "A", 35.0, 60.0, 1),),  # [ASSUMED] 35 A continuous limit
        templates=(
            "YÜKSEK AKIM: Çekilen akım {CURR}A. Güç sistemi aşırı yük altında.",
            "Akım tüketimi {CURR}A ile normalin üzerinde; motorlar zorlanıyor olabilir.",
            "UYARI: Akım {CURR}A. Batarya hızlı tükenebilir.",
            "Güç hattında {CURR}A yüksek akım ölçüldü, yük azaltılmalı.",
        ),
        no_value_templates=(
            "YÜKSEK AKIM: Çekilen akım çok yüksek. Güç sistemi aşırı yük altında.",
            "Akım tüketimi normalin üzerinde; motorlar zorlanıyor olabilir.",
            "UYARI: Akım yüksek. Batarya hızlı tükenebilir.",
            "Güç hattında yüksek akım ölçüldü, yük azaltılmalı.",
        ),
    ),
    # ---------------- Thermal ----------------
    Event(
        code="TEMP_HIGH",
        severity=CRITICAL,
        fields=(Field("TEMP_CPU", "°C", 81.0, 98.0, 1),),  # [ASSUMED] throttling at 80 °C
        templates=(
            "ISI ALARMI: İşlemci sıcaklığı {TEMP_CPU}°C. Soğutma fanları tam güce alındı.",
            "İşlemci {TEMP_CPU}°C ile aşırı ısındı; performans düşürülerek soğutma başlatıldı.",
            "KRİTİK: İşlemci sıcaklığı {TEMP_CPU}°C. Termal koruma devrede.",
            "Aşırı ısınma tespit edildi: işlemci {TEMP_CPU}°C seviyesinde.",
        ),
        no_value_templates=(
            "ISI ALARMI: İşlemci sıcaklığı çok yüksek. Soğutma fanları tam güce alındı.",
            "İşlemci aşırı ısındı; performans düşürülerek soğutma başlatıldı.",
            "KRİTİK: İşlemci aşırı sıcak. Termal koruma devrede.",
            "Aşırı ısınma tespit edildi: işlemci sıcaklığı sınırın üzerinde.",
        ),
    ),
    Event(
        code="MOT_TEMP",
        severity=WARNING,
        fields=(Field("TEMP_MOT", "°C", 90.0, 130.0, 1),),  # [ASSUMED] 90 °C motor limit
        templates=(
            "MOTOR ISINMASI: Motor sıcaklığı {TEMP_MOT}°C. Gaz komutu sınırlandırıldı.",
            "Motor {TEMP_MOT}°C ile güvenli sıcaklığın üzerinde çalışıyor.",
            "UYARI: Motor sıcaklığı {TEMP_MOT}°C. Soğuması için yük azaltılmalı.",
            "Motor sargılarında {TEMP_MOT}°C sıcaklık ölçüldü, aşırı ısınma riski var.",
        ),
        no_value_templates=(
            "MOTOR ISINMASI: Motor sıcaklığı çok yüksek. Gaz komutu sınırlandırıldı.",
            "Motor güvenli sıcaklığın üzerinde çalışıyor.",
            "UYARI: Motor aşırı ısındı. Soğuması için yük azaltılmalı.",
            "Motor sargılarında aşırı ısınma riski var.",
        ),
    ),
    # ---------------- Navigation ----------------
    Event(
        code="GPS_LOST",
        severity=CRITICAL,
        # Fewer than 4 satellites give no 3D fix; EKF3 needs at least 6 [AP-EKFGPS].
        fields=(Field("GPS_SAT", "", 0, 3, 0),),
        templates=(
            "GPS KAYBI: Kilitli uydu sayısı {GPS_SAT}. Konum kilidi kayboldu, GPS güvenlik modu devrede.",
            "Yalnızca {GPS_SAT} uyduya kilitlenilebildi; konum bilgisi güvenilir değil.",
            "KRİTİK: GPS sinyali kayboldu, uydu sayısı {GPS_SAT}. Araç konum tutamıyor.",
            "Uydu sayısı {GPS_SAT} seviyesine düştü, GPS konumu kullanılamıyor.",
        ),
        no_value_templates=(
            "GPS KAYBI: Konum kilidi kayboldu, GPS güvenlik modu devrede.",
            "Yeterli uyduya kilitlenilemedi; konum bilgisi güvenilir değil.",
            "KRİTİK: GPS sinyali kayboldu. Araç konum tutamıyor.",
            "GPS konumu kullanılamıyor, uydu bağlantısı kesildi.",
        ),
    ),
    Event(
        code="GPS_WEAK",
        severity=WARNING,
        fields=(Field("HDOP", "", 2.6, 6.0, 1),),  # above HDOP 2.5 [AP-EKFGPS]
        templates=(
            "ZAYIF GPS: HDOP değeri {HDOP}. Konum doğruluğu düştü.",
            "GPS hassasiyeti azaldı (HDOP {HDOP}); konum hatası artabilir.",
            "UYARI: HDOP {HDOP}. Hassas manevralardan kaçınılmalı.",
            "Yatay konum doğruluğu zayıf, HDOP {HDOP} olarak ölçüldü.",
        ),
        no_value_templates=(
            "ZAYIF GPS: Konum doğruluğu düştü.",
            "GPS hassasiyeti azaldı; konum hatası artabilir.",
            "UYARI: GPS zayıf. Hassas manevralardan kaçınılmalı.",
            "Yatay konum doğruluğu zayıf.",
        ),
    ),
    Event(
        code="EKF_FAIL",
        severity=CRITICAL,
        fields=(Field("EKF_VAR", "", 0.81, 1.5, 2),),  # above FS_EKF_THRESH 0.8 -> Land [AP-EKF]
        templates=(
            "EKF HATASI: Kestirim varyansı {EKF_VAR} ile eşiğin üzerinde. Araç iniş moduna geçti.",
            "Navigasyon filtresi (EKF) varyansı {EKF_VAR}; konum tahmini güvenilmez olduğu için iniş başlatıldı.",
            "KRİTİK: EKF varyansı {EKF_VAR}. EKF güvenlik modu devrede, araç iniyor.",
            "Konum ve hız tahmininde yüksek belirsizlik ({EKF_VAR}) tespit edildi, araç inişe geçti.",
        ),
        no_value_templates=(
            "EKF HATASI: Kestirim varyansı eşiğin üzerinde. Araç iniş moduna geçti.",
            "Navigasyon filtresi (EKF) güvenilmez; konum tahmini bozulduğu için iniş başlatıldı.",
            "KRİTİK: EKF varyansı yüksek. EKF güvenlik modu devrede, araç iniyor.",
            "Konum ve hız tahmininde yüksek belirsizlik tespit edildi, araç inişe geçti.",
        ),
    ),
    Event(
        code="COMPASS_ERR",
        severity=WARNING,
        fields=(Field("MAG_DIFF", "°", 61, 150, 0),),  # above 60 degrees [AP-COMPASS]
        templates=(
            "PUSULA HATASI: Pusulalar arasındaki yön farkı {MAG_DIFF}°. Yön bilgisi güvenilir değil.",
            "İki pusula {MAG_DIFF}° farklı yön gösteriyor; manyetik parazit olabilir.",
            "UYARI: Pusula tutarsızlığı {MAG_DIFF}°. Pusula kalibrasyonu gerekebilir.",
            "Pusula ölçümleri birbirini tutmuyor, aradaki fark {MAG_DIFF}°.",
        ),
        no_value_templates=(
            "PUSULA HATASI: Pusulalar farklı yön gösteriyor. Yön bilgisi güvenilir değil.",
            "İki pusula birbirinden farklı yön gösteriyor; manyetik parazit olabilir.",
            "UYARI: Pusula tutarsızlığı. Pusula kalibrasyonu gerekebilir.",
            "Pusula ölçümleri birbirini tutmuyor.",
        ),
    ),
    # ---------------- Flight ----------------
    Event(
        code="ALT_LOW",
        severity=WARNING,
        fields=(Field("ALT", "m", 10, 85, 0),),  # [ASSUMED] 90 m minimum safe altitude
        templates=(
            "ALÇAK İRTİFA UYARISI: İrtifa {ALT}m. Araç kritik irtifa eşiğinin altında seyrediyor.",
            "Araç {ALT}m irtifaya indi; güvenli uçuş yüksekliğinin altında.",
            "UYARI: İrtifa {ALT}m. Tırmanış önerilir.",
            "İrtifa {ALT}m seviyesine düştü, araziye çarpma riski var.",
        ),
        no_value_templates=(
            "ALÇAK İRTİFA UYARISI: Araç kritik irtifa eşiğinin altında seyrediyor.",
            "Araç güvenli uçuş yüksekliğinin altına indi.",
            "UYARI: İrtifa düşük. Tırmanış önerilir.",
            "İrtifa çok düştü, araziye çarpma riski var.",
        ),
    ),
    Event(
        code="ALT_HIGH",
        severity=WARNING,
        fields=(Field("ALT", "m", 401, 3000, 0),),  # 400 m ceiling [AP-FENCE], value [ASSUMED]
        templates=(
            "İRTİFA TAVANI AŞILDI: İrtifa {ALT}m. İzin verilen azami yüksekliğin üzerinde.",
            "Araç {ALT}m ile irtifa sınırını geçti; alçalma başlatılmalı.",
            "UYARI: İrtifa {ALT}m. Coğrafi sınır (geofence) tavanı aşıldı.",
            "Azami irtifa ihlali: araç {ALT}m yükseklikte.",
        ),
        no_value_templates=(
            "İRTİFA TAVANI AŞILDI: Araç izin verilen azami yüksekliğin üzerinde.",
            "Araç irtifa sınırını geçti; alçalma başlatılmalı.",
            "UYARI: İrtifa çok yüksek. Coğrafi sınır (geofence) tavanı aşıldı.",
            "Azami irtifa ihlali: araç izin verilenden yüksekte.",
        ),
    ),
    Event(
        code="SPD_HIGH",
        severity=WARNING,
        fields=(Field("SPEED", "m/s", 28.0, 40.0, 1),),  # [ASSUMED] 27 m/s maximum speed
        templates=(
            "AŞIRI HIZ: Hava hızı {SPEED}m/s. Yapısal sınırlara yaklaşılıyor.",
            "Araç {SPEED}m/s ile azami hızın üzerinde seyrediyor.",
            "UYARI: Hız {SPEED}m/s. Gaz azaltılmalı.",
            "Hız sınırı aşıldı, ölçülen hız {SPEED}m/s.",
        ),
        no_value_templates=(
            "AŞIRI HIZ: Hava hızı çok yüksek. Yapısal sınırlara yaklaşılıyor.",
            "Araç azami hızın üzerinde seyrediyor.",
            "UYARI: Hız çok yüksek. Gaz azaltılmalı.",
            "Hız sınırı aşıldı.",
        ),
    ),
    # ---------------- Propulsion ----------------
    Event(
        code="MOT_STALL",
        severity=CRITICAL,
        fields=(Field("RPM", "", 0, 400, 0),),  # [ASSUMED] motor commanded but nearly stopped
        templates=(
            "MOTOR ARIZASI: Motor devri {RPM} RPM seviyesine düştü. Motor blokajı şüphesi mevcut.",
            "Motor {RPM} RPM ile neredeyse durdu; itki kaybı yaşanıyor.",
            "KRİTİK: Motor devri {RPM} RPM. Acil iniş gerekebilir.",
            "Motor durması tespit edildi, devir {RPM} RPM.",
        ),
        no_value_templates=(
            "MOTOR ARIZASI: Motor devri çok düştü. Motor blokajı şüphesi mevcut.",
            "Motor neredeyse durdu; itki kaybı yaşanıyor.",
            "KRİTİK: Motor durdu. Acil iniş gerekebilir.",
            "Motor durması tespit edildi.",
        ),
    ),
    Event(
        code="VIBE_HIGH",
        severity=WARNING,
        fields=(Field("VIBE", "m/s/s", 31.0, 90.0, 1),),  # above 30 m/s/s [AP-VIBE]
        templates=(
            "YÜKSEK TİTREŞİM: Titreşim seviyesi {VIBE}m/s². Sensör ölçümleri bozulabilir.",
            "Gövdede {VIBE}m/s² titreşim ölçüldü; pervane dengesizliği olabilir.",
            "UYARI: Titreşim {VIBE}m/s². Pervane ve motor bağlantıları kontrol edilmeli.",
            "Titreşim {VIBE}m/s² ile güvenli sınırın üzerinde.",
        ),
        no_value_templates=(
            "YÜKSEK TİTREŞİM: Titreşim seviyesi çok yüksek. Sensör ölçümleri bozulabilir.",
            "Gövdede yüksek titreşim ölçüldü; pervane dengesizliği olabilir.",
            "UYARI: Titreşim yüksek. Pervane ve motor bağlantıları kontrol edilmeli.",
            "Titreşim güvenli sınırın üzerinde.",
        ),
    ),
    # ---------------- Communication ----------------
    Event(
        code="COMM_FAIL",
        severity=CRITICAL,
        fields=(Field("RSSI", "dBm", -120, -105, 0),),  # near -121 dBm sensitivity [AP-SIK]
        templates=(
            "SİNYAL KESİNTİSİ: RSSI {RSSI}dBm. Yer istasyonu bağlantısı koptu, otonom seyir devrede.",
            "Sinyal gücü {RSSI}dBm seviyesine düştü; yer istasyonu ile iletişim kesildi.",
            "KRİTİK: Bağlantı kaybı, RSSI {RSSI}dBm. Araç otonom moda geçti.",
            "Yer istasyonu ile haberleşme kesildi, sinyal gücü {RSSI}dBm.",
        ),
        no_value_templates=(
            "SİNYAL KESİNTİSİ: Yer istasyonu bağlantısı koptu, otonom seyir devrede.",
            "Sinyal gücü çok düştü; yer istasyonu ile iletişim kesildi.",
            "KRİTİK: Bağlantı kaybı. Araç otonom moda geçti.",
            "Yer istasyonu ile haberleşme kesildi.",
        ),
    ),
    Event(
        code="LINK_DEGR",
        severity=WARNING,
        fields=(Field("PKT_LOSS", "%", 15, 60, 0),),  # [ASSUMED] 15 % packet loss limit
        templates=(
            "BAĞLANTI ZAYIF: Paket kaybı %{PKT_LOSS}. Telemetri verisi gecikmeli gelebilir.",
            "Veri bağlantısında %{PKT_LOSS} paket kaybı var; komutlar gecikebilir.",
            "UYARI: Paket kaybı %{PKT_LOSS}. Bağlantı kalitesi düşüyor.",
            "Haberleşme kalitesi azaldı, kayıp paket oranı %{PKT_LOSS}.",
        ),
        no_value_templates=(
            "BAĞLANTI ZAYIF: Paket kaybı var. Telemetri verisi gecikmeli gelebilir.",
            "Veri bağlantısında paket kaybı var; komutlar gecikebilir.",
            "UYARI: Paket kaybı yüksek. Bağlantı kalitesi düşüyor.",
            "Haberleşme kalitesi azaldı, paketler kayboluyor.",
        ),
    ),
    # ---------------- Environment ----------------
    Event(
        code="WIND_HIGH",
        severity=WARNING,
        fields=(Field("WIND", "m/s", 12.0, 25.0, 1),),  # [ASSUMED] 12 m/s wind limit
        templates=(
            "KUVVETLİ RÜZGAR: Rüzgar hızı {WIND}m/s. Araç rotasından sapabilir.",
            "Ölçülen rüzgar {WIND}m/s; uçuş kararlılığı etkileniyor.",
            "UYARI: Rüzgar {WIND}m/s. Enerji tüketimi artacak.",
            "Rüzgar hızı {WIND}m/s ile güvenli uçuş sınırına yaklaştı.",
        ),
        no_value_templates=(
            "KUVVETLİ RÜZGAR: Rüzgar çok kuvvetli. Araç rotasından sapabilir.",
            "Kuvvetli rüzgar ölçüldü; uçuş kararlılığı etkileniyor.",
            "UYARI: Rüzgar kuvvetli. Enerji tüketimi artacak.",
            "Rüzgar hızı güvenli uçuş sınırına yaklaştı.",
        ),
    ),
    # ---------------- Normal ----------------
    Event(
        code="SYS_OK",
        severity=INFO,
        fields=(NORMAL_BY_NAME["BAT_VOLT"], NORMAL_BY_NAME["ALT"], NORMAL_BY_NAME["GPS_SAT"]),
        templates=(
            "SİSTEM NORMAL: Batarya {BAT_VOLT}V, irtifa {ALT}m, {GPS_SAT} uydu kilitli. Telemetri değerleri nominal.",
            "Tüm sistemler normal çalışıyor; batarya {BAT_VOLT}V, irtifa {ALT}m, uydu sayısı {GPS_SAT}.",
            "BİLGİ: Batarya {BAT_VOLT}V, irtifa {ALT}m ve {GPS_SAT} uydu ile uçuş nominal.",
            "Rutin durum raporu: batarya {BAT_VOLT}V, {ALT}m irtifa, {GPS_SAT} uydu. Herhangi bir sorun yok.",
        ),
    ),
    # only normal values, but not the three fields of a full status line
    Event(
        code="VALUES_OK",
        severity=INFO,
        fields=(),
        templates=(
            "DEĞERLER NORMAL: Kayıttaki tüm sensör değerleri normal aralıkta.",
            "Kayıttaki sensör değerlerinde sorun yok; hepsi normal aralıkta.",
            "BİLGİ: Okunan tüm değerler normal sınırlar içinde.",
            "Arıza belirtisi yok, kayıttaki değerler beklenen aralıkta.",
        ),
        log_code="SYS_OK",
    ),
)

# Quick lookup by event code, e.g. EVENTS_BY_CODE["BAT_CRIT"].
EVENTS_BY_CODE: dict[str, Event] = {event.code: event for event in EVENTS}


def _overlaps(a: Field, b: Field) -> bool:
    """True if the value ranges of two fields share at least one value."""
    return a.low <= b.high and b.low <= a.high


def validate_events() -> None:
    """Raise ValueError if a template uses wrong placeholders or extra digits,
    if two ranges of the same field overlap, or if a template without values is
    missing, has a number or is part of another template."""
    import string

    all_templates = [t for event in EVENTS for t in event.templates + event.no_value_templates]
    if len(set(all_templates)) != len(all_templates):
        raise ValueError("duplicate template")
    for event in EVENTS:
        expected = {field.name for field in event.fields}
        if (event.severity != INFO) != bool(event.no_value_templates):
            raise ValueError(f"{event.code}: faults and warnings, and only they, need templates without values")
        for template in event.no_value_templates:
            if "{" in template or any(char in "0123456789" for char in template):
                raise ValueError(f"{event.code}: a template without values contains a value or a digit")
            # the evaluation finds the events of an output by searching for their templates
            if any(template in other for other in all_templates if other != template):
                raise ValueError(f"{event.code}: {template!r} is part of another template")
        for template in event.templates:
            # Formatter().parse yields (literal_text, field_name, format_spec, conversion)
            parts = list(string.Formatter().parse(template))
            used = {name for _, name, _, _ in parts if name}
            if used != expected:
                raise ValueError(f"{event.code}: template uses {sorted(used)}, expected {sorted(expected)}")
            literal_text = "".join(text for text, _, _, _ in parts)
            if any(char in "0123456789" for char in literal_text):
                raise ValueError(f"{event.code}: template contains a digit that is not a placeholder")

        for field in event.fields:
            normal = NORMAL_BY_NAME.get(field.name)
            if normal is None or normal.unit != field.unit:
                raise ValueError(f"{event.code}: field {field.name} has no normal range with unit {field.unit!r}")
            if event.severity != INFO and _overlaps(field, normal):
                raise ValueError(f"{event.code}: {field.name} range overlaps its normal range")

    abnormal = [(event.code, field) for event in EVENTS if event.severity != INFO for field in event.fields]
    for i, (code_a, field_a) in enumerate(abnormal):
        for code_b, field_b in abnormal[i + 1:]:
            if field_a.name == field_b.name and _overlaps(field_a, field_b):
                raise ValueError(f"{code_a} and {code_b}: {field_a.name} ranges overlap")


if __name__ == "__main__":
    validate_events()
    print(f"{len(EVENTS)} events, {sum(len(e.templates) for e in EVENTS)} templates with values, "
          f"{sum(len(e.no_value_templates) for e in EVENTS)} without values, "
          f"{len(NORMAL_FIELDS)} sensor fields: all checks passed.")
