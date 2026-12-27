# Defence-GPT: İHA telemetri loglarını Türkçe açıklayan küçük bir GPT

[![Canlı demo](https://img.shields.io/badge/canl%C4%B1%20demo-taray%C4%B1c%C4%B1n%C4%B1zda-1a5fb4)](https://eyyupkln.github.io/Defence-GPT/)
[![testler](https://github.com/eyyupkln/Defence-GPT/actions/workflows/tests.yml/badge.svg)](https://github.com/eyyupkln/Defence-GPT/actions/workflows/tests.yml)
[![Hugging Face modeli](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-model-ffd21e)](https://huggingface.co/eyyupkln/defence-gpt)
![PyTorch 2.14](https://img.shields.io/badge/PyTorch-2.14-ee4c2c)
![Lisans: MIT](https://img.shields.io/badge/lisans-MIT-green)

[English](README.md) · **Türkçe**

İHA'lar durumlarını kısa kodlar ve sayılarla bildirir: `[BAT_CRIT] BAT_VOLT=9.2V | TS:14:45:22`. Defence-GPT, böyle bir
satırı sayılarını koruyarak anlaşılır bir Türkçe cümleye çeviriyor. Kendi tokenizer'ıyla **sıfırdan eğitilmiş**, 4,3
milyon parametreli, decoder-only bir Transformer modeli. Eğitimi, bir dizüstü bilgisayarın ekran kartında 14 dakika
sürdü.

**[Tarayıcınızda deneyin](https://eyyupkln.github.io/Defence-GPT/)**: sayfa modelin kendisini çalıştırıyor, okuduğu ve
yazdığı token'ları da gösteriyor.

<p align="center"><a href="https://eyyupkln.github.io/Defence-GPT/"><img src="docs/preview.jpg" width="860" alt="Web sayfası: bir log satırı, önem derecesiyle birlikte Türkçe açıklaması ve modelin okuyup yazdığı token'lar"></a></p>

- **Hiç görmediği biçimleri de okuyabiliyor.** Eğitimde hiç olmayan sekiz log biçiminde açıklamaların **%84,0**'ı
  birebir doğru. Kural tabanlı ayrıştırıcı aynı satırlarda %0'da kalıyor.
- **Sunucu gerektirmiyor.** Model 17 MB'lık bir dosya; tarayıcı sekmesinde ya da sıradan bir işlemcide çalışıyor. Loglar
  bilgisayardan dışarı çıkmıyor.
- **Sayılarını denetliyor.** Logda olmayan bir sayı içeren açıklamaya uyarı ekleniyor.

## Örnekler

| Ham log | Modelin yazdığı |
|---|---|
| `[BAT_CRIT] BAT_VOLT=9.2V \| TS:14:45:22` | Kritik batarya seviyesi: 9.2V. Araç bulunduğu yere acil iniş yapıyor. |
| `RPM=6100 BAT_VOLT=10.3V VIBE=72.5m/s/s`<br>(olay kodu yok, iki arıza da değerlerden bulunuyor) | UYARI: Titreşim 72.5m/s². Pervane ve motor bağlantıları kontrol edilmeli. Batarya gerilimi 10.3V seviyesine indi; araç kalkış noktasına dönüyor. |
| `battery voltage is 10.3 V; altitude is 140 m`<br>(eğitimde hiç olmayan bir biçim) | UYARI: Batarya 10.3V. Düşük batarya güvenlik modu devrede, araç geri dönüyor. |

## Sonuçlar

Bir açıklama ancak geçerli açıklamalardan biriyle, sayıları dahil, birebir aynıysa doğru sayılıyor.

| Veri | Satır | Kural tabanlı ayrıştırıcı | Defence-GPT |
|---|---:|---:|---:|
| Test verisi, eğitimdeki biçimler | 5.268 | %100 | **%99,5** |
| Eğitimde hiç olmayan sekiz biçim | 8 × 200 | %0 | **%84,0** |
| Dış test: on yeni log biçimi, bilinen olaylar | 46 | %0 | **%56,5** |
| Dış test: bilinen bir olayı anlatan ArduPilot mesajları | 13 | %0 | **%53,8** |
| Dış test: diğer ArduPilot mesajları, doğru cevap "tanımsız" | 180 | %100 | %80,6 |

Ayrıştırıcı, veriyi üreten sınırları bildiği için test verisini eksiksiz çözüyor ama başka hiçbir biçimi okuyamıyor.
Sekiz biçimin sonuçlarını eğitimi iyileştirmek için kullandım, yani bunlar bir geliştirme kümesi. Dış test, son modelle
yalnızca bir kez çalıştırıldı.

**Sınırları**

- Eğitim verisi sentetik: 3S bataryalı, küçük bir elektrikli İHA'yı, 17 arıza ve uyarıyı ve bir satırda en fazla iki
  olayı kapsıyor.
- En çok, tanımadığı mesajlarda yanılıyor: ilgisiz 180 ArduPilot mesajının 35'ini bilinen bir olay gibi açıkladı.
- Uyarılar birçok şüpheli açıklamayı işaretliyor ama her yanlışı yakalamıyor. Defence-GPT bir okuma yardımcısı, güvenlik
  sistemi değil: esas olan her zaman ham log.

## Çalıştırma

[Web sayfası](https://eyyupkln.github.io/Defence-GPT/) için kurulum gerekmiyor. Bu depodaki uygulama ise PyTorch ile
çok sayıda satırı bir arada açıklıyor. Python 3.11 ya da daha yeni bir sürüm yetiyor, ekran kartı gerekmiyor:

```bash
git clone https://github.com/eyyupkln/Defence-GPT.git
cd Defence-GPT
python -m venv .venv
.venv\Scripts\activate        # Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m app.app
```

Uygulama ilk açılışta modeli [Hugging Face](https://huggingface.co/eyyupkln/defence-gpt)'ten indiriyor. Ardından
yazdığı adresi açmanız yeterli (genelde http://127.0.0.1:7860).

## Nasıl çalışıyor?

1. **Veri.** 17 arıza ve uyarının sınır değerlerinden 60 bin sentetik log üretiliyor. Sınırların yaklaşık yarısı
   ArduPilot dokümanlarına ve kaynak koduna dayanıyor, kalanlar varsayım olarak işaretli.
2. **Temizlik.** Loglara yarım satır, bozuk Türkçe karakter ve yanlış etiket gibi hatalar bilerek ekleniyor, sonra yedi
   adımda temizleniyor. Hatalar bilindiği için temizlik ölçülebiliyor: kararların %99,7'si doğru.
3. **Bölme.** Geriye kalan 55.023 kayıttan aynı olayı ve aynı değerleri taşıyanlar hep aynı bölümde kalıyor.
4. **Model.** Rakamlar hiç birleştirilmediği için sayılar rakam rakam kopyalanıyor. 4 katmanlı Transformer
   `<LOG> log <SEP> açıklama <END>` dizisini öğreniyor, kayıp yalnızca açıklamada hesaplanıyor.
5. **Eğitim.** Her epoch'ta logların yaklaşık %60'ı rastgele biçimlerde yeniden yazılıyor. Görülmemiş sekiz biçimdeki
   başarı bu sayede %55,9'dan %84,0'a çıktı.
6. **Demo.** Web sayfası, hiçbir kütüphane kullanmayan sade JavaScript'ten oluşuyor ve PyTorch modeliyle aynı
   açıklamaları yazıyor. Yerel uygulama ise Gradio kullanıyor.

Bütün adımlar ve hata analizi [raporda](report/report.md), sonuçları yeniden üretme komutları
[İngilizce README](README.md#reproduce-the-results)'de.

## Lisans

Kod ve üretilen veri [MIT](LICENSE) lisanslı. `data/external/ardupilot_messages.csv` ve `results/external_outputs.csv`
[ArduPilot dokümanlarından](https://ardupilot.org/) alınmış mesajlar içeriyor (© ArduPilot Dev Team) ve
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) lisansıyla paylaşılıyor.
