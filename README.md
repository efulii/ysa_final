# YSA Final Projesi • Soru 3: Saatlik bisiklet talebi tahmini

**Öğrenci:** Elif Öztürk • **Öğrenci no:** `OgrenciNo` (klasör adını ve bu satırı teslimden önce güncelleyiniz)

UCI Bike Sharing `hour.csv` verisinde `cnt` değişkeni, saat *t* kapandığında elde bulunan geçmiş talep ile
bir saat sonrası (3A: 24 saatlik geçmiş, 3B: 168 saatlik geçmiş) ve 24 saat sonrası (3C: 168 saatlik geçmiş) için tahmin edilir.

## Klasör yapısı

| Yol | İçerik |
|---|---|
| `main.ipynb` | Tek başlangıç noktası: veri denetimi → EDA → 3A → temsilci seçimi → 3B/3C ve özellik deneyleri → test planını sabitleme → test → XAI → dayanıklılık → kararlılık → hata analizi → maliyet |
| `ysa3/` | Defterin çağırdığı modüller (`data`, `windows`, `models`, `experiments`, `metrics`, `eda`, `xai`, `analysis`) |
| `config.json` | Veri ayrımı, senaryolar, tohumlar, eğitim ayarları, model yapılandırmaları, hazır model checkpoint adları, XAI ve bozulma parametreleri |
| `requirements.txt` | Sınanan paket sürümleri |
| `results/` | Tüm sayısal çıktılar (CSV/JSON), aşağıdaki listeye bakınız |
| `figures/` | EDA, XAI, hata analizi ve eğitim eğrisi şekilleri |
| `models/` | Temsilci modellerin ortanca tohumlu ağırlıkları (`.pt`, `.joblib`) ve `KAYIT.json` (ölçek parametreleri) |
| `Rapor_taslak.md`, `Rapor_taslak.docx` | Türkçe rapor taslağı (Rapor.pdf'e dönüştürülecek) |

## Çalıştırma

1. Veriyi indiriniz: <https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset> → zip içindeki `hour.csv` dosyasını `data/hour.csv` olarak koyunuz.
   Veri arşivi teslim paketine ve açık depoya konmaz.
2. `pip install -r requirements.txt`
3. `jupyter nbconvert --to notebook --execute main.ipynb --output main.ipynb` ya da defteri baştan sona çalıştırınız.

Eğitilen modeller `models/cache/` altında önbelleğe alınır; defter yeniden çalıştırıldığında aynı koşular yeniden eğitilmez.
Sıfırdan sınamak için `models/cache/` klasörünü siliniz (temiz oturum sınaması böyle yapıldı).

### Hazır modeller (TabPFN v2, TabICL v2, Chronos-2)

Ağırlıklar ilk kullanımda Hugging Face'ten indirilir. Bu paket hazırlanırken kullanılan ortam `huggingface.co`'ya erişemediği için
bu üç model **çalıştırılamadı**; nedenleri `results/calistirilamayan_modeller.csv` dosyasındadır. Kod hazırdır: internet erişimi olan
bir ortamda (ör. Google Colab, tercihen GPU) defter bu modelleri otomatik olarak çalıştırır, 3A'daki güncel grup temsilcisini
doğrulama MAE'sine göre yeniden seçer ve tüm tabloları yeniden üretir. Bu durumda rapordaki sayıların ve yorumların güncellenmesi gerekir.

| Model | Paket ve sürüm | Checkpoint | Bağlam |
|---|---|---|---|
| TabPFN v2 (regresyon) | `tabpfn==10.5.0`, `ModelVersion.V2` | `Prior-Labs/TabPFN-v2-reg` / `tabpfn-v2-regressor.ckpt` | En son 10.000 eğitim penceresi (sınır); klasik temsilci aynı satırlarla da eğitilir |
| TabICL v2 (regresyon) | `tabicl==2.2.1` | `tabicl-regressor-v2-20260212.ckpt` | En son 10.000 eğitim penceresi |
| Chronos-2 | `chronos-forecasting==3.0.0` | `amazon/chronos-2` | Yalnız *W* saatlik pencere (t'de biter), 0,5 niceliği (medyan), 3C'de 24. adım |

## Ortam, süre ve tohumlar

* Donanım: Intel Xeon @ 2,10 GHz, 4 çekirdek, 15 GB RAM, GPU yok. Python 3.13. Ayrıntı: `results/ortam.json`.
* Temiz oturumda tam çalıştırma süresi: **yaklaşık 60–70 dakika** (4 çekirdekli CPU, GPU yok; önbellekteki modellerle yeniden çalıştırma yaklaşık 3 dakika).
* Stokastik modeller (Random Forest, MLP, 1D-CNN, LSTM, GRU, KAN) 42, 123 ve 2026 tohumlarıyla; Python, NumPy ve PyTorch tohumları birlikte ayarlanır.
  Deterministik modeller (Linear Regression, SVR, referanslar) bir kez çalışır. XAI hedef seçimi ve bozulmalar tohum 2026 ile yapılır.

## Önemli çıktılar (`results/`)

| Dosya | İçerik |
|---|---|
| `zaman_indeksi.csv`, `eksik_saatler.csv` | 17.544 saatlik düzenli indeks, eksiklik bayrağı, 165 eksik saat |
| `pencereler_3A/3B/3C.csv` | Her örnek için grup, pencere başı, tahmin anı (*t*), hedef zamanı |
| `ortak_hedefler_*.csv` | Senaryo karşılaştırmasında kullanılan ortak 2.185 doğrulama / 2.145 test hedefi |
| `sizinti_denetimi.csv` | Sızıntı kontrol listesi ve yardımcı defterle birebir karşılaştırma |
| `secim_3A.json` | Doğrulama MAE'sine göre temsilci seçimi (test açılmadan) |
| `test_plani.json` | Testten önce sabitlenen plan, XAI hedefleri, parametreler ve ağırlık SHA-256 özetleri |
| `tahminler_dogrulama.csv`, `tahminler_test.csv` | Her hedef için model, senaryo, tohum, tahmin anı, hedef zamanı, ufuk, gerçek değer, ham tahmin |
| `metrikler_*_kosu.csv`, `metrikler_ozet.csv`, `tohum_*.csv` | Koşu bazlı ve özet metrikler (MAE, RMSE, R², sMAPE, kazanç, negatif tahmin sayısı) |
| `senaryo_karsilastirma_ortak_hedefler.csv` | 3A–3B–3C karşılaştırması |
| `ozellik_deneyi_3B.csv`, `grup_cikarma_3B.csv` | Ham ve zenginleştirilmiş girdi; takvim/hareketli özet çıkarma |
| `xai_*.csv` | Blok kapatma ve rastgele kontrol, permütasyon, Integrated Gradients, SHAP |
| `dayaniklilik*.csv` | Eksik geçmiş ve gürültü sonuçları ve parametreleri |
| `donem_kararliligi.csv`, `dagilim_degisimi.csv` | Ay, gün tipi, yoğun saat kırılımları; medyan/IQR |
| `hata_*.csv/json` | En büyük beş hata, mevsimsel referansı geçemediği koşullar |
| `maliyet.csv`, `egitim_egrileri.csv` | Eğitim süresi, bellek, model boyutu, parametre, gecikme (medyan/p95); epoch eğrileri |

## Akademik sorumluluk ve yapay zekâ kullanımı

Bu projenin kodu ve rapor taslağı, Elif Öztürk'ün yönlendirmesi ve denetiminde **Anthropic'in Claude yapay zekâ asistanı** ile
birlikte hazırlanmıştır: Claude kodun yazımında, deneylerin çalıştırılmasında ve rapor taslağının hazırlanmasında kullanılmıştır;
deney tasarımı kararları yönergeye göre verilmiş, sonuçlar öğrenci tarafından gözden geçirilmiştir.
Dışarıdan alınan kod ve kaynaklar:

* Ders yardımcı defteri `Veri_Sizintisi_Kontrol.ipynb`, B bölümü: zaman çizelgesi fonksiyonu `main.ipynb` içinde aynen, karşılaştırma için.
* KAN katmanı: efficient-kan (Blealtan, MIT lisansı) B-spline tasarımından uyarlanmıştır (`ysa3/models.py`).
* Kütüphaneler: scikit-learn, PyTorch, statsmodels, shap, pandas, NumPy, matplotlib; hazır modeller için tabpfn, tabicl, chronos-forecasting.
* Veri: Fanaee-T, H. ve Gama, J. (2013), UCI Machine Learning Repository, Bike Sharing Dataset.
