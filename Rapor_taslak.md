---
title: "Saatlik Bisiklet Talebinin Derin Öğrenme ve Güncel Modellerle Tahmini: Pencere, Ufuk ve Açıklanabilirlik"
subtitle: "Yapay Sinir Ağları Yüksek Lisans Final Projesi • Soru 3"
author: "Elif Öztürk • Öğrenci no: OgrenciNo"
date: "2026–2027 Güz"
lang: tr
---

> **Taslak notu (teslimden önce silinecek):** Bu taslaktaki bütün sayılar `results/` klasöründeki dosyalardan otomatik
> alınmıştır. TabPFN v2, TabICL v2 ve Chronos-2 bu ortamda ağırlık indirilemediği için çalıştırılamadı. Bu modelleri Colab'da
> çalıştırırsanız 3A tablosu, güncel grup temsilcisi ve buna bağlı 3B/3C, XAI ve dayanıklılık sonuçları değişebilir; o durumda
> tablolar ve yorumlar güncellenmelidir. Öğrenci numarasını kapakta ve klasör adında doldurunuz.

# 1. Amaç

Bu çalışma UCI Bike Sharing veri setindeki saatlik kiralama sayısını (`cnt`), saat *t* kapandığında elde bulunan geçmiş talep
bilgisiyle tahmin eder. Üç senaryo karşılaştırılır: 3A (son 24 saat → *t*+1), 3B (son 168 saat → *t*+1) ve 3C (son 168 saat → *t*+24).
Amaç, (i) referans, klasik, sinir ağı ve güncel modellerin aynı protokolde adil karşılaştırılması, (ii) pencere uzunluğu ve tahmin
ufkunun etkisinin ortak hedef saatlerinde ölçülmesi, (iii) tahminin geçmişin hangi bölümüne dayandığının kontrollü müdahalelerle
sınanması ve (iv) sonuçların tohum, dönem, eksik veri ve gürültüye karşı kararlılığının ölçülmesidir. Ana ölçüt MAE'dir; tüm
model kararları yalnız doğrulama verisiyle verilmiş, test en sona bırakılmıştır.

# 2. Veri, zaman indeksi ve bölünme (3.1)

`hour.csv` 17.379 satırdan oluşur ve tekrar eden zaman damgası yoktur. `dteday + hr` ile kurulan düzenli saatlik indeks
1 Ocak 2011 00.00 – 31 Aralık 2012 23.00 aralığında 17.544 saattir; dolayısıyla **165 saat eksiktir**
(125 eğitim, 0 doğrulama, 40 test dönemi). En uzun eksik dizi
36 saattir (29 Ekim 01.00 – 30 Ekim 2012 12.00; Sandy kasırgası nedeniyle sistemin kapalı olduğu dönemle örtüşür).
Eksik kayıt talebin sıfır olduğunu göstermez: düzenli indekste boş bırakılmış, girdilerde yalnız geçmişten ileri doldurulmuş,
hedefi eksik saatler hiç puanlanmamıştır. Eksiklik kaydı `results/eksik_saatler.csv` ve `results/zaman_indeksi.csv` dosyalarındadır (Ek B).

| Grup | Hedef aralığı (iki uç dahil) | Ham gözlem | 3A örnek | 3B örnek | 3C örnek |
|---|---|---|---|---|---|
| Eğitim | 01.01.2011 – 30.06.2012 | 13.003 | 12.979 | 12.842 | 12.819 |
| Doğrulama | 01.07.2012 – 30.09.2012 | 2.208 | 2.208 | 2.208 | 2.185 |
| Test | 01.10.2012 – 31.12.2012 | 2.168 | 2.168 | 2.168 | 2.145 |

Örnek sayıları yönergedeki tabloyla ve ders yardımcı defterinin (B bölümü) ürettiği çizelgelerle **satır satır aynıdır**; bu
karşılaştırma `main.ipynb` içinde otomatik yapılır. Senaryolar karşılaştırılırken üçünde ortak olan 2.185 doğrulama ve 2.145 test
hedefi kullanılmıştır.

# 3. Keşifsel veri analizi (3.2)

Model kararlarını etkileyen tüm analizler yalnız eğitim döneminde (13.003 saat) yapılmıştır.

**Dağılım.** Eğitimde medyan 124, ortalama 167,7, standart sapma 160,8, Q1 35,
Q3 246 ve IQR 211 kiralamadır; en düşük 1, en yüksek 957. Dağılım sağa çarpıktır
(çarpıklık 1,29). Q3 + 1,5·IQR = 562,5 üst sınırını aşan 406 saat
(%3,1) vardır; bunların çoğu saat 17, 18 ve 8'dedir. Bu uç değerler ölçüm hatası değil işe gidiş-dönüş
tepeleridir; veriden çıkarılmamıştır.

![Eğitim dağılımı ve saate göre kutu grafiği](figures/eda_dagilim.png){width=72%}

**Profiller.** İş günlerinde sabah 8 ve akşam 17–18'de iki belirgin tepe, hafta sonu ve tatillerde ise öğleden sonraya yayılan tek
tepe vardır. Hafta günü ortalamaları birbirine yakındır (161,5–173,1); bu, günlük toplamdan çok gün içi şeklin gün tipine göre değiştiğini
gösterir. Aylık medyan 2011 Ocak'ta 47 iken 2012 Haziran'da
248'dur: güçlü bir yıllık mevsimsellik ve yıldan yıla büyüme birlikte görülür.

![Saat, gün tipi, tatil ve aya göre profiller](figures/eda_profiller.png){width=72%}

**Korelasyon.** Spearman korelasyonuna göre `cnt` en çok saat (0,514), sıcaklık
(0,430) ve nem (-0,348) ile ilişkilidir. Hedef saatin hava durumu tahmin
anında bilinmediği için girdiye alınmamıştır; ana girdi yönerge gereği yalnız geçmiş `cnt` dizisidir.

![Spearman korelasyon haritası](figures/eda_korelasyon.png){width=72%}

**Mevsimsellik, ACF/PACF ve ayrıştırma.** Doldurulmuş eğitim serisinde otokorelasyon gecikme 1'de 0,846,
24'te 0,809 ve 168'de 0,849'tür; 12. gecikmede negatiftir
(-0,141). Bu, güçlü günlük ve haftalık mevsimselliği gösterir. PACF ilk gecikmelerde ve 24'ün katlarında
anlamlı sıçramalar içerir. 24 saatlik toplamsal ayrıştırmada mevsimsel bileşenin genliği 404
kiralama, serinin varyansına oranı %50'dir; artık bileşenin standart sapması
88,2'dir.

![ACF ve PACF (168 gecikme)](figures/eda_acf_pacf.png){width=72%}

**ADF testi.** Sıfır hipotezi *H₀: seride birim kök vardır (seri durağan değildir)*, alternatif hipotez durağanlıktır. Saatlik eğitim
serisinde ADF istatistiği -6,84 (AIC ile 41 gecikme), p = 1.8e-09; %1 kritik değer
-3,43 olduğundan H₀ reddedilir. Ancak bu sonuç seriyi "her bakımdan durağan" yapmaz: aynı test günlük ortalamalarda
uygulandığında istatistik -1,62, p = 0,474 olup H₀ reddedilemez. Saatlik seride güçlü günlük
salınımın ortalamaya hızlı dönüşü testi domine etmektedir; Ek B'deki günlük seviye grafiğinde ise 2011'den 2012'ye belirgin bir büyüme ve yıllık
mevsimsellik görülür. Bu nedenle seri, deterministik gün içi mevsimsellik etrafında yavaş değişen bir seviyeye sahip, ortalaması ve
varyansı zamanla değişen bir seri olarak yorumlanmıştır. Modellerin girdisi her tahmin anında son gözlemleri içerdiğinden seviye
değişimi büyük ölçüde girdiyle taşınır; buna karşın test dönemindeki seviye eğitimdekinden yüksektir (bkz. Bölüm 9.2).

# 4. Yöntem

## 4.1 Pencereler, girdiler ve veri sızıntısının önlenmesi (3.3–3.4)

Pencere *t*−*W*+1 anında başlar, *t* anında biter; hedef *t*+*h*'dir. Grup hedef saatine göre seçilir ve değerlendirme döneminin ilk
saati *B* ise *t* ≥ *B*−1 koşulu aranır; bu yüzden 3C'de her yeni dönemin ilk 23 hedef saati atlanır. Gecikmeler satırlar üzerinden
değil düzenli saat indeksi üzerinden üretilmiştir. Tablo modelleri *W* sütunlu, sıralı ağlar *W* × 1 girdi alır. Z-skor parametreleri
(eğitim dönemi `cnt` ortalaması ve sapması; değerler `models/KAYIT.json` dosyasında)
yalnız eğitimde hesaplanmış; hedef de aynı parametrelerle ölçeklenmiş ve ölçümden önce geri çevrilmiştir. Hazır tablo modellerine
ham sayılar verilmiştir, çünkü kendi ölçeklemelerini yaparlar. Ham pencerelerde sabit sütun yoktur.

3B'de **zenginleştirilmiş girdi** = 168 ham gecikme + son 24 ve 168 saatin ortalama, medyan, standart sapma, minimum ve maksimumu
(10 sütun) + hedef saatin ve hafta gününün sinüs–kosinüs kodlaması (4 sütun) = 182 sütundur. y(t), y(t−1), y(t−23) ve y(t−167) ham
girdide zaten bulunduğundan kopyalanmamış, yalnız işaretlenmiştir. Hareketli özetler yalnız pencere içindeki geçmişten hesaplanır.

Sızıntı kontrolü (sayfa 21) otomatik denetimlerle ve sabitlenmiş dosyalarla belgelenmiştir:

| Ne zaman? | Kontrol | Sonuç / kanıt |
|---|--------|-----|
| Eğitimden önce | cnt'nin bileşenleri casual/registered ve instant çıkarıldı | geçti |
| Eğitimden önce | Grup hedef saatine göre; doğrulama/test için t ≥ B−1 | geçti |
| Eğitimden önce | Her pencerenin son gözlemi (t) hedeften (t+h) önce | geçti |
| Eğitimden önce | Eksik girdiler yalnız ileri dolduruldu; geriye doldurma/enterpolasyon yok | geçti |
| Eğitimden önce | Hedefi eksik saat puanlanmadı (hedefler yalnız gözlenen saatler) | geçti |
| Eğitimden önce | Z-skor ortalama/sapma yalnız eğitim dönemi cnt değerlerinden | geçti |
| Eğitimden önce | Gecikmeler satır değil saat indeksi üzerinden | geçti |
| Eğitimden önce | Hedef saatin hava durumu girdide yok (yalnız geçmiş cnt + takvim) | geçti |
| Eğitimden önce | 3C'de aradaki 23 saatin gerçek değerleri girdide yok (pencere t'de biter) | geçti |
| Eğitimden önce | Rastgele bölme yok; zaman sırası korundu | geçti |
| Eğitimden önce | Yardımcı defter çizelgesiyle birebir aynı | geçti |
| Testten önce | Temsilciler, tohumlar, XAI hedefleri, bozulma parametreleri, yoğun saat tanımı ve tüm ağırlıkların SHA-256 özetleri sabitlendi | `results/secim_3A.json`, `results/test_plani.json` (2026-12-18T13:39:49 UTC) |
| Testten önce | Özellik grubu çıkarma modelleri eğitim verisiyle kuruldu | `test_plani.json` → `grup_cikarma` |
| Testten sonra | İlk test tahminleri saklandı; sonuçlara bakarak model seçilmedi | `results/tahminler_test.csv` |
| Testten sonra | Değişiklik günlüğü: yalnız dayanıklılık kodundaki salt-okunur dizi hatası düzeltildi; model ve ayar değişmedi, test tahminleri aynı ağırlıklarla yeniden üretildi | Bölüm 11 |

## 4.2 Modeller ve öğrenme biçimleri (3.4–3.5)

| Grup | Model | Girdi biçimi | Öğrenme biçimi ve yapılandırma |
|--|---|---|----------|
| Referans | Son gözlem | y(t) | Öğrenme yok |
| Referans | Mevsimsel naïve | y(t+h−24) | Öğrenme yok; her senaryoda hedefin bir gün önceki değeri |
| Klasik | Linear Regression | *W* sütun (z) | En küçük kareler, kapalı çözüm |
| Klasik | SVR | *W* sütun (z) | RBF çekirdek, C = 1, ε = 0,1 (z ölçeğinde), γ = scale; dışbükey optimizasyon, destek vektörleri |
| Klasik | Random Forest | *W* sütun (z) | 200 regresyon ağacı, bootstrap + rastgele bölme; tahmin ağaç ortalaması |
| Sinir ağı | MLP | *W* vektör | *W*→128→64→1, ReLU |
| Sinir ağı | 1D-CNN | 1 × *W* dizi | İki blok: Conv1d(32, k = 3) + ReLU + MaxPool(2), Conv1d(64, k = 3) + ReLU + MaxPool(2); düzleştirme + Linear(1). Yerel desenleri ağırlık paylaşımıyla öğrenir, düzleştirme konum bilgisini korur |
| Sinir ağı | LSTM | *W* × 1 dizi | Tek katman, 64 gizli birim; son gizli durum → Linear(1). Kapılı hafıza, zamanda geri yayılım |
| Sinir ağı | GRU | *W* × 1 dizi | Tek katman, 64 gizli birim; son gizli durum → Linear(1) |
| Güncel | KAN | *W* vektör | [*W*, 16, 1]; her kenarda B-spline (ızgara 5, derece 3) + SiLU taban fonksiyonu, ara katmanda parametresiz LayerNorm; sıfırdan eğitildi |
| Güncel | TabPFN v2 | *W* sütun (ham) | Önceden eğitilmiş transformer; bağlamda en son ≤ 10.000 eğitim örneği ve etiketi; ağırlık güncellemesi yok |
| Güncel | TabICL v2 | *W* sütun (ham) | Bağlam içi öğrenme yapan tablo temel modeli; aynı bağlam kuralı |
| Güncel | Chronos-2 | *W* uzunluğunda tek değişkenli seri | Önceden eğitilmiş zaman serisi temel modeli, sıfır atış; bağlam *t*'de biter, 0,5 niceliği (medyan) alınır, 3C'de 24. adım |

**Ortak eğitim protokolü (öğrenilen sinir ağları ve KAN).** Tek sayısal çıkış, Adam, başlangıç öğrenme oranı 0,001, batch 64, MSE
kaybı, en çok 30 epoch; doğrulama MAE (orijinal birim) beş epoch iyileşmezse durulur ve en iyi kayda dönülür. Stokastik modeller
(Random Forest dahil) 42, 123 ve 2026 tohumlarıyla aynı bölünmede tekrarlanmış; Python, NumPy ve PyTorch tohumları birlikte
ayarlanmıştır. Deterministik modeller (Linear Regression, SVR, referanslar) bir kez çalıştırılmıştır; tek koşudan standart sapma
üretilmemiştir. XAI ve bozulma analizlerinde doğrulama MAE'si ortanca olan koşu kullanılmıştır (3B'de: 3B_RandomForest_ham_s2026, 3B_GRU_ham_s2026, 3B_KAN_ham_s2026).

**Hazır modeller ve bağlam.** Paket sürümleri ve checkpoint adları `config.json` ve README'de yazılıdır: TabPFN v2 regresyon
(`tabpfn` 10.5.0, `ModelVersion.V2`, `Prior-Labs/TabPFN-v2-reg`, `tabpfn-v2-regressor.ckpt`), TabICL v2 regresyon (`tabicl` 2.2.1, varsayılan `tabicl-regressor-v2-20260212.ckpt`), Chronos-2 (`chronos-forecasting` 3.0.0, `amazon/chronos-2`). Paket erişimi küçük örnekte sınanmış,
ancak çalışma ortamının Hugging Face'e ağ erişimi olmadığından **ağırlıklar indirilemedi ve bu üç model çalıştırılamadı**
(`results/calistirilamayan_modeller.csv`). Kod, bağlam sınırı aşılırsa en son uygun eğitim satırlarını kullanacak ve klasik temsilciyi
aynı satırlarla yeniden eğitecek şekilde hazırdır. Hazır ağırlıkların ön eğitim verisinin bu veri setiyle örtüşüp örtüşmediği
doğrulanamamaktadır: UCI Bike Sharing yaygın bir kamu veri seti olduğundan (özellikle Chronos-2'nin derlem tabanlı ön eğitiminde)
örtüşme ihtimali göz ardı edilemez. Değişiklik öğretim elemanıyla kararlaştırılmalıdır.

**Ölçütler.** MAE (ana), RMSE, R², sMAPE = 200·ort[|e| / (|y| + |ŷ|)] (iki değer de sıfırsa terim 0) ve mevsimsel naïve'e göre kazanç
= 100·(MAE_mevsimsel − MAE_model) / MAE_mevsimsel. Tüm hatalar orijinal birimde, yuvarlamadan hesaplanmıştır. Negatif tahminler
kırpılmamış, sayıları raporlanmıştır.

# 5. Ana deney 3A ve temsilci seçimi

Tablo 1'de doğrulama MAE'si seçim için, test sütunları ise testten sonra bilgi için verilmiştir. Çok tohumlu modellerde ortalama ±
örnek standart sapma (ddof = 1, *k* = 3) gösterilir.

**Tablo 1.** 3A (24 saat → 1 saat), tüm modeller.

| Grup | Model | Koşu | Doğrulama MAE | Test MAE | Test RMSE | Test R² | Test sMAPE (%) | Kazanç (%) | Negatif tahmin |
|---|---|---|---|---|---|---|---|---|---|
| Referans | Mevsimsel naïve | 1 | 83,69 | 76,43 | 127,32 | 0,601 | 46,91 | 0,0 | 0,0 |
| Referans | Son gözlem | 1 | 95,18 | 76,77 | 119,82 | 0,647 | 46,23 | -0,5 | 0,0 |
| Klasik | Linear Regression | 1 | 58,19 | 52,35 | 78,66 | 0,848 | 45,38 | 31,5 | 89,0 |
| Klasik | SVR (RBF) | 1 | 36,49 | 32,38 | 52,44 | 0,932 | 31,49 | 57,6 | 57,0 |
| Klasik | Random Forest | 3 | 35,38 ± 0,02 | 33,10 ± 0,18 | 56,23 ± 0,21 | 0,922 | 22,15 | 56,7 | 0,0 |
| Sinir ağı | MLP | 3 | 31,44 ± 1,11 | 29,66 ± 1,22 | 48,40 ± 1,52 | 0,942 | 29,84 | 61,2 | 59,7 |
| Sinir ağı | 1D-CNN | 3 | 36,98 ± 1,54 | 32,63 ± 1,26 | 49,70 ± 2,29 | 0,939 | 33,58 | 57,3 | 83,0 |
| Sinir ağı | LSTM | 3 | 32,31 ± 0,90 | 30,33 ± 0,88 | 48,34 ± 1,30 | 0,942 | 27,91 | 60,3 | 38,3 |
| Sinir ağı | GRU | 3 | 31,04 ± 0,54 | 29,40 ± 0,65 | 47,14 ± 1,86 | 0,945 | 26,64 | 61,5 | 32,3 |
| Güncel | KAN | 3 | 34,63 ± 0,28 | 31,77 ± 0,64 | 51,63 ± 2,03 | 0,934 | 29,74 | 58,4 | 43,3 |
| Güncel | TabPFN v2 | 0 | çalıştırılamadı | — | — | — | — | — | — |
| Güncel | TabICL v2 | 0 | çalıştırılamadı | — | — | — | — | — | — |
| Güncel | Chronos-2 | 0 | çalıştırılamadı | — | — | — | — | — | — |

Seçim yalnız doğrulama MAE'sinin tohum medyanına göre yapılmış ve test açılmadan `results/secim_3A.json` dosyasına yazılmıştır:

**Tablo 2.** 3A doğrulamada temsilci seçimi.

| Grup | Model | Doğrulama MAE (tohum medyanı) | Koşu | Temsilci |
|---|---|---|---|---|
| Güncel | KAN | 34,48 | 3,00 | evet |
| Klasik | Random Forest | 35,37 | 3,00 | evet |
| Klasik | SVR (RBF) | 36,49 | 1,00 |  |
| Klasik | Linear Regression | 58,19 | 1,00 |  |
| Sinir ağı | GRU | 31,06 | 3,00 | evet |
| Sinir ağı | MLP | 31,66 | 3,00 |  |
| Sinir ağı | LSTM | 31,96 | 3,00 |  |
| Sinir ağı | 1D-CNN | 36,73 | 3,00 |  |

Seçilen temsilciler: klasik **Random Forest**, sinir ağı **GRU**, güncel **KAN**
(güncel grupta yalnız KAN çalışabildiği için seçim zorunlu olarak KAN'dır).

**Yorum.** Bütün öğrenen modeller iki referansı büyük farkla geçmiştir: test MAE'si 76,43 olan mevsimsel naïve'e karşı
GRU 29,40 ile %61,5 kazanç sağlar. Doğrusal regresyon (52,35)
belirgin biçimde geride kalır; bu, son 24 saat ile bir sonraki saat arasındaki ilişkinin doğrusal olmadığını (örneğin sabah tepesinin
başlangıcı) gösterir. Doğrusal olmayan modeller arasındaki fark küçüktür: sinir ağlarının en iyileri (GRU, MLP, LSTM) 29–30, KAN,
SVR, 1D-CNN ve Random Forest 31–33 bandındadır. MLP ile GRU arasındaki doğrulama farkı (31,66 ve 31,06) tohum sapmasıyla aynı
büyüklüktedir; sıralama bu nedenle kesin bir üstünlük olarak okunmamalıdır. Random Forest'ın MAE'si sinir ağlarından yüksek olsa da
sMAPE'si en düşüktür (22,15) ve hiç negatif tahmin üretmez (ağaç yaprakları gözlenmiş
değerlerin ortalamasıdır); düşük talepli gece saatlerinde göreli hatası küçüktür. Sinir ağları ve doğrusal modeller gece saatlerinde
az sayıda negatif tahmin üretmiştir; bunlar kırpılmadan değerlendirilmiştir. Her modelin eğitim/doğrulama kayıp ve MAE eğrileri
`figures/egitim_egrileri_3A.png` ve `results/egitim_egrileri.csv` dosyalarındadır.

# 6. 3B ve 3C: pencere uzunluğu ve tahmin ufku

**Tablo 3.** Ortak hedef saatlerinde (2.185 doğrulama, 2.145 test) MAE; farklar ortalamalar arasındadır.

| Küme | Model | 3A MAE | 3B MAE | 3C MAE | 3B−3A (pencere) | 3C−3B (ufuk) | 3B kazanç (%) | 3C kazanç (%) |
|---|---|---|---|---|---|---|---|---|
| Doğrulama (2.185) | Random Forest | 35,46 ± 0,02 | 35,56 ± 0,29 | 54,76 ± 0,15 | 0,10 | 19,19 | 57,8 | 35,0 |
| Doğrulama (2.185) | GRU | 31,00 ± 0,54 | 29,55 ± 0,39 | 65,20 ± 4,67 | -1,45 | 35,65 | 64,9 | 22,6 |
| Doğrulama (2.185) | KAN | 34,65 ± 0,29 | 34,84 ± 0,77 | 55,13 ± 1,55 | 0,19 | 20,29 | 58,6 | 34,5 |
| Doğrulama (2.185) | Mevsimsel naïve | 84,19 | 84,19 | 84,19 | 0,00 | 0,00 | 0,0 | 0,0 |
| Doğrulama (2.185) | Son gözlem | 95,66 | 95,66 | 84,19 | 0,00 | -11,48 | -13,6 | 0,0 |
| Test (2.145) | Random Forest | 32,71 ± 0,17 | 33,20 ± 0,14 | 56,98 ± 0,27 | 0,49 | 23,79 | 55,7 | 24,0 |
| Test (2.145) | GRU | 29,14 ± 0,55 | 29,21 ± 0,60 | 59,76 ± 4,23 | 0,07 | 30,55 | 61,1 | 20,3 |
| Test (2.145) | KAN | 31,47 ± 0,61 | 32,30 ± 0,70 | 57,94 ± 0,70 | 0,83 | 25,64 | 56,9 | 22,8 |
| Test (2.145) | Mevsimsel naïve | 75,01 | 75,01 | 75,01 | 0,00 | 0,00 | 0,0 | 0,0 |
| Test (2.145) | Son gözlem | 76,24 | 76,24 | 75,01 | 0,00 | -1,22 | -1,6 | 0,0 |

**Pencere (3A → 3B).** Bir saat sonrası için 24 saatten 168 saate çıkmak, doğrulamada yalnız GRU'ya küçük bir iyileşme getirmiştir
(31,00 → 29,55); Random Forest ve KAN'da fark tohum sapması düzeyindedir ve testte hiçbir temsilcide anlamlı bir iyileşme yoktur
(GRU 29,14 → 29,21). Bunun nedeni XAI sonuçlarında açıkça görülür: bir saatlik tahminde bilginin çoğu y(t) ve son birkaç saattedir;
haftalık gecikme (t−167) yalnız Random Forest'ta ikinci sırada önemlidir. Daha uzun pencere ise girdi boyutunu yedi kat artırır; GRU'nun eğitim süresi 3A'dan 3B'ye altı–yedi katına çıkmıştır (Tablo B4).

Her senaryonun kendi hedef saatleriyle tüm ölçütleri Ek B'de Tablo B1'dedir.

**Ufuk (3B → 3C).** 24 saat sonrası tahmin edildiğinde hata yaklaşık iki katına çıkar: testte Random Forest 33,26 → 56,98,
GRU 29,37 → 59,76, KAN 32,34 → 57,94. Mevsimsel naïve'e göre kazanç
yaklaşık %56–62'den %20–24'e iner. 3C'de son gözlem ile mevsimsel naïve aynı tahmini verir (ikisi de y(t) = hedefin bir gün öncesi), bu
nedenle iki referans çakışır. Ufuk uzadığında **model sıralaması da değişir**: 3B'de en iyi temsilci GRU iken 3C'de Random Forest en
düşük MAE'ye ve en küçük tohum sapmasına sahiptir; GRU'nun tohumlar arası sapması 3C'de 4,2'ye çıkar (3B'de 0,6). Uzun ufukta
öğrenilecek sinyal zayıfladığından, düşük varyanslı topluluk modeli tekrarlayan ağa göre daha kararlıdır. Bu, model seçiminin tahmin
ufkuna göre yapılması gerektiğini gösterir; 3A'da seçilen temsilcinin 3C için de en iyi olduğu varsayılmamalıdır.

# 7. Ham ve zenginleştirilmiş girdi; özellik grubu çıkarma (3B)

**Tablo 4.** Özellik deneyi ve grup çıkarma (3 tohum, ortalama ± std).

| Model | Girdi | Doğrulama MAE | Test MAE | Test RMSE | Kazanç (%) |
|---|---|---|---|---|---|
| MLP | Ham 168 gecikme | 30,76 ± 0,75 | 28,92 ± 0,43 | 45,80 | 62,2 |
| MLP | Zenginleştirilmiş (ham + hareketli + takvim) | 30,86 ± 1,00 | 29,59 ± 0,90 | 46,29 | 61,3 |
| Random Forest | Ham 168 gecikme | 35,52 ± 0,29 | 33,26 ± 0,14 | 54,61 | 56,5 |
| Random Forest | Zenginleştirilmiş (ham + hareketli + takvim) | 35,15 ± 0,16 | 32,64 ± 0,06 | 53,82 | 57,3 |
| Random Forest | Zenginleştirilmiş − takvim | 35,52 ± 0,19 | 33,42 ± 0,14 | 54,89 | 56,3 |
| Random Forest | Zenginleştirilmiş − hareketli özet | 35,07 ± 0,33 | 32,45 ± 0,12 | 53,55 | 57,5 |

Zenginleştirilmiş girdi Random Forest'ta testte 33,26 → 32,64 küçük ama tohum
sapmasından büyük bir iyileşme sağlar; doğrulamada da yön aynıdır (35,52 → 35,15).
MLP'de ise iyileşme yoktur (28,92 → 29,59); ağ, ham 168 gecikmeden bu özetleri zaten kendisi
türetebilmektedir. Grup çıkarma deneyi kazancın kaynağını gösterir: takvim grubu çıkarıldığında MAE ham girdiye geri döner
(33,42), hareketli özet grubu çıkarıldığında ise hiç kötüleşmez, hatta hafifçe iyileşir
(32,45). Yani yararlı bilgi hedef saatin ve günün açık kodlamasıdır; hareketli özetler ham
gecikmelerin fonksiyonları olduğundan yeni bilgi taşımaz.

**Bağımlı özellikler ve önem sıralaması.** Hareketli ortalama, medyan ve min/maks son 24 saatin gecikmeleriyle güçlü biçimde
ilişkilidir. Bu durumda ağaç modeli aynı bilgiyi birbirinin yerine geçebilen birçok sütuna böler: tek bir sütunun permütasyon veya
SHAP önemi düşük görünürken grubun toplam önemi yüksek olabilir; bir sütun çıkarıldığında model ilişkili kardeşine geçer ve
performans değişmez. Bu nedenle önem sıralamaları tek tek sütunlar yerine ilişkili gruplar düzeyinde (permütasyonda 6 saatlik
bloklar, grup çıkarmada özellik grupları) yorumlanmıştır.

# 8. Açıklanabilirlik (3.6–3.7)

Açıklamalar ilk test tahminleri kaydedildikten sonra, test planında önceden sabitlenmiş 48 test hedefi üzerinde üretilmiştir: her
ay (Ekim, Kasım, Aralık) 08.00–19.59 arasından 8 ve kalan saatlerden 8 hedef, tohum 2026, üç senaryonun ortak hedeflerinden
(`results/xai_hedefleri.csv`).

## 8.1 Blok kapatma ve rastgele kontrol

Altı saatlik bloklar, her saatin eğitimdeki saat-bazlı medyanıyla değiştirilmiştir: son blok t−5…t, önceki günün hedef saati
(t−23) çevresi t−26…t−21 ve en eski blok t−167…t−162. Kontrol olarak her örnekte rastgele konumlu altı ardışık saat aynı şekilde
değiştirilmiş, 30 tekrar yapılmıştır.

**Tablo 5.** 3B, 48 test hedefi: blok kapatma.

| Model | Blok | Gecikmeler | Ort. |Δtahmin| | MAE temiz | MAE kapalı | MAE artışı |
|---|---|---|---|---|---|---|
| Random Forest | Son 6 saat | t-5…t | 55,30 | 22,20 | 61,56 | 39,37 |
| Random Forest | Önceki gün aynı saat çevresi | t-26…t-21 | 6,10 | 22,20 | 24,95 | 2,75 |
| Random Forest | En eski 6 saat | t-167…t-162 | 16,95 | 22,20 | 28,06 | 5,87 |
| GRU | Son 6 saat | t-5…t | 73,87 | 25,50 | 74,91 | 49,41 |
| GRU | Önceki gün aynı saat çevresi | t-26…t-21 | 2,97 | 25,50 | 25,09 | -0,40 |
| GRU | En eski 6 saat | t-167…t-162 | 6,13 | 25,50 | 24,31 | -1,19 |
| KAN | Son 6 saat | t-5…t | 59,25 | 26,09 | 64,76 | 38,68 |
| KAN | Önceki gün aynı saat çevresi | t-26…t-21 | 7,24 | 26,09 | 28,24 | 2,15 |
| KAN | En eski 6 saat | t-167…t-162 | 6,09 | 26,09 | 27,97 | 1,88 |
| Mevsimsel naïve | Son 6 saat | t-5…t | 0,00 | 69,42 | 69,42 | 0,00 |
| Mevsimsel naïve | Önceki gün aynı saat çevresi | t-26…t-21 | 98,69 | 69,42 | 83,31 | 13,90 |
| Mevsimsel naïve | En eski 6 saat | t-167…t-162 | 0,00 | 69,42 | 69,42 | 0,00 |
| Son gözlem | Son 6 saat | t-5…t | 72,26 | 63,29 | 84,76 | 21,47 |
| Son gözlem | Önceki gün aynı saat çevresi | t-26…t-21 | 0,00 | 63,29 | 63,29 | 0,00 |
| Son gözlem | En eski 6 saat | t-167…t-162 | 0,00 | 63,29 | 63,29 | 0,00 |

**Tablo 6.** En etkili bloğun rastgele kontrole göre farkı.

| Model | En etkili blok | MAE artışı | Rastgele 6 saat (30 tekrar, ort. ± std) | Fark |
|---|---|---|---|---|
| Random Forest | Son 6 saat | 39,37 | 0,55 ± 0,62 | 38,81 |
| GRU | Son 6 saat | 49,41 | 0,59 ± 0,96 | 48,82 |
| KAN | Son 6 saat | 38,68 | 1,81 ± 1,51 | 36,87 |
| Mevsimsel naïve | Önceki gün aynı saat çevresi | 13,90 | 1,35 ± 3,77 | 12,55 |
| Son gözlem | Son 6 saat | 21,47 | 0,19 ± 0,65 | 21,28 |

Üç temsilcide de en etkili blok son altı saattir ve etkisi rastgele kontrolün çok üzerindedir (fark RF 38,81,
GRU 48,82, KAN 36,87 kiralama; 30 rastgele tekrarın hiçbiri bu artışa
ulaşmamıştır). Modeller önceki günün ve en eski bloğun bilgisini farklı kullanır: Random Forest en eski bloğa (bir hafta önceki aynı
saat çevresi) 5,87 kiralamalık duyarlılık gösterirken GRU'da bu blokların kapatılması hatayı
artırmamıştır (sırasıyla -0,40 ve -1,19).
**Yöntemin geçerlilik kontrolü** referanslarla yapılmıştır: mevsimsel naïve yalnız önceki gün bloğuna (t−23 bu bloktadır), son
gözlem yalnız son bloğa tepki verir ve diğer bloklarda değişim tam olarak sıfırdır. Zenginleştirilmiş Random Forest'ta kapatılan
gecikmelere bağlı hareketli özetler yeniden hesaplanmıştır; son blok etkisi 42,52 (rastgele kontrol
0,44) olarak ham modele benzerdir.

Medyanla doldurma, gerçekte görülmeyen "ortalama bir gün" deseni üretir; bu nedenle büyük MAE artışı kısmen dağılım dışı girdiden
kaynaklanabilir. Rastgele kontrol aynı türden müdahaleyi rastgele konuma uyguladığı için bu etkiyi kısmen dengeler; yine de sonuçlar
"model bu bloğa dayanıyor" şeklinde, "bu blok talebi belirler" şeklinde değil, okunmalıdır.

## 8.2 Gruplu permütasyon (3B klasik temsilci)

Random Forest'ta (tohum medyanı koşusu) 168 gecikme t'ye hizalı 28 bitişik 6 saatlik gruba ayrılmıştır; eğitimde grup içi ortalama
korelasyon 0,57'dir. Her grubun sütunları test örnekleri arasında birlikte karıştırılmış, 10 tekrar yapılmıştır (temiz MAE
33,25, tüm test).

**Tablo 7.** En etkili 8 gecikme grubu.

| Gecikme grubu (6 saat) | MAE artışı (10 tekrar, ort. ± std) |
|---|---|
| t-5…t | 114,02 ± 1,82 |
| t-167…t-162 | 22,62 ± 0,74 |
| t-23…t-18 | 6,74 ± 0,44 |
| t-11…t-6 | 6,21 ± 0,27 |
| t-143…t-138 | 3,72 ± 0,28 |
| t-149…t-144 | 1,36 ± 0,11 |
| t-107…t-102 | 1,08 ± 0,15 |
| t-125…t-120 | 1,07 ± 0,06 |

Son altı saat açık ara en önemli gruptur; onu bir hafta önceki aynı saat çevresi (t−167…t−162) ve bir gün önceki aynı saat çevresi
(t−23…t−18) izler. Bu, Random Forest'ın günlük ve haftalık mevsimselliği doğrudan ilgili gecikmelerden okuduğunu gösterir ve
blok kapatma sonucuyla tutarlıdır.

## 8.3 Integrated Gradients (sinir ağı temsilcisi)

GRU (3B, tohum medyanı koşusu) için referans girdi, pencerenin her saatine eğitimdeki saat-bazlı medyan konarak
oluşturulmuş; 64 adımlı yamuk kuralıyla katkılar hesaplanmıştır. **Tamlık kontrolü:** katkıların toplamı ile iki tahmin arasındaki
fark (f(x) − f(x₀), medyan mutlak değeri 54,7 kiralama) arasındaki mutlak hata medyan
0,0019, en çok 0,233 kiralamadır; yaklaşım yeterlidir.

**Tablo 8.** IG: en yüksek ortalama mutlak katkılı 8 girdi (48 hedef).

| Girdi | Ort. |katkı| | Ort. katkı (işaretli) |
|---|---|---|
| y(t) | 69,62 | 21,60 |
| y(t-5) | 6,92 | -2,85 |
| y(t-2) | 6,65 | 2,99 |
| y(t-1) | 6,31 | 2,06 |
| y(t-8) | 6,12 | 3,84 |
| y(t-6) | 5,72 | -1,03 |
| y(t-3) | 4,99 | -0,26 |
| y(t-7) | 4,39 | 2,59 |

![Integrated Gradients: gecikmeye göre ortalama mutlak katkı](figures/xai_ig.png){width=72%}

GRU'nun tahmini neredeyse tamamen y(t)'ye ve son 8 saate dayanır; günlük ve haftalık gecikmelere katkısı küçüktür. Bu, GRU'da önceki
gün ve en eski blok kapatıldığında hatanın artmamasıyla tutarlıdır.

## 8.4 TreeSHAP (3B Random Forest)

Random Forest temsilci olduğundan 3B tohum medyanı koşusu kullanılmıştır. Arka plan eğitimden rastgele 200 pencere, açıklama
müdahaleli (interventional) TreeSHAP'tir; değerler orijinal birimdedir.

**Tablo 9.** SHAP: en etkili 10 girdi.

| Girdi | Ort. |SHAP| | Ort. SHAP |
|---|---|---|
| y(t) | 84,54 | 8,06 |
| y(t-167) | 16,83 | 5,46 |
| y(t-166) | 8,21 | 4,14 |
| y(t-23) | 7,78 | 2,02 |
| y(t-9) | 4,89 | -0,29 |
| y(t-143) | 4,80 | 1,70 |
| y(t-22) | 3,82 | 1,33 |
| y(t-8) | 3,55 | 1,33 |
| y(t-142) | 2,25 | 0,80 |
| y(t-3) | 2,24 | 0,36 |

![TreeSHAP: en etkili 10 girdi](figures/xai_shap.png){width=72%}

SHAP, permütasyonla aynı resmi verir: y(t) baskındır, ardından tam bir hafta önceki hedef saat (y(t−167) = y(t+1−168)) ve bir gün
önceki hedef saat (y(t−23)) gelir. İki model ailesi farklı stratejiler öğrenmiştir: ağaç modeli mevsimsel gecikmeleri açıkça
kullanırken GRU son saatlerin dinamiğine odaklanır. Birbirine bağlı gecikmeler (ör. y(t−167) ve y(t−166)) arasında önem bölündüğü
için tek tek sütun sıraları yerine grup düzeyindeki sonuçlar esas alınmalıdır.

# 9. Kararlılık ve dayanıklılık (3.9)

## 9.1 Başlangıç (tohum) kararlılığı

Her tohumun sonucu Ek B'de Tablo B2'dedir. Bir saatlik tahminde tohum sapması küçüktür (çoğu modelde < 1,3 MAE); Random Forest en kararlı modeldir. Sapma 3C'de GRU'da belirgin
büyür. Yalnız üç koşu olduğu için standart sapma ve IQR kaba tahminlerdir: üç gözlemle std'nin kendisinin güven aralığı çok geniştir
ve medyan ile IQR üç değerin sırasına indirgenir. Yakın sonuçlu modeller arasındaki farklar (ör. 3A'da MLP ile GRU) bu belirsizlik
içinde kalır.

## 9.2 Zamansal kararlılık ve dağılım değişimi

Yoğun saat tanımı eğitimden yapılmıştır: eğitimdeki saat ortalaması 24 saat ortalamasının üst çeyreğinde olan saatler
(8, 13, 16, 17, 18, 19). Tablo 3B temsilcilerinin (tohum medyanı koşuları) testteki MAE'sidir.

**Tablo 10.** Ay, gün tipi ve saat tipine göre test MAE'si.

| Kırılım | n | Random Forest | GRU | KAN | Mevsimsel naïve | Gerçek medyan | Gerçek IQR |
|---|---|---|---|---|---|---|---|
| Ekim | 708 | 42,7 | 34,3 | 38,2 | 99,5 | 232,5 | 338,5 |
| Kasım | 718 | 33,3 | 28,6 | 32,8 | 70,5 | 178,5 | 273,8 |
| Aralık | 742 | 24,3 | 23,4 | 25,3 | 60,2 | 120,0 | 218,5 |
| Hafta içi | 1544 | 33,1 | 29,8 | 32,5 | 69,3 | 195,5 | 290,0 |
| Hafta sonu | 624 | 33,6 | 25,9 | 30,7 | 94,2 | 133,0 | 254,5 |
| Diğer saatler | 1623 | 23,5 | 21,7 | 25,1 | 58,6 | 124,0 | 214,0 |
| Yoğun saatler | 545 | 62,4 | 49,5 | 52,4 | 129,5 | 386,0 | 341,0 |

MAE ekimden aralığa her modelde düşer; bu, modellerin iyileşmesinden değil talep seviyesinin ve yayılımının azalmasından kaynaklanır
(medyan 232,5 → 120, IQR 338,5 → 218,5; aylık dağılımlar Ek B, Tablo B3). Göreli olarak bakıldığında aralıktaki hata payı daha düşük değildir. Test dönemi aynı ayların
2011 değerlerinden belirgin yüksektir (Ekim medyanı 133 → 232,5), ancak eğitimin son ayları (2012 bahar–yaz) ve doğrulama dönemi
bu yüksek seviyeyi içerdiğinden ve girdi her saat son gözlemleri taşıdığından bir saatlik tahminde seviye kayması sınırlı etki yapar.
Yoğun saatlerde hata diğer saatlerin 2–2,7 katıdır; bu saatlerde talebin hem seviyesi hem de değişkenliği yüksektir. Mevsimsel naïve
hafta sonu çok daha kötüdür (cumartesi, cuma günü desenine göre tahmin edilir), öğrenen modellerde hafta içi–hafta sonu farkı küçüktür.

## 9.3 Eksik geçmiş ve gürültü

3B temsilcilerinin test girdilerinde her pencerede gözlemlerin %5'i (8 saat) ve %10'u (17 saat) sabit tohumla (2026) silinmiş, yalnız
geçmişten ileri doldurulmuş, pencere başında gözlem kalmadığında eğitimdeki ilgili saat medyanı kullanılmıştır. Gürültü deneyinde ham
geçmişe eğitim standart sapmasının (160,8) %5 ve
%10'u kadar sıfır ortalamalı Gauss gürültüsü eklenmiş, negatif girdiler sıfıra kırpılmıştır. Aynı bozulmuş pencereler tüm yöntemlere
verilmiş, modeller yeniden eğitilmemiştir. Hedefler değiştirilmemiştir. Değerler bozuk − temiz MAE farkıdır (yüksek = daha kırılgan).

**Tablo 11.** Dayanıklılık (3B test, 2.168 hedef).

| Model | Temiz MAE | Eksik %5 | Eksik %10 | Gürültü %5 | Gürültü %10 |
|---|---|---|---|---|---|
| GRU | 28,68 | 2,43 | 6,04 | 1,88 | 5,63 |
| KAN | 31,98 | 2,20 | 5,11 | 0,32 | 1,26 |
| Son gözlem | 76,77 | 2,44 | 4,32 | 0,64 | 1,94 |
| Random Forest | 33,25 | 2,31 | 5,20 | 1,50 | 4,06 |
| Mevsimsel naïve | 76,43 | 1,83 | 4,56 | 0,84 | 2,57 |

Bütün modeller bozulmayla kötüleşir, ancak %10 bozulmada bile referanslardan çok iyidir. GRU en kırılgan temsilcidir: en iyi temiz
MAE'ye sahipken %10 eksik geçmişte 6,04, %10 gürültüde 5,63 kiralama kötüleşir. Bu, IG'nin gösterdiği
y(t) bağımlılığıyla tutarlıdır: son gözlem silinip bir önceki saatle doldurulduğunda ya da gürültülendiğinde tahmin doğrudan etkilenir.
KAN gürültüye en dayanıklı modeldir (%10 gürültüde +1,26); spline taban fonksiyonları ve ara katmandaki normalizasyon
küçük girdi sarsıntılarını yumuşatıyor olabilir, ancak bunu doğrulamak için ayrı bir deney gerekir. Eksik geçmişe duyarlılık üç
temsilcide benzerdir.

# 10. Hata analizi (3.10)

Hata analizi, 3B doğrulamasında en iyi temsilci olan **GRU** (tohum medyanı koşusu) için yapılmıştır.

![3B test: bir haftalık gerçek ve tahmin](figures/hata_hafta.png){width=72%}

![Saat × gün MAE ısı haritası](figures/hata_isi_haritasi.png){width=72%}

![Artıkların ACF'i](figures/hata_artik_acf.png){width=72%}

**Tablo 12.** En büyük beş mutlak hata.

| Hedef zamanı | Gerçek | Tahmin | Hata (gerçek − tahmin) | Mevsimsel naïve | Olası neden |
|----|---|---|---|---|----------|
| 19.10.2012 17:00 | 425,0 | 792,8 | -367,8 | 890,0 | hedef saatte yağış (weathersit 3) |
| 02.10.2012 08:00 | 134,0 | 444,3 | -310,3 | 784,0 | hedef saatte yağış (weathersit 3) |
| 21.11.2012 17:00 | 374,0 | 656,9 | -282,9 | 590,0 | Şükran Günü arifesi (22 Kasım 2012), erken dönüş |
| 05.11.2012 08:00 | 648,0 | 391,4 | 256,6 | 149,0 | sabah tepesi modelin beklediğinden yüksek; veride hava veya tatil açıklaması yok |
| 30.11.2012 08:00 | 729,0 | 473,3 | 255,7 | 679,0 | sabah tepesi modelin beklediğinden yüksek; veride hava veya tatil açıklaması yok |

En büyük hatalar iki türdedir. (i) **Hava olayları:** 19 Ekim 17.00 ve 2 Ekim 08.00'de hedef saatte yağış vardır (weathersit 3); model
iş günü tepesini öngörmüş, talep yağmur nedeniyle yarıya düşmüştür. Hedef saatin hava durumu tahmin anında bilinmediğinden bu hata
girdiyle giderilemez; hava tahmini (gerçekleşen değil) eklenmesi bir sonraki adım olabilir. 21 Kasım 17.00 Şükran Günü arifesidir;
erken dönüş nedeniyle akşam tepesi oluşmamıştır ve bu tatil ön günü takvim girdisinde yoktur. (ii) **Beklenenden güçlü sabah tepeleri:**
5 ve 30 Kasım 08.00'de talep modelin öngördüğünden yüksek olmuştur; bu saatlerde veride yağış veya tatil gibi bir açıklama yoktur. Isı haritası hataların
iş günü 08.00 ve 17.00–18.00'de yoğunlaştığını gösterir. Artıkların otokorelasyonu gecikme 1, 24 ve 168'de sırasıyla 0,096, 0,205 ve
0,180 olarak bulunmuştur: artıklar beyaz gürültü değildir, günlük ve
haftalık bir yapı (ör. belirli saatlerdeki sistematik düşük/yüksek tahmin) kalmıştır.

**Karmaşık model mevsimsel referansı nerede geçemiyor?** Tek tek hedef saatlerin yüzde 32'sinde
GRU'nun mutlak hatası mevsimsel naïve'den büyüktür. Saat, gün tipi ve ay kırılımlarında ortalamada geçemediği kırılımlar ise yalnız
şunlardır: saat 4.00 (GRU MAE 7,9, mevsimsel naïve 3,2) ve saat 5.00 (GRU MAE 11,4, mevsimsel naïve 10,9).
 Bunlar talebin çok düşük ve her gün neredeyse aynı olduğu gece saatleridir; mevsimsel naïve dünkü değeri kopyalayarak hemen
hemen hatasız tahmin eder, sinir ağı ise küçük ama sistematik sapmalar (bazen negatif tahminler) üretir. Ayrıca bir günün öncekiyle
aynı desende olduğu "sakin" saatlerde de referans güçlüdür; karmaşık model kazancını özellikle desenin değiştiği hafta içi–hafta sonu
geçişlerinde ve tepe saatlerinde sağlar.

# 11. Hesaplama maliyeti

Donanım: Intel(R) Xeon(R) Processor @ 2.10GHz, 4 çekirdek, GPU yok; Python 3.13.18, PyTorch 2.16.0,
scikit-learn 1.10.0. Sayısal hassasiyet: PyTorch float32, scikit-learn float64. Eğitim süresi duvar saati,
bellek eğitim sırasındaki süreç RSS'sinin tepe artışıdır (yaklaşık ölçüm). Gecikme, doğrulama girdileriyle, 10 ısınma çağrısından sonra
batch 64 ile 100 tekrarın medyanı ve 95. yüzdeliğidir (CPU; GPU senkronizasyonu gerekmedi). Tam defterin temiz oturumda çalışması
yaklaşık 60 dakika sürmüştür; sürenin büyük kısmı 3B ve 3C'deki GRU eğitimleridir.

Ayrıntılı ölçümler Ek B'de Tablo B4'tedir. Random Forest küçük girdide hızlı eğitilir ancak 200 tam derinlikte ağaç yaklaşık 3 milyon düğüm ve diskte ~280–295 MB yer tutar;
batch başına gecikmesi en yüksektir. GRU en uzun eğitilen ve 3B/3C'de en çok bellek kullanan modeldir (168 adımlık zamanda geri yayılım);
buna karşın yalnız 12.929 parametre ve 0,05 MB'tır. MLP ve KAN hem eğitimde hem çıkarımda en ucuz sinir ağı modelleridir.
Hazır modeller bu ortamda çalışmadığından bağlam maliyetleri ölçülemedi.

# 12. Bilimsel yorum ve sonuç

1. Geçmiş talep tek başına bir saat sonrasını iyi tahmin etmek için yeterlidir: en iyi modeller mevsimsel naïve'e göre %61–62 kazanç ve
   R² ≈ 0,95 sağlar. Doğrusal olmayan modeller arasındaki farklar küçüktür ve tohum belirsizliğiyle karşılaştırılabilir düzeydedir.
2. Pencereyi 24 saatten 168 saate uzatmak bir saatlik tahminde anlamlı bir kazanç sağlamaz; bilgi son saatlerdedir. Haftalık gecikme
   ağaç modelinde ikinci önemli girdi olsa da bunun MAE'ye katkısı sınırlıdır.
3. Ufku 24 saate çıkarmak hatayı yaklaşık iki katına çıkarır ve referansa göre kazancı %20–24'e düşürür; uzun ufukta düşük varyanslı
   Random Forest en iyi ve en kararlı temsilcidir. Model seçimi ufka bağlıdır.
4. Takvim kodlaması ağaç modeline küçük ama tutarlı bir kazanç sağlar; hareketli özetler ham gecikmelerle aynı bilgiyi taşıdığından
   katkı sağlamaz.
5. Açıklamalar kontrollü müdahalelerle doğrulanmıştır: son altı saatin etkisi rastgele bloklardan onlarca kat büyüktür; referans
   modeller yöntemin doğru blokları yakaladığını gösterir.
6. En büyük hatalar hedef saatteki hava olaylarından ve takvimde olmayan özel günlerden kaynaklanır; artıklarda günlük/haftalık yapı
   kalmıştır.

# 13. Sınırlılıklar

* TabPFN v2, TabICL v2 ve Chronos-2 ağ erişimi olmadığı için çalıştırılamamıştır; güncel model grubu yalnız KAN ile temsil edilmiştir.
  Bu, güncel grubun değerlendirmesini eksik bırakır.
* Üç tohum, başlangıç belirsizliğini yalnız kabaca ölçer; veri bölünmesi sabittir, bu yüzden bölünmeye bağlı belirsizlik ölçülmemiştir.
* Yalnız tek bir zaman bölünmesi kullanılmıştır (genişleyen pencereli çapraz doğrulama yapılmamıştır).
* Hiperparametreler yönergedeki başlangıç yapılandırmalarıdır; ayar araması yapılmamıştır.
* Blok kapatmada medyanla doldurma dağılım dışı girdiler yaratabilir; IG sonuçları seçilen referansa bağlıdır.
* Bellek ölçümü süreç düzeyinde yaklaşık bir değerdir.
* Hava durumu ve özel günler girdide yoktur; en büyük hataların kaynağı budur.

# 14. Yapay zekâ kullanımı ve katkı beyanı

Bu projede **Anthropic'in Claude yapay zekâ asistanı** kullanılmıştır. Claude, öğrencinin yönlendirmesiyle `ysa3/` modüllerini ve
`main.ipynb` defterini yazmış, deneyleri çalıştırmış ve bu rapor taslağını hazırlamıştır. Deney tasarımı yönergeye göre kurulmuş;
sonuçlar ve yorumlar öğrenci tarafından gözden geçirilmiştir. Dışarıdan alınan kod: ders yardımcı defterindeki (`Veri_Sizintisi_Kontrol.ipynb`,
B bölümü) zaman çizelgesi fonksiyonu, karşılaştırma amacıyla aynen kullanılmıştır; KAN katmanı efficient-kan (Blealtan, MIT lisansı)
tasarımından uyarlanmıştır. Kütüphaneler: scikit-learn, PyTorch, statsmodels, shap, pandas, NumPy, matplotlib. Veri arşivi açık depoya
yüklenmemiştir.

# Kaynakça

* Ansari, A. F. vd. (2025). *Chronos-2: From univariate to universal forecasting.* Amazon teknik raporu (arXiv).
* Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32.
* Cho, K. vd. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. *EMNLP*.
* Crabbé, J. ve van der Schaar, M. (2021). Explaining time series predictions with dynamic masks. *ICML*.
* Dickey, D. A. ve Fuller, W. A. (1979). Distribution of the estimators for autoregressive time series with a unit root. *JASA, 74*(366), 427–431.
* Drucker, H. vd. (1997). Support vector regression machines. *NeurIPS*.
* Fanaee-T, H. ve Gama, J. (2014). Event labeling combining ensemble detectors and background knowledge. *Progress in Artificial Intelligence, 2*, 113–127. (UCI Bike Sharing Dataset)
* Hochreiter, S. ve Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735–1780.
* Hollmann, N. vd. (2025). Accurate predictions on small data with a tabular foundation model. *Nature, 637*, 319–326.
* Hyndman, R. J. ve Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3. baskı). OTexts.
* Liu, Z. vd. (2025). KAN: Kolmogorov–Arnold Networks. *ICLR*.
* Lundberg, S. M. ve Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
* Lundberg, S. M. vd. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence, 2*, 56–67.
* Qu, J. vd. (2025). TabICL: A tabular foundation model for in-context learning on large data. *ICML*.
* Sundararajan, M., Taly, A. ve Yan, Q. (2017). Axiomatic attribution for deep networks. *ICML*.

# Ek A. Tekrar üretilebilirlik

`main.ipynb` tek başlangıç noktasıdır; `config.json` tüm ayarları, `requirements.txt` sürümleri içerir. Her hedef için tahmin zamanı,
hedef zamanı, ufuk, gerçek değer ve ham tahmin `results/tahminler_dogrulama.csv` ve `results/tahminler_test.csv` dosyalarındadır;
her satır model, senaryo, girdi, tohum ve veri grubuyla eşleşir. Pencere listeleri `results/pencereler_3*.csv`, ortak hedefler
`results/ortak_hedefler_*.csv`, açıklama ve dayanıklılık sonuçları ayrı tablolardadır (`results/xai_*.csv`, `results/dayaniklilik*.csv`).

# Ek B. Ek tablolar ve şekiller

**Tablo B1.** 3B ve 3C'de her senaryonun kendi saatleriyle tüm ölçütler (test).

| Senaryo | Model | Doğrulama MAE | Test MAE | Test RMSE | Test R² | Test sMAPE (%) | Kazanç (%) | Test n |
|---|---|---|---|---|---|---|---|---|
| 3B | Random Forest | 35,52 ± 0,29 | 33,26 ± 0,14 | 54,61 ± 0,20 | 0,927 | 22,97 | 56,5 | 2168 |
| 3B | GRU | 29,60 ± 0,38 | 29,37 ± 0,61 | 46,16 ± 0,76 | 0,948 | 31,28 | 61,6 | 2168 |
| 3B | KAN | 34,78 ± 0,75 | 32,34 ± 0,72 | 50,03 ± 1,17 | 0,938 | 29,67 | 57,7 | 2168 |
| 3B | Mevsimsel naïve | 83,69 | 76,43 | 127,32 | 0,601 | 46,91 | 0,0 | 2168 |
| 3B | Son gözlem | 95,18 | 76,77 | 119,82 | 0,647 | 46,23 | -0,5 | 2168 |
| 3C | Random Forest | 54,76 ± 0,15 | 56,98 ± 0,27 | 92,02 ± 0,11 | 0,791 | 35,50 | 24,0 | 2145 |
| 3C | GRU | 65,20 ± 4,67 | 59,76 ± 4,23 | 92,36 ± 5,33 | 0,789 | 44,23 | 20,3 | 2145 |
| 3C | KAN | 55,13 ± 1,55 | 57,94 ± 0,70 | 90,83 ± 0,24 | 0,796 | 41,11 | 22,8 | 2145 |
| 3C | Mevsimsel naïve | 84,19 | 75,01 | 125,18 | 0,612 | 46,49 | 0,0 | 2145 |
| 3C | Son gözlem | 84,19 | 75,01 | 125,18 | 0,612 | 46,49 | 0,0 | 2145 |

**Tablo B2.** Test MAE'si: her tohum ve özet (ortalama ± örnek std, medyan, IQR, min–maks).

| Senaryo | Model | Tohum 42 | Tohum 123 | Tohum 2026 | Ort. ± std | Medyan | IQR | Min–maks |
|---|---|---|---|---|---|---|---|---|
| 3A | 1D-CNN | 31,31 | 33,82 | 32,76 | 32,63 ± 1,26 | 32,76 | 1,26 | 31,31–33,82 |
| 3A | GRU | 30,09 | 29,29 | 28,81 | 29,40 ± 0,65 | 29,29 | 0,64 | 28,81–30,09 |
| 3A | KAN | 32,47 | 31,65 | 31,20 | 31,77 ± 0,64 | 31,65 | 0,63 | 31,20–32,47 |
| 3A | LSTM | 29,49 | 30,27 | 31,25 | 30,33 ± 0,88 | 30,27 | 0,88 | 29,49–31,25 |
| 3A | MLP | 28,95 | 28,97 | 31,07 | 29,66 ± 1,22 | 28,97 | 1,06 | 28,95–31,07 |
| 3A | Random Forest | 33,09 | 32,92 | 33,28 | 33,10 ± 0,18 | 33,09 | 0,18 | 32,92–33,28 |
| 3B | GRU | 29,62 | 29,81 | 28,68 | 29,37 ± 0,61 | 29,62 | 0,57 | 28,68–29,81 |
| 3B | KAN | 31,88 | 33,17 | 31,98 | 32,34 ± 0,72 | 31,98 | 0,65 | 31,88–33,17 |
| 3B | MLP | 28,44 | 29,27 | 29,06 | 28,92 ± 0,43 | 29,06 | 0,42 | 28,44–29,27 |
| 3B | Random Forest | 33,12 | 33,40 | 33,25 | 33,26 ± 0,14 | 33,25 | 0,14 | 33,12–33,40 |
| 3C | GRU | 64,36 | 56,05 | 58,86 | 59,76 ± 4,23 | 58,86 | 4,16 | 56,05–64,36 |
| 3C | KAN | 58,22 | 58,45 | 57,14 | 57,94 ± 0,70 | 58,22 | 0,66 | 57,14–58,45 |
| 3C | Random Forest | 56,97 | 57,26 | 56,72 | 56,98 ± 0,27 | 56,97 | 0,27 | 56,72–57,26 |

**Tablo B3.** Sonbahar ve kışa geçişte gerçek talebin dağılımı.

| Ay | Grup | n | Medyan | Q1 | Q3 | IQR |
|---|---|---|---|---|---|---|
| 2011-07 | eğitim | 744 | 163,5 | 67,8 | 284,0 | 216,2 |
| 2011-08 | eğitim | 731 | 164,0 | 53,5 | 280,0 | 226,5 |
| 2011-09 | eğitim | 717 | 154,0 | 45,0 | 277,0 | 232,0 |
| 2011-10 | eğitim | 743 | 133,0 | 42,5 | 236,5 | 194,0 |
| 2011-11 | eğitim | 719 | 116,0 | 31,0 | 208,0 | 177,0 |
| 2011-12 | eğitim | 741 | 93,0 | 25,0 | 181,0 | 156,0 |
| 2012-07 | doğrulama | 744 | 242,0 | 92,0 | 397,2 | 305,2 |
| 2012-08 | doğrulama | 744 | 266,0 | 86,8 | 428,0 | 341,2 |
| 2012-09 | doğrulama | 720 | 256,5 | 78,0 | 472,5 | 394,5 |
| 2012-10 | test | 708 | 232,5 | 74,8 | 413,2 | 338,5 |
| 2012-11 | test | 718 | 178,5 | 52,0 | 325,8 | 273,8 |
| 2012-12 | test | 742 | 120,0 | 30,0 | 248,5 | 218,5 |

**Tablo B4.** Maliyet (tohumların ortalaması; gecikme ilk tohum koşusu).

| Senaryo | Model | Eğitim süresi (s, ort.) | Tepe bellek artışı (MB) | Model boyutu (MB) | Parametre / düğüm | En iyi epoch (ort.) | Gecikme medyan (ms) | Gecikme p95 (ms) |
|---|---|---|---|---|---|---|---|---|
| 3A | Linear Regression | 0,0 | 0 | 0,001 | 25 | — | 0,07 | 0,10 |
| 3A | SVR (RBF) | 3,5 | 296 | 1,153 | 148.026 | — | 17,40 | 18,04 |
| 3A | Random Forest | 9,5 | 335 | 294,389 | 2.967.186 | — | 81,62 | 95,30 |
| 3A | MLP | 3,1 | 6 | 0,047 | 11.521 | 14,3 | 0,10 | 0,36 |
| 3A | 1D-CNN | 11,6 | 22 | 0,028 | 6.721 | 14,3 | 0,54 | 1,59 |
| 3A | LSTM | 26,8 | 46 | 0,068 | 17.217 | 23,0 | 0,68 | 0,87 |
| 3A | GRU | 55,4 | 120 | 0,052 | 12.929 | 27,0 | 1,87 | 4,42 |
| 3A | KAN | 11,8 | 1 | 0,018 | 3.600 | 18,7 | 0,87 | 1,42 |
| 3B | Random Forest | 57,8 | 277 | 281,090 | 2.830.879 | — | 82,13 | 100,69 |
| 3B | MLP | 3,1 | 0 | 0,117 | 29.953 | 8,0 | 0,13 | 0,19 |
| 3B | GRU | 367,3 | 997 | 0,052 | 12.929 | 24,7 | 10,02 | 14,26 |
| 3B | KAN | 18,6 | 143 | 0,104 | 24.336 | 14,3 | 1,23 | 2,23 |
| 3C | Random Forest | 68,1 | 273 | 287,364 | 2.894.133 | — | 85,33 | 95,37 |
| 3C | GRU | 339,3 | 824 | 0,052 | 12.929 | 25,0 | 10,80 | 14,82 |
| 3C | KAN | 9,9 | 134 | 0,104 | 24.336 | 6,3 | 1,40 | 2,68 |

![Haftanın saati profili](figures/eda_haftalik_profil.png){width=72%}

![24 saatlik ayrıştırma](figures/eda_ayristirma.png){width=72%}

![Günlük ortalama seviye](figures/eda_seviye.png){width=72%}

![3A eğitim ve doğrulama eğrileri (MSE, z ölçeği ve MAE)](figures/egitim_egrileri_3A.png){width=72%}
