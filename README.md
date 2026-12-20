# Natural Language-Guided Service Robot with Grounded Task Planning

Doğal dil komutlarını görsel kanıt (VLM), semantik dünya modeli ve deterministik kurallarla (Plan Verifier + Behavior Tree) doğrulayarak Webots simülasyon ortamında güvenli biçimde yürüten hizmet robotu mimarisi.

## Sistem Mimarisi (4 Katman)

1. **Doğal Dil Planlayıcı (`src/planner/`):** Kullanıcı komutlarını `gemini-3.5-flash-lite` ve Pydantic Structured Outputs ile yalnızca tanımlı 6 atomik beceriden (`navigate_to`, `inspect_room`, `pick`, `place`, `ask_user`, `safe_stop`) oluşan JSON planına dönüştürür.
2. **Deterministik Plan Doğrulayıcı (`src/verifier/`):** LLM çıktısını robot harekete geçmeden önce ön koşul, fiziksel yetenek (`graspable`), oda erişilebilirliği ve halüsinasyon kurallarıyla denetler (`APPROVED`, `CLARIFY`, `REJECTED`).
3. **Görsel Algılama ve Temellendirme (`src/perception/`):** Webots robot kamerasından alınan görüntüyü VLM ile analiz ederek `world_state` verisini sahnedeki gerçek nesnelerle eşler ve çevresel tutarsızlıkları yakalar.
4. **Reaktif Yürütme ve Simülasyon (`src/execution/`, `simulation/`):** Onaylı planı `py_trees` Behavior Tree üzerinde çalıştırır; Webots `Pioneer3dx` robotunda GPS, pusula, kamera ve 6 ön/yan sonar sensörü (dinamik engel manevrası ve `safe_stop`) ile yürütür.

## Rapor, Sunum ve Deney Sonuçları

- 📄 **[Proje Raporu (PDF — Tarayıcıda Görüntüle)](docs/report.pdf)**
- 📊 **[Ablasyon Deney Özeti (JSON)](tests/results/ablation_summary.json)** | **[24 Senaryo Detayı (CSV)](tests/results/ablation_details.csv)**
![Ablasyon Karşılaştırması](docs/figures/fig1_overall_comparison.png)



## Kurulum

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`.env.example` dosyasını `.env` olarak kopyalayıp kendi `GEMINI_API_KEY` değerini ekle. Webots'ta **Tools - Preferences - General - Python command** yolunu `.venv\Scripts\python.exe` olarak ayarla.

## Çalıştırma Sırası

1. **Webots:** `simulation/worlds/office.wbt` sahnesini aç, **Reset** ve **Play** tuşlarına bas.
2. **Canlı Kontrol Paneli:**

```bash
streamlit run ui/dashboard.py
```

3. **24 Senaryoluk Ablasyon Deneyi ve Grafikler:**

```bash
python -m tests.run_ablation
python -m tests.plot_results
```

## Klasör Yapısı

- `configs/` — Atomik beceri sözlüğü (`skills.json`) ve başlangıç semantik haritası (`world_state.json`)
- `src/planner/` — Pydantic şemaları ve LLM görev planlayıcı
- `src/verifier/` — Deterministik plan doğrulayıcı ve güvenlik kapısı
- `src/perception/` — VLM sahne gözlemcisi ve görsel temellendirme
- `src/execution/` — `py_trees` Behavior Tree yürütücüsü ve Webots IPC köprüsü
- `simulation/` — 3 odalı ofis sahnesi (`office.wbt`) ve `Pioneer3dx` kontrolcüsü
- `ui/` — Streamlit canlı gözlemlenebilirlik paneli
- `tests/` — 6 kategoride 24 senaryoluk değerlendirme seti, ablasyon ve grafik betikleri
- `docs/figures/` — Rapor grafikleri (300 DPI)
