"""
Klinik etkinlik (CE) metriklerini, kayıtlı üretilmiş raporlardan (uretilen_raporlar/<model>.json) yeniden hesaplar.
Model çalıştırmaz; klinik_etiketleyici.py güncellendiğinde model_sonuclari.json'daki ce_* alanlarını tazelemek için kullanılır.

Kullanım:
    python ce_yeniden_hesapla.py
"""
import json

import klinik_etiketleyici as ke
import rapor_modelleri as rm


def main():
    sonuclar = json.loads(rm.SONUC_DOSYASI.read_text(encoding="utf-8"))
    rapor_dir = rm.BASE_DIR / "uretilen_raporlar"
    for k in rm.kayitlari_yukle():
        yol = rapor_dir / f"{k['id']}.json"
        if k["tur"] != "rapor" or not yol.exists() or k["id"] not in sonuclar:
            continue
        kayitlar = json.loads(yol.read_text(encoding="utf-8"))
        refs, hyps = [], []
        for r in kayitlar:
            ref_yol = rm.VERI["rapor"]["test"] / f"{r['id']}.json"
            if ref_yol.exists():
                refs.append(json.loads(ref_yol.read_text(encoding="utf-8")).get("clinical_report", ""))
                hyps.append(r["rapor"])
        ce = ke.ce_metrikleri(refs, hyps)
        s = sonuclar[k["id"]]
        s.update({"ce_kesinlik": ce["ce_kesinlik"], "ce_duyarlilik": ce["ce_duyarlilik"], "ce_f1": ce["ce_f1"],
                  "ce_makro_f1": ce["ce_makro_f1"], "ce_gozlem": ce["gozlem"], "ce_goruntu_sayisi": len(hyps)})
        print(f"{k['ad']:50s} CE-P {ce['ce_kesinlik']:6.2f}  CE-R {ce['ce_duyarlilik']:6.2f}  CE-F1 {ce['ce_f1']:6.2f}  makro {ce['ce_makro_f1']:6.2f}")
    rm.SONUC_DOSYASI.write_text(json.dumps(sonuclar, ensure_ascii=False, indent=2), encoding="utf-8")
    print("model_sonuclari.json güncellendi")


if __name__ == "__main__":
    main()
