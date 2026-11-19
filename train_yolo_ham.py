"""
YOLO11-seg akciğer bölütleme modelini HAM röntgenlerle eğitir.
Veri seti: hazirlik_yolo_ham.py ile oluşturulan YOLO_DATASET_HAM.
Hiperparametreler eski eğitimle (train_yolo.py) aynı tutulmuştur; tek fark girdi görüntüleridir.
"""
from pathlib import Path
from ultralytics import YOLO

DATA_YAML = Path(r"C:\Users\Seyma\Desktop\YOLO_DATASET_HAM\data.yaml")
PROJE = Path(__file__).resolve().parent / "runs" / "segment" / "Medikal_Vision"

if __name__ == "__main__":
    model = YOLO("yolo11n-seg.pt")
    model.train(
        data=str(DATA_YAML),
        epochs=70,
        imgsz=640,
        batch=16,
        device="0",
        project=str(PROJE),
        name="yolo_akciger_seg_ham",
        patience=10,
        exist_ok=False,
    )
    print("YOLO (ham röntgen) eğitimi tamamlandı.")
