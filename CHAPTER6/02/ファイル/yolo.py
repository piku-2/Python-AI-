from ultralytics import YOLO

# YOLOのモデルをロード
model = YOLO('yolo11n.pt')

# 対象とする画像から物体を認識する
results = model('sea.jpg')

# 結果の可視化
for result in results:
    result.show()
