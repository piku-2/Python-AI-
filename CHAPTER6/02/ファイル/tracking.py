import cv2
from ultralytics import YOLO

# YOLO11モデルの取得
model = YOLO('yolo11n.pt')

# カメラからの画像を取得
cap = cv2.VideoCapture(0)

while cap.isOpened():
    # 動画フレームを1枚読み込む。読み込みが続く限り処理を続ける
    success, frame = cap.read()

    if success:
        # トラッキングモードで物体を検出する
        results = model.track(frame, persist=True)

        # 結果の可視化
        annotated_frame = results[0].plot()

        # アノテーションフレームの描画
        cv2.imshow('YOLO11 Tracking', annotated_frame)

        # 'q'キーで終了
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    else:
        break

# リソースのリリース
cap.release()
cv2.destroyAllWindows()
