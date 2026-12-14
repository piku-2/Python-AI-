import cv2
import mediapipe as mp
mp_drawing = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh

# フェイスメッシュオブジェクト等の用意
face_mesh = mp_face_mesh.FaceMesh(min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5)
drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1)

# ビデオキャプチャ用オブジェクトの用意
cap = cv2.VideoCapture(0)

while True:
    success, image = cap.read()
    if not success:
        print('空のフレームは無視する')
        continue

    # 画像を反転し，顔検出処理を行う
    image = cv2.cvtColor(cv2.flip(image, 1), cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = face_mesh.process(image)

    # 画像のフォーマットを変換し，書き込み可にした上で顔メッシュ処理を行う
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    # 顔が（複数）存在する場合
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            mp_drawing.draw_landmarks(
                image=image,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=drawing_spec,
                connection_drawing_spec=drawing_spec)

    # 画像を表示する
    cv2.imshow('MediaPipe FaceMesh', image)

    # キーが押されたら無限ループ終了
    if cv2.waitKey(5) & 0xFF == 27:
        break

# 後処理
face_mesh.close()
cap.release()

