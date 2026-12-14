import cv2
import numpy as np
from PIL import Image, ImageDraw
import mediapipe as mp

# 縦のサイズに合わせて画像をリサイズする
def scaleToHeight(img, height):
    h, w = img.shape[:2]
    width = round(w * (height / h))
    dst = cv2.resize(img, dsize=(width, height))
    return dst

# RGBA形式に動画を変換する
def convertToRGBA(src, type):
    return Image.fromarray(cv2.cvtColor(src, type)).convert('RGBA')

# 外側の画像をトリミングする
def trimOutside(base, over, loc):
    drw = ImageDraw.Draw(base)
    drw.rectangle([(0, 0), (loc[0]-1, over.size[1]-1)], fill=(0, 0, 0))
    drw.rectangle([(loc[0]+over.size[0], 0), 
                   (base.size[0]-1,over.size[1]-1)], fill=(0, 0, 0))

# 画像のオーバーレイ処理を行う
def overlayImage(src, overlay, location):
    # 画像をPILフォーマットに変換する
    pil_src     = convertToRGBA(src,     cv2.COLOR_BGR2RGB)
    pil_overlay = convertToRGBA(overlay, cv2.COLOR_BGRA2RGBA)
    # 2つのイメージを重ねる
    pil_tmp = Image.new('RGBA', pil_src.size, (0, 0, 0, 0))
    pil_tmp.paste(pil_overlay, location, pil_overlay)
    trimOutside(pil_tmp, pil_overlay, location)
    result_image = Image.alpha_composite(pil_src, pil_tmp)
    # 画像をOpenCVフォーマットに戻したものを返す
    return cv2.cvtColor(np.asarray(result_image), cv2.COLOR_RGBA2BGRA)

# タイマーを減算する
def decrementTimer(timer, image, p_idx):
    h, w = image.shape[:2]
    if timer < 0:
        # タイマーが0を下回ったら写真の番号を更新し、
        # タイマーをリセットする
        p_idx = (p_idx + 1) % len(panels)
        return TIMER_INITIAL_VALUE, p_idx
    elif timer == 30:
        # タイマーが30になったとき、フラッシュ処理を演出
        global still
        still = image
        cv2.rectangle(image, (0, 0), (w, h), (255,255,255), thickness=-1)
        return timer - 1, p_idx
    elif timer < 30:
        # 余韻の部分
        image = still
        return timer - 1, p_idx
 
    # 色を調整して数値を画像の中心に表示する
    d, r = timer // 30, timer % 30
    c = 255 / 60 * r + 128
    cv2.putText(image, org=(int(w/2-100), int(h/2+100)), 
                text=str(d), fontFace=cv2.FONT_HERSHEY_DUPLEX,
                fontScale=10.0, color=(c, c, c), thickness=30,
                lineType=cv2.LINE_AA)
    return timer - 1, p_idx

# 顔ハメパネルのデータを準備
panels = []
panels.append(cv2.imread('image1.png', cv2.IMREAD_UNCHANGED))
panels.append(cv2.imread('image2.png', cv2.IMREAD_UNCHANGED))
panels.append(cv2.imread('image3.png', cv2.IMREAD_UNCHANGED))

# 最初の画像1枚をキャプチャする
cap = cv2.VideoCapture(0)
ret, frame = cap.read()

# キャプチャした画像に合わせて顔ハメパネルのデータをリサイズする
height, width = frame.shape[:2]
for i in range(len(panels)):
    panels[i] = scaleToHeight(panels[i], height)
p_idx = 0
panel = panels[p_idx]
p_height, p_width = panel.shape[:2]

# カウントダウンタイマー
TIMER_INITIAL_VALUE = 119
timer = TIMER_INITIAL_VALUE

with mp.solutions.face_mesh.FaceMesh(max_num_faces=1,
        refine_landmarks=True, min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as face_mesh:

    # キャプチャデバイスが開いている間、ループする
    while cap.isOpened():
        success, image = cap.read()
        if not success:
            print('空のフレームは無視する')
            continue

        # キャプチャした画像を反転し顔ハメパネルを重ねる
        image = cv2.flip(image, 1)
        location = ((width-p_width)//2, 0)
        image = overlayImage(image, panel, location)
        image2 = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 重ねたものに対して顔ランドマーク検出を行う
        results = face_mesh.process(image2)

        # （ホール部分から）顔を判定できたらタイマーを減らす
        if results.multi_face_landmarks != None:
            timer, p_idx = decrementTimer(timer, image, p_idx)
            panel = panels[p_idx]
            p_height, p_width = panel.shape[:2]
        else:
            timer = TIMER_INITIAL_VALUE  # タイマーをリセットする

        # 画像をトリミングする
        image = image[0:p_height, location[0]:location[0]+p_width]
        cv2.imshow('Virtual Face-in-Hole Cutout', image)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
