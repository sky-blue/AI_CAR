"""저장된 주행 이미지 한 장에서 조향과 가속을 예측합니다."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="수집 코드에서 저장한 이미지 경로")
    parser.add_argument(
        "--model", type=Path, default=Path("outputs/robot_model.keras"),
        help="학습이 끝난 .keras 모델 경로 (기본값: %(default)s)",
    )
    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"이미지 파일을 찾을 수 없습니다: {args.image}")
    if not args.model.is_file():
        parser.error(f"학습 모델을 찾을 수 없습니다: {args.model}")

    import cv2
    import numpy as np
    from tensorflow import keras

    frame = cv2.imread(str(args.image))
    if frame is None:
        parser.error(f"이미지를 읽을 수 없습니다: {args.image}")

    # 수집 코드에서 이미 회전한 이미지에 학습 노트북과 같은 전처리를 적용합니다.
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (128, 96))
    # 픽셀 정규화는 모델 안의 Rescaling 층에서 처리합니다.
    try:
        model = keras.models.load_model(args.model, compile=False)
        prediction = np.asarray(model(resized[np.newaxis, ...], training=False))
    except (OSError, ValueError) as error:
        parser.error(f"학습 모델을 실행할 수 없습니다 ({args.model}): {error}")

    if prediction.shape != (1, 2) or not np.isfinite(prediction).all():
        parser.error("모델은 유한한 조향·가속 값 두 개를 출력해야 합니다.")

    steering, throttle = prediction[0]
    print(f"조향: {steering:+.4f}")
    print(f"가속: {throttle:+.4f}")


if __name__ == "__main__":
    main()
