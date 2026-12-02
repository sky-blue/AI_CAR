# ============================================================
# Raspberry Pi Car - Virtual Joystick + Synchronized Data Logger
#
# 기능
# 1. Pygame 고정형 가상 조이스틱으로 수동 주행
# 2. 카메라 화면 표시
# 3. 카메라 프레임을 일정한 주기로 저장
# 4. 조이스틱의 시작/이동/해제 입력을 별도 타임스탬프로 저장
# 5. 조작 구간(action episode)의 시작/끝과 최종 입력값 기록
#
# 중요:
# frames.csv의 조이스틱 값은 "그 프레임을 찍은 순간의 입력 상태"일 뿐,
# 그 이미지에 대한 최종 정답(label)이라고 확정한 값이 아니다.
# 이미지와 조이스틱 기록을 모두 보존한 뒤, 나중에 시간차/구간을
# 분석하여 학습용 정답을 만드는 구조다.
# ============================================================


import os
import csv
import cv2
import math
import time
from datetime import datetime
from pathlib import Path


import pygame
import RPi.GPIO as GPIO
import mycamera




# ------------------------------------------------------------
# GPIO 핀 설정 (BCM)
# ------------------------------------------------------------
PWMA = 18
AIN1 = 22
AIN2 = 27


PWMB = 23
BIN1 = 25
BIN2 = 24




# ------------------------------------------------------------
# 모터 설정
# ------------------------------------------------------------
PWM_FREQUENCY = 500
MAX_SPEED = 60          # 초기 테스트용 최대 PWM (%)
TURN_GAIN = 0.70        # 조향 민감도
DEADZONE = 0.08         # 중앙 부근 입력 무시




# ------------------------------------------------------------
# 화면 / 조이스틱 설정
# ------------------------------------------------------------
SCREEN_WIDTH = 1000
SCREEN_HEIGHT = 600


CAMERA_X = 20
CAMERA_Y = 70
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480


JOY_CENTER = (820, 350)
JOY_RADIUS = 105
KNOB_RADIUS = 25


DISPLAY_FPS = 30
SAVE_FPS = 5             # 카메라 이미지 저장 빈도




# ------------------------------------------------------------
# 데이터 저장 설정
# ------------------------------------------------------------
DATASET_ROOT = Path("dataset")
SESSION_NAME = datetime.now().strftime("session_%Y%m%d_%H%M%S")
SESSION_DIR = DATASET_ROOT / SESSION_NAME
IMAGE_DIR = SESSION_DIR / "images"




# ------------------------------------------------------------
# GPIO 초기화
# ------------------------------------------------------------
GPIO.setwarnings(False)
GPIO.setmode(GPIO.BCM)
GPIO.setup(
    [AIN1, AIN2, PWMA, BIN1, BIN2, PWMB],
    GPIO.OUT,
    initial=GPIO.LOW
)


L_Motor = GPIO.PWM(PWMA, PWM_FREQUENCY)
R_Motor = GPIO.PWM(PWMB, PWM_FREQUENCY)
L_Motor.start(0)
R_Motor.start(0)




def set_one_motor(pwm, in1_pin, in2_pin, signed_speed):
    """
    signed_speed:
        양수 = 전진
        음수 = 후진
        0    = 정지
    """
    signed_speed = max(-100.0, min(100.0, float(signed_speed)))


    if abs(signed_speed) < 0.001:
        pwm.ChangeDutyCycle(0)
        return


    pwm.ChangeDutyCycle(abs(signed_speed))


    if signed_speed > 0:
        # 기존 코드의 전진 방향
        GPIO.output(in2_pin, True)
        GPIO.output(in1_pin, False)
    else:
        # 기존 코드의 후진 방향
        GPIO.output(in2_pin, False)
        GPIO.output(in1_pin, True)




def set_motors_signed(left_speed, right_speed):
    """좌우 모터에 각각 -100~100의 부호 있는 PWM 명령 전달."""
    set_one_motor(L_Motor, AIN1, AIN2, left_speed)
    set_one_motor(R_Motor, BIN1, BIN2, right_speed)




def stop_motors():
    set_motors_signed(0, 0)




def joystick_to_motor(steering, throttle):
    """
    steering: -1(왼쪽) ~ +1(오른쪽)
    throttle: -1(후진) ~ +1(전진)


    좌우 차동 구동 방식으로 변환한다.
    반환값은 실제 전달한 좌우 PWM 명령(-MAX_SPEED~MAX_SPEED).
    """
    s = 0.0 if abs(steering) < DEADZONE else steering
    t = 0.0 if abs(throttle) < DEADZONE else throttle


    left = t + s * TURN_GAIN
    right = t - s * TURN_GAIN


    # 좌우 속도의 비율은 유지하면서 최대 크기를 1로 제한
    peak = max(1.0, abs(left), abs(right))
    left /= peak
    right /= peak


    left_pwm = left * MAX_SPEED
    right_pwm = right * MAX_SPEED


    set_motors_signed(left_pwm, right_pwm)
    return left_pwm, right_pwm




def create_csv_writer(file_path, fieldnames):
    file_obj = open(file_path, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
    writer.writeheader()
    file_obj.flush()
    return file_obj, writer




def main_manual():
    # 데이터 폴더 준비
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)


    frames_file = None
    joystick_file = None
    actions_file = None
    camera = None


    pygame.init()


    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("Raspberry Pi Car - Joystick Data Collection")


    clock = pygame.time.Clock()
    title_font = pygame.font.SysFont(None, 30)
    font = pygame.font.SysFont(None, 24)
    small_font = pygame.font.SysFont(None, 19)


    # 조이스틱 상태
    knob_x, knob_y = JOY_CENTER
    dragging = False
    steering = 0.0
    throttle = 0.0


    # 기록 상태
    session_start_mono = time.monotonic()
    frame_id = 0
    last_saved_frame_id = -1
    last_frame_save_time = 0.0
    save_interval = 1.0 / SAVE_FPS


    action_count = 0
    active_action_id = ""
    active_action_start_time = None
    active_action_start_frame = -1
    active_action_peak_steering = 0.0
    active_action_peak_throttle = 0.0
    active_action_final_steering = 0.0
    active_action_final_throttle = 0.0


    last_motor_left = 0.0
    last_motor_right = 0.0


    running = True


    try:
        # 카메라 시작
        camera = mycamera.MyPiCamera(640, 480)


        # CSV 파일 생성
        frames_file, frames_writer = create_csv_writer(
            SESSION_DIR / "frames.csv",
            [
                "frame_id",
                "image",
                "monotonic_time",
                "elapsed_time",
                "wall_time",
                "active_action_id",
                "is_dragging",
                "steering_at_capture",
                "throttle_at_capture",
                "motor_left_pwm",
                "motor_right_pwm",
            ]
        )


        joystick_file, joystick_writer = create_csv_writer(
            SESSION_DIR / "joystick_events.csv",
            [
                "event_id",
                "action_id",
                "event_type",
                "monotonic_time",
                "elapsed_time",
                "wall_time",
                "mouse_x",
                "mouse_y",
                "steering",
                "throttle",
            ]
        )


        actions_file, actions_writer = create_csv_writer(
            SESSION_DIR / "actions.csv",
            [
                "action_id",
                "start_monotonic_time",
                "end_monotonic_time",
                "start_elapsed_time",
                "end_elapsed_time",
                "start_frame_id",
                "end_frame_id",
                "duration_seconds",
                "final_steering",
                "final_throttle",
                "peak_abs_steering",
                "peak_abs_throttle",
            ]
        )


        joystick_event_id = 0


        def elapsed_now():
            return time.monotonic() - session_start_mono


        def log_joystick_event(event_type, mouse_pos=None):
            nonlocal joystick_event_id


            now_mono = time.monotonic()
            if mouse_pos is None:
                mx, my = "", ""
            else:
                mx, my = mouse_pos


            joystick_event_id += 1
            joystick_writer.writerow({
                "event_id": joystick_event_id,
                "action_id": active_action_id,
                "event_type": event_type,
                "monotonic_time": f"{now_mono:.6f}",
                "elapsed_time": f"{now_mono - session_start_mono:.6f}",
                "wall_time": datetime.now().isoformat(timespec="milliseconds"),
                "mouse_x": mx,
                "mouse_y": my,
                "steering": f"{steering:.4f}",
                "throttle": f"{throttle:.4f}",
            })
            joystick_file.flush()


        def update_joystick(mouse_x, mouse_y):
            nonlocal knob_x, knob_y, steering, throttle
            nonlocal active_action_peak_steering, active_action_peak_throttle
            nonlocal active_action_final_steering, active_action_final_throttle


            dx = mouse_x - JOY_CENTER[0]
            dy = mouse_y - JOY_CENTER[1]
            distance = math.hypot(dx, dy)


            # 조작점이 원 밖으로 나가지 않도록 제한
            if distance > JOY_RADIUS:
                scale = JOY_RADIUS / distance
                dx *= scale
                dy *= scale


            knob_x = int(JOY_CENTER[0] + dx)
            knob_y = int(JOY_CENTER[1] + dy)


            steering = max(-1.0, min(1.0, dx / JOY_RADIUS))
            throttle = max(-1.0, min(1.0, -dy / JOY_RADIUS))


            active_action_peak_steering = max(
                active_action_peak_steering, abs(steering)
            )
            active_action_peak_throttle = max(
                active_action_peak_throttle, abs(throttle)
            )
            active_action_final_steering = steering
            active_action_final_throttle = throttle


        def finish_action():
            """
            조이스틱을 놓은 순간 하나의 조작 구간을 종료한다.
            최종값은 actions.csv에 기록하지만, 구간 내 모든 이미지에
            이 최종값을 정답으로 복사하지 않는다.
            """
            nonlocal active_action_id, active_action_start_time
            nonlocal active_action_start_frame
            nonlocal active_action_final_steering, active_action_final_throttle


            if not active_action_id:
                return


            end_mono = time.monotonic()
            duration = end_mono - active_action_start_time


            actions_writer.writerow({
                "action_id": active_action_id,
                "start_monotonic_time": f"{active_action_start_time:.6f}",
                "end_monotonic_time": f"{end_mono:.6f}",
                "start_elapsed_time": f"{active_action_start_time - session_start_mono:.6f}",
                "end_elapsed_time": f"{end_mono - session_start_mono:.6f}",
                "start_frame_id": active_action_start_frame,
                "end_frame_id": last_saved_frame_id,
                "duration_seconds": f"{duration:.4f}",
                "final_steering": f"{active_action_final_steering:.4f}",
                "final_throttle": f"{active_action_final_throttle:.4f}",
                "peak_abs_steering": f"{active_action_peak_steering:.4f}",
                "peak_abs_throttle": f"{active_action_peak_throttle:.4f}",
            })
            actions_file.flush()


            active_action_id = ""
            active_action_start_time = None
            active_action_start_frame = -1


        while running:
            # ------------------------------------------------
            # 1. 이벤트 처리
            # ------------------------------------------------
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False


                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE:
                        # 비상 정지 및 현재 조작 구간 종료
                        if dragging:
                            log_joystick_event("EMERGENCY_STOP")
                            finish_action()
                        dragging = False
                        steering = 0.0
                        throttle = 0.0
                        knob_x, knob_y = JOY_CENTER
                        stop_motors()


                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    mx, my = event.pos
                    distance_to_knob = math.hypot(
                        mx - knob_x, my - knob_y
                    )


                    # 노브 근처를 눌렀을 때만 조작 시작
                    if distance_to_knob <= KNOB_RADIUS + 18 and not dragging:
                        dragging = True
                        action_count += 1
                        active_action_id = f"A{action_count:06d}"
                        active_action_start_time = time.monotonic()
                        active_action_start_frame = frame_id + 1


                        active_action_peak_steering = 0.0
                        active_action_peak_throttle = 0.0
                        active_action_final_steering = steering
                        active_action_final_throttle = throttle


                        log_joystick_event("START", event.pos)


                elif event.type == pygame.MOUSEMOTION and dragging:
                    update_joystick(*event.pos)
                    log_joystick_event("MOVE", event.pos)


                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    if dragging:
                        # 놓기 직전의 마지막 입력값을 기록
                        log_joystick_event("RELEASE", event.pos)
                        finish_action()


                    dragging = False
                    steering = 0.0
                    throttle = 0.0
                    knob_x, knob_y = JOY_CENTER
                    stop_motors()


                elif event.type == pygame.WINDOWFOCUSLOST:
                    # 창 포커스를 잃으면 안전을 위해 정지
                    if dragging:
                        log_joystick_event("FOCUS_LOST")
                        finish_action()
                    dragging = False
                    steering = 0.0
                    throttle = 0.0
                    knob_x, knob_y = JOY_CENTER
                    stop_motors()


            # ------------------------------------------------
            # 2. 카메라 프레임 읽기
            # ------------------------------------------------
            if camera is not None and camera.isOpened():
                ret, frame = camera.read()
            else:
                ret, frame = False, None


            frame_mono = time.monotonic()


            # ------------------------------------------------
            # 3. 모터 제어
            # ------------------------------------------------
            if dragging:
                last_motor_left, last_motor_right = joystick_to_motor(
                    steering, throttle
                )
            else:
                stop_motors()
                last_motor_left = 0.0
                last_motor_right = 0.0


            # ------------------------------------------------
            # 4. 일정 주기로 원본 프레임 저장
            # ------------------------------------------------
            if ret:
                frame = cv2.flip(frame, -1)


                if frame_mono - last_frame_save_time >= save_interval:
                    frame_id += 1
                    image_name = f"frame_{frame_id:06d}.jpg"
                    image_path = IMAGE_DIR / image_name


                    # 저장 이미지에는 화면 표시용 글자를 덧씌우지 않음
                    cv2.imwrite(
                        str(image_path),
                        frame,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 95]
                    )


                    frames_writer.writerow({
                        "frame_id": frame_id,
                        "image": f"images/{image_name}",
                        "monotonic_time": f"{frame_mono:.6f}",
                        "elapsed_time": f"{frame_mono - session_start_mono:.6f}",
                        "wall_time": datetime.now().isoformat(timespec="milliseconds"),
                        "active_action_id": active_action_id,
                        "is_dragging": int(dragging),
                        "steering_at_capture": f"{steering:.4f}",
                        "throttle_at_capture": f"{throttle:.4f}",
                        "motor_left_pwm": f"{last_motor_left:.2f}",
                        "motor_right_pwm": f"{last_motor_right:.2f}",
                    })
                    frames_file.flush()


                    last_saved_frame_id = frame_id
                    last_frame_save_time = frame_mono


                # 화면에 카메라 영상 표시
                display_frame = cv2.resize(
                    frame, (CAMERA_WIDTH, CAMERA_HEIGHT)
                )
                display_rgb = cv2.cvtColor(
                    display_frame, cv2.COLOR_BGR2RGB
                )
                camera_surface = pygame.surfarray.make_surface(
                    display_rgb.swapaxes(0, 1)
                )
                screen.blit(camera_surface, (CAMERA_X, CAMERA_Y))
            else:
                screen.fill((28, 30, 36))
                warning = font.render(
                    "Camera frame unavailable",
                    True,
                    (255, 100, 100)
                )
                screen.blit(warning, (CAMERA_X, CAMERA_Y))


            # ------------------------------------------------
            # 5. UI 그리기
            # ------------------------------------------------
            pygame.draw.rect(
                screen, (28, 30, 36),
                (0, 0, SCREEN_WIDTH, 55)
            )


            title = title_font.render(
                "Virtual Joystick - Data Collection",
                True,
                (245, 245, 245)
            )
            screen.blit(title, (20, 18))


            # 조이스틱 바깥 원 / 축 / 노브
            pygame.draw.circle(
                screen, (105, 115, 130),
                JOY_CENTER, JOY_RADIUS, 5
            )
            pygame.draw.line(
                screen, (65, 75, 88),
                (JOY_CENTER[0] - JOY_RADIUS, JOY_CENTER[1]),
                (JOY_CENTER[0] + JOY_RADIUS, JOY_CENTER[1]), 1
            )
            pygame.draw.line(
                screen, (65, 75, 88),
                (JOY_CENTER[0], JOY_CENTER[1] - JOY_RADIUS),
                (JOY_CENTER[0], JOY_CENTER[1] + JOY_RADIUS), 1
            )


            knob_color = (70, 160, 245) if dragging else (115, 130, 150)
            pygame.draw.circle(
                screen, knob_color, (knob_x, knob_y), KNOB_RADIUS
            )
            pygame.draw.circle(
                screen, (230, 235, 245),
                (knob_x, knob_y), KNOB_RADIUS, 2
            )


            # 제어값 / 기록 상태
            info_lines = [
                f"Steering: {steering:+.2f}",
                f"Throttle: {throttle:+.2f}",
                f"Left PWM: {last_motor_left:+.1f}",
                f"Right PWM: {last_motor_right:+.1f}",
                f"Saved frames: {frame_id}",
                f"Action: {active_action_id if active_action_id else 'None'}",
                f"Recording: {'YES' if dragging else 'READY'}",
            ]


            for index, line in enumerate(info_lines):
                color = (120, 220, 150) if (
                    line.startswith("Recording: YES")
                ) else (225, 230, 238)


                text_surface = font.render(line, True, color)
                screen.blit(text_surface, (710, 485 + index * 23))


            help_text = small_font.render(
                "Drag the knob | Release = stop | SPACE = emergency stop | ESC = quit",
                True,
                (190, 195, 205)
            )
            screen.blit(help_text, (20, 565))


            pygame.display.flip()
            clock.tick(DISPLAY_FPS)


    finally:
        # 어떤 종료 상황에서도 모터 정지
        stop_motors()


        # 종료 도중 드래그 중이었다면 조작 구간을 닫아 기록
        try:
            if dragging and active_action_id and actions_file is not None:
                log_joystick_event("PROGRAM_EXIT")
                finish_action()
        except Exception:
            pass


        if frames_file is not None:
            frames_file.close()
        if joystick_file is not None:
            joystick_file.close()
        if actions_file is not None:
            actions_file.close()


        if camera is not None:
            camera.release()


        L_Motor.stop()
        R_Motor.stop()
        GPIO.cleanup()


        pygame.quit()


        print("\n주행 및 데이터 수집 종료")
        print(f"저장 위치: {SESSION_DIR.resolve()}")




if __name__ == "__main__":
    main_manual()




