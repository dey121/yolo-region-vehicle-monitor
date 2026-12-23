import cv2
import csv
from datetime import datetime
from ultralytics import solutions

# ============ 配置区 ============
VIDEO_SOURCE = "traffic.mp4"          # 替换为你的视频路径或摄像头URL
MODEL_PATH = "yolo26s.pt"             # 检测模型
OUTPUT_VIDEO = "monitor_output.avi"
LOG_FILE = "occupancy_log.csv"

# 定义监测区域（多边形顶点坐标，根据实际画面调整）
REGIONS = {
    "lane_A": [(100, 200), (400, 200), (400, 450), (100, 450)],
    "lane_B": [(450, 200), (750, 200), (750, 450), (450, 450)],
    "loading_zone": [(200, 50), (600, 50), (600, 180), (200, 180)],
}

# 各区域车辆数告警阈值
THRESHOLDS = {
    "lane_A": 5,
    "lane_B": 5,
    "loading_zone": 3,
}

# COCO 车辆类别：2=car, 3=motorcycle, 5=bus, 7=truck
VEHICLE_CLASSES = [2, 3, 5, 7]
# ================================


def main():
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    assert cap.isOpened(), f"无法打开视频源: {VIDEO_SOURCE}"

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    writer = cv2.VideoWriter(
        OUTPUT_VIDEO,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h),
    )

    # 初始化  RegionCounter
    counter = solutions.RegionCounter(
        model=MODEL_PATH,
        region=REGIONS,
        classes=VEHICLE_CLASSES,
        show=False,
    )

    # 初始化日志
    log_f = open(LOG_FILE, "w", newline="", encoding="utf-8")
    log_writer = csv.writer(log_f)
    log_writer.writerow(["timestamp", "region", "count", "threshold", "alert"])

    frame_idx = 0
    alert_count = 0

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        results = counter(frame)
        region_counts = results.region_counts  # dict: region_name -> count

        # 告警检测与日志记录
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for region_name, count in region_counts.items():
            threshold = THRESHOLDS.get(region_name, 999)
            alert = count > threshold
            if alert:
                alert_count += 1
                # 在画面上叠加告警提示
                cv2.putText(
                    results.plot_im,
                    f"ALERT: {region_name} ({count}>{threshold})",
                    (20, 40 + alert_count * 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )
            log_writer.writerow([timestamp, region_name, count, threshold, alert])

        writer.write(results.plot_im)
        frame_idx += 1

        if frame_idx % 30 == 0:
            print(f"[{timestamp}] 已处理 {frame_idx} 帧 | 当前计数: {region_counts}")

    cap.release()
    writer.release()
    log_f.close()
    print(f"处理完成。输出视频: {OUTPUT_VIDEO} | 日志: {LOG_FILE}")


if __name__ == "__main__":
    main()