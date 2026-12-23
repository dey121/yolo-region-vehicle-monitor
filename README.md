# 区域车辆占用监测与超限告警系统

基于 Ultralytics YOLO 的 RegionCounter 扩展实现。

## 原项目
https://github.com/ultralytics/ultralytics

## 扩展功能
- 多区域独立车辆计数
- 各区域独立阈值配置与超限告警
- 告警画面叠加显示
- CSV 结构化日志输出

## 运行步骤
1. 安装依赖：pip install ultralytics opencv-python pandas
2. 准备测试视频 traffic.mp4
3. 运行：python vehicle_region_monitor.py
4. 输出：monitor_output.avi、occupancy_log.csv

## 作者
姓名：邓湘  学号：2429020004