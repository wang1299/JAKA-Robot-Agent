"""CLI registry. Listing commands must never load cameras, drivers or GPU models."""

COMMANDS = {
    "demo": ("web.demo", "离线场景回放，仅监听本机，无需模型和硬件"),
    "vision": ("web.server", "JAKA Vision 智能体，使用 --mock 进行模拟"),
    "mapping": ("mapping.workbench", "建图工作台，默认端口 9002，访问 /mapping"),
    "retrieval": ("retrieval.sahi.server", "单卡 GPU 上的 SAHI 检索服务"),
    "camera-relay": ("mapping.rgbd.camera_relay", "树莓派 RGB-D 相机中继"),
    "map-queue": ("scene_graph.boxfusion.queue", "BoxFusion 增量地图队列"),
    "bridge": ("scene_graph.bridge", "BoxFusion 流式建图桥接"),
    "compare": ("scene_graph.compare", "离线比较局部地图"),
    "pointcloud": ("reconstruction.reconstruct_atlas", "从已配准数据融合点云"),
    "merge-atlas": ("reconstruction.merge_workbench_atlas", "合并工作台建图批次"),
    "export-v3": ("reconstruction.export_infinisplat", "导出 InfiniSplat v3 的输入"),
    "combine": ("reconstruction.combine_mapping_sessions", "合并历史采集数据"),
    "planner": ("agent.diagnostics", "规划与执行诊断，cmds 只打印示例，实机子命令可能移动底盘"),
    "legacy-capture": ("mapping.legacy_capture", "旧版手动采集，需独立的采集程序"),
}
