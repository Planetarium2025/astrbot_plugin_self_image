# 更新日志

## 1.0.1

- 状态文件 self_image.json 改存到 data/plugin_data/astrbot_plugin_self_image/，不再写入 data/plugins 或插件自身目录，符合插件市场持久化路径规范。
- 临时内容块标记同时兼容 mark_as_temp 与 make_as_temp 两个名称。

## 1.0.0

- 首个开源版本，支持本地 CLIP 形象判别、索引管理与镜像下载。
