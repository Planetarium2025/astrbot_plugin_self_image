# 更新日志

## 1.0.1

- 状态文件 self_image.json 改存到 data/plugin_data/astrbot_plugin_self_image/，不再写入 data/plugins 或插件自身目录，符合插件市场持久化路径规范。
- 权重、预设图库与索引的默认根目录同样改到 data/plugin_data/astrbot_plugin_self_image/；self_image_data_root 只接受该目录下的相对子目录名，绝对路径与 .. 会被忽略；旧版 ~/.astrbot_core_auth_assets 在首次加载时自动迁移。
- 去掉导入期对 HF_ENDPOINT 的全局设置，避免影响同进程其他组件；下载时仍按 self_image_mirror_url 临时设置。
- image_memory.py 改用 importlib 标准方式加载，不再使用 exec。
- 临时内容块标记同时兼容 mark_as_temp 与 make_as_temp 两个名称。

## 1.0.0

- 首个开源版本，支持本地 CLIP 形象判别、索引管理与镜像下载。
