<p align="center"><img src="logo.png" width="180" alt="astrbot_plugin_self_image"></p>

# 自我形象判别 astrbot_plugin_self_image

用本地 CLIP 模型判断用户发来的图片是不是机器人自己。纯本地推理，不调用云端视觉 API，不增加聊天 token。缺少模型或依赖时静默不可用，不影响正常聊天。

## 前置关系

本插件可独立运行，core_auth 为软依赖：

| 插件 | 作用 |
| --- | --- |
| astrbot_plugin_core_auth | 提供管理员与超级管理员判定，缺失时管理指令仅内置超管可用 |

## 安装

1. 将本目录放入 AstrBot 的 data/plugins/ 下。
2. 在管理面板重载插件，配置页会自动生成。
3. 准备好预设形象图并建立索引，见下方教程。

## 使用教程

### 第一步：准备预设形象图

发送 selfimage 指令，回复中会给出放图目录的完整路径。把机器人自己的图片放进该目录，建议 5~30 张，覆盖不同角度、表情和画风，支持 png、jpg、jpeg、webp、gif、bmp。

### 第二步：下载模型权重

发送 selfimage download，插件会通过镜像站下载 CLIP 权重，体积约 100~600MB，耗时取决于网络。服务器无法出网时，可在能联网的机器上下载同模型目录，整体拷贝到指令给出的权重目录。

### 第三步：建立索引

发送 selfimage rebuild，插件会编码全部预设图并建立向量索引。之后每次换图都要重新执行一次。

### 日常使用

- addressed 模式（默认）：只有机器人被 @、被叫名字、被回复或使用指令前缀时才判别图片，省算力、不乱插话。
- all 模式：对所有图片消息都判别。
- 判别结果默认只写日志、不注入上下文，模型只评价图片本身，避免把话题引到是不是我上面。需要注入判定时打开 self_image_inject_note。

## 管理指令

| 指令 | 作用 |
| --- | --- |
| selfimage | 查看图库、权重与索引状态 |
| selfimage rebuild | 重建索引 |
| selfimage download | 通过镜像下载权重 |

兼容 admin selfimage 的纯文本写法。

## 配置说明

| 配置项 | 含义 |
| --- | --- |
| self_image_enabled | 总开关 |
| self_image_mode | addressed 或 all |
| self_image_refs_dir | 预设形象图目录 |
| self_image_model_id | CLIP 模型名称 |
| self_image_confident_threshold | 判定是自己的相似度阈值 |
| self_image_borderline_threshold | 判定有点像的相似度阈值 |
| self_image_max_per_message | 单条消息最多判别图片数 |
| self_image_inject_not_self | 无关图片是否注入评价提示 |
| self_image_inject_note | 判别结果是否注入上下文 |
| self_image_local_files_only | 仅使用本地权重、不联网 |
| self_image_mirror_url | 权重下载镜像 |
| self_image_data_root | 资产存放根目录（plugin_data 下的相对子目录名） |
| self_image_debug_log | 是否输出判别日志 |
| insult_target_names | 机器人名字或称呼列表 |
| wake_context_mark_temp | 注入内容标记为临时 |

## 注意事项

- 权重、图库和索引默认放在 data/plugin_data/astrbot_plugin_self_image，插件更新不会删除；旧版用户主目录下的 .astrbot_core_auth_assets 会在首次加载时自动迁移过来。
- 首次加载模型会占用一定内存并耗时，状态查询不会加载模型，避免卡住机器人。
- 可选依赖为 torch、transformers、onnxruntime、PIL、numpy，缺失时功能自动停用。
