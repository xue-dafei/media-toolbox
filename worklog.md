# 📋 项目开发日志 (Worklog)

## 2026-12-13 (v1.5.2) - 修复大模型精修批次返回空内容导致整体回退的问题

* **问题**：接入智谱 GLM（bigmodel.cn）时第 3 批返回 HTTP 200 但 `content` 为空，`json.loads("")` 抛 `Expecting value: line 1 column 1 (char 0)`，且外层 `except` 把前两批已成功的结果一并丢弃、整篇退回本地断句。
* **根因**：思考型模型（GLM/o 系）的推理 token 计入 `max_tokens` 预算；批次大时思考烧光 8192 预算，正文 JSON 未及输出即被截断（`finish_reason=length`）。
* **修复 1（省 token，治本）**：检测到 bigmodel.cn/zhipu 端点时自动附加 `extra_body={"thinking": {"type": "disabled"}}` 关闭深度思考——字幕对齐是机械任务，无需思考，且显著提速。
* **修复 2（自动重试）**：`content` 为空时打印 `finish_reason` 与思考字数并自动翻倍 token 预算重试一次（8192→16384→32768，可用 `LLM_MAX_TOKENS` 环境变量调基准）。
* **修复 3（批次级降级）**：失败批次仅该批回退本地规则断句，其余批次的大模型结果全部保留；全部批次失败才整体返回 None 走本地断句。时间轴始终由本地从词元回填，混合模式下同步精度不受影响。
* **附带健壮化 (`parse_llm_json_safe`)**：空内容/无 JSON 时抛出含响应预览的可诊断错误；思考标签剥除后无 JSON 时自动回退到原文（含思考区）从最后一个 `{` 向前扫描解析，兼容「JSON 吐在思考区内」与思考区含杂乱大括号的模型行为。

---

## 2026-12-13 (v1.5.1) - 开源整理：GitHub 发布准备

* 添加 `LICENSE`（MIT, Copyright fei）、`.gitignore`（排除 `.env` / `.DS_Store` / Python 缓存）与 `.env.example` 配置模板（真实 `.env` 含密钥，仅本地保留，永不上传）。
* README 更新可选配置说明（`cp .env.example .env`）、修正运行命令为实际文件名 `media-toolbox.py`、追加 License 章节。
* 删除 `work/` 原型目录（探索/对齐脚本与中间 JSON 产物），其逻辑已完整集成为功能 5 模式二（见 v1.5.0）。

---

## 2026-12-13 (v1.5.0) - 「字幕同步」升级双模式：新增参考字幕对齐（源自 work/ 原型）

### 1. 双模式架构 (`action_sync_subtitles` 分发)
* **模式 1 视频音轨对齐**：v1.4.0 的 VAD 互相关 + ASR 语义检查点管线，原样保留，抽出为 `_sync_run_asr_mode`。
* **模式 2 参考字幕对齐 (`sync_align_times_to_reference` / `_sync_run_reference_mode`)**：源自 work/ 目录下针对《Wildwood》字幕的手工对齐原型（explore→align→retime→verify 流水线），集成时去除临时 JSON 中转、合并重复解析、接入现有编码/写回基础设施。全程零 AI 零网络，纯文本算法，秒级完成，无需视频。

### 2. 模式 2 核心管线
* **词元通道 (`sync_cue_tokens`)**：拉丁通道（剥除 `{\...}` 标签、`\N`、`[...]`/`(...)` 标注、♪，小写化）与中文通道（jieba 分词，未装则单字兜底）双轨；以参考字幕主导语言自动选通道，双语目标字幕（中英双语 ASS）天然只取英文行与英文参考对齐。
* **词级全局对齐**：全部词元流 `difflib.SequenceMatcher`（autojunk=False）→ 目标词→参考词索引映射 → 逐 cue 反查参考 cue 区间与 cue 内词偏移，含覆盖率与单调性统计。
* **时间重建**：参考 cue 内按词位分数插值（起于词前沿、止于词后沿），逐条继承参考时间戳；未映射 cue 用「原时间→新时间」线性模型兜底；相邻 cue 重叠取中点劈开（≥10ms 间隙）。
* **QC 与置信度**：映射覆盖率、单调违例数、中位偏移、偏移幅差 p95、漂移率打印报告；低置信（<0.45）默认拒绝写入，需二次确认。
* **写回零损**：复用 `write_subtitle_file`（ASS 非 Dialogue 行与文本字段逐字保留、BOM/CRLF 维持、编码不转），输出 `<原名>_synced` 文件。
* **实测数据（原型阶段）**：1661 条双语 ASS 全部映射成功（100%），线性拟合 k=−0.001033（24fps 字幕对 23.976fps 片源的帧率失配），偏移 +12.99s 并随时间漂移 6.6s——验证该模式对恒定偏移与帧率失配混合场景的适用性。
* 边界：目标字幕须与参考字幕共享文本（双语文件或同语言多版本）；纯中文 ASS 对纯英文 SRT 无共同词元时明确报错并建议改用模式 1。

---

## 2026-12-13 (v1.4.0) - 新增「字幕同步校正」：外挂字幕与电影时间轴自动对齐

### 1. 两阶段混合对齐架构 (`action_sync_subtitles` & `analyze_sync_offset`)
* **阶段一 粗对齐 (`get_sub_vad_density` + `sync_cross_correlate`)**：复用 `fsmn-vad` 分窗扫描全片语音活动（10 分钟窗口 + 5s 重叠，`wave.seek` 按需读取避免长片整载内存），与字幕对话区间各自构建 10ms 分辨率语音密度曲线，FFT 互相关在 ±120s 窗口内搜索最优偏移；余弦相似度归一化峰值 + 远背景显著度评估粗对齐质量。
* **阶段二 语义检查点精修 (`pick_checkpoint_lines` + `sync_asr_checkpoints`)**：按时间轴分槽各选最长台词（默认 6 条，可选 10 条），`wave.seek` 截取预期位置 ±4s 音频转写，difflib 模糊匹配；匹配成功优先用 mlx 词级时间戳对齐首个公共词（词元级精度），否则退化为窗口 RMS 起振沿代理；检查点在**原始字幕时间坐标系**做最小二乘拟合，杜绝粗对齐偏移双重计入。
* **双校正模型**：偏移处处一致 → 恒定偏移模型；偏移随时间线性增长 → 帧率漂移模型（拟合缩放系数 a，如字幕按 23.976fps 制作、片源 25fps），漂移判定同时要求残差受控防误报。

### 2. 中英双 ASR 引擎路由 (`transcribe_checkpoint_audio`)
* 中文字幕 → 复用本地 `SenseVoiceSmall`；英/西文字幕 → 自动调用可选的 `mlx-whisper`（Apple Silicon Metal 加速，默认 `MLX_WHISPER_MODEL=mlx-community/whisper-large-v3-turbo`，`word_timestamps=True` + 语言自动检测），未安装时自动回退 SenseVoiceSmall 并提示。
* **幻觉防护双保险**：窗口有效语音 RMS 占比 < 12% 直接跳过（纯音乐/静音）；识别文本 2~4 字串连打 ≥3 次判为 Whisper 幻觉丢弃，不进拟合。

### 3. 字幕格式与编码兼容 (`parse_subtitle_file` / `write_subtitle_file`)
* 支持 `.srt` / `.ass` / `.ssa`：ASS 解析 `[Events]` 段 Format 行动态映射字段（无 Format 行时用标准兜底布局），剥离 `{\...}` 样式标签与 `\N` 换行后参与匹配。
* **写回零损**：ASS 逐行复制原文只替换 Dialogue 的 Start/End 两个逗号字段（厘秒精度截断防串行越界），样式/特效/karaoke 标签原样保留；SRT 重建正文并保持原双行结构；编码级联识别（UTF-8-BOM/UTF-8/GB18030/Big5/Latin-1），GB18030 简体字幕实测通过；换行符 LF/CRLF 保持不变。
* 结果写入 `*_synced` 新文件，原字幕永不改动；多个字幕文件可共用同一次视频分析结果。

### 4. 交互与置信度兜底
* 每个检查点匹配结果逐条打印（✓/✗ + 剩余偏移或失败原因）；综合匹配率、残差 RMS、检查点离散度计算置信度。
* 低置信（<0.45，典型场景：字幕来自不同剪辑版本）时提供手动输入已知偏移重析或强行应用两条兜底路径。

---

## 2026-12-13 (v1.3.0) - 移除「视频转码」功能，菜单精简为 4 项

### 1. 变更内容
* **删除功能 4 视频转码模块 (`action_transcode_hevc`)**：连同仅服务于该功能的 `check_videotoolbox_hevc` 硬件编码检测函数一并移除，主脚本减少约 115 行；历史实现记录见 v1.0.0 条目，需要转码时可继续使用系统 ffmpeg 命令行。
* **菜单顺位重排**：原「功能 5 视频内封字幕提取」上移为「功能 4」（快捷键 `5` → `4`），主菜单保持 `1-4` 连续编号。
* **文档同步**：更新脚本头部功能清单 docstring 与 README 核心功能章节。

---

## 2026-11-23 (v1.2.0) - 字幕生成新增「吉他弹唱 / 歌曲演唱」专项优化模式

### 1. 针对木吉他弹唱场景的四大核心升级
* **口播 / 弹唱双模式架构 (`action_generate_subtitles` & `extract_timed_tokens`)**：
  * 执行「3. 字幕生成」时新增内容类型路由：`[1] 口播 / 访谈 / 解说` 与 `[2] 吉他弹唱 / 歌曲演唱`，按场景隔离 VAD 参数、声学滤波器与断句策略。
* **木吉他声学人声增强滤波器**：
  * 针对木吉他弹唱频谱特征设计轻量级 FFmpeg 滤波链：`highpass=f=185`（切除木吉他箱体低频共鸣与低音弦嗡鸣）+ `lowpass=f=5800`（过滤钢弦拨弦/指甲摩擦高频杂音）+ `equalizer=f=2200:t=q:w=1.2:g=3.5`（提升人声核心咬字清晰度）+ `acompressor`（压平扫弦动态峰值并托起轻声唱腔）。
  * 增加 `<|nospeech|>` 静音事件过滤，防止纯吉他前奏/间奏独奏段落误触发识别幻觉。
* **起唱瞬态对齐与句尾长拖音保留 (`refine_song_chunk_boundaries` & `smooth_caption_timings`)**：
  * 将歌曲模式 `fsmn-vad` 尾音闭合静音等待阈值提升至 `900ms`，句首前置缓冲扩宽至 `180ms` 并结合 10ms RMS 声学包络向上回溯人声起振沿，解决气声弱起吞头字问题。
  * 句尾向右追踪 `900ms` 渐弱包络并将拖音驻留时间延伸至 `550ms`（安全避让下一句起唱边界），避免歌手尾音未落字幕提前消失。
* **参考歌词（Reference Lyrics）输入与大模型对齐**：
  * 新增多行歌词文本粘贴交互（`prompt_multiline_text`），并在 `refine_captions_with_llm` 中注入标准参考歌词约束，引导大模型按歌词原有换行结构与用字纠偏对齐。

---

## 2026-11-23 (v1.1.0) - 字幕生成接入可选 DeepSeek 词元绑定语义断句与纠偏

### 1. 核心架构升级
* **音画同步与语义精修解耦 (`extract_timed_tokens` + `refine_captions_with_llm`)**：
  * 本地 `fsmn-vad` + `SenseVoiceSmall` 负责锁定每个词元的精确毫秒起止边界（`start` / `end`），绝不由大模型估算时间戳，从根源杜绝音画漂移。
  * 大模型仅接收带唯一整数 `id` 的词元序列，负责结合上下文修正同音错别字、中英文空格与大小写，并按视觉字数上限划分语义意群区间 `[start_id, end_id]`；Python 本地代码再根据返回区间回填真实词元时间戳。
* **无感降级与长视频分批**：
  * 自动读取同目录下的 `.env` 配置（`DEEPSEEK_API_KEY` / `DEEPSEEK_BASE_URL` / `DEEPSEEK_MODEL`），未配置时亦支持交互临时输入或一键跳过回退本地规则断句。
  * 针对长视频自动按停顿阈值切分为多批送审，避免上下文超限。

---

## 2026-11-23 (v1.0.0) - 独立音视频工具箱 (`media_toolbox.py`) 初始版本

### 1. 架构设计与技术选型
* **独立单文件解耦**：构建完全独立、零内部文件依赖的交互式 CLI 工具箱 `media_toolbox.py`。
* **插件化菜单注册表**：设计 `MenuAction` 数据类与 `@register_action` 装饰器路由机制，预留未来平滑扩展新工具的接口。
* **Mac mini M1 (8G) 内存与硬件适配**：
  * `fsmn-vad` + `iic/SenseVoiceSmall` CPU 单例懒加载与 `gc.collect()` 内存回收。
  * `hevc_videotoolbox` 硬件编码对齐原片码率与竖拍旋转元数据，锁定 `hvc1` 标签与 `bt709` 色彩元数据。

### 2. 已落地基础功能模块
* **[功能 1] 视频无损拼接 (`action_concat_videos`)**：支持连续拖拽多个同规格视频，自动转义特殊字符并执行 `ffmpeg concat -c copy` 极速合并。
* **[功能 2] 音频原格式无损提取 (`action_extract_audio`)**：基于 `ffprobe` 自动检测音轨数量，单轨静默直出、多轨交互选择，自动匹配原生封装后缀。
* **[功能 3] 本地字幕生成 (`action_generate_subtitles`)**：支持热词替换表、人工暂停校对 `.srt` 及导出帧边界对齐的 Final Cut Pro 1.10 `.fcpxml`。
* **[功能 4] 高保真视频转码 (`action_transcode_hevc`)**：支持将任意格式视频高质量转码为 `HEVC + AAC` 封装的 `.mp4` 文件。
* **[功能 5] 视频内封字幕提取 (`action_extract_subtitles`)**：自动扫描内封软字幕轨道，单轨直出、多轨可选，自动处理 `mov_text` 到标准 `.srt` 的格式转换。