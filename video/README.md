# Lumina-Engine 宣传片（HyperFrames 工程）

> 成片：`out/lumina-engine-promo.mp4` · 1920×1080 · 30 fps · **56.0 s** · 14.0 MB · H.264 + AAC 48 kHz 立体声 · 响度 mean −16.8 dB / 峰值 −1.3 dB
> 旧版（PPT 翻页式）存档为 `out/archive-lumina-engine-intro-old.mp4`

## 这部片子讲什么

一条连续的镜头，不是幻灯片：

| 时间 | 内容 | 素材来源 |
| --- | --- | --- |
| 0–6.4 s | 「没有显卡。8 GB 内存。」开场独白 | 文案 |
| 6.0–13.4 s | 引擎点亮：`--version` → **Build 36**、CPU 后端 haswell、`n_ctx = 32768`、真实训练进度行 | 真实终端输出 |
| 12.8–22.2 s | 从终端「穿屏」进 WebUI：问「唐朝的首都在哪里？」→ 真实回答「长安（今陕西省西安市）」 | `assets/ui_home.png`（本机 8099 真机截图）+ 真实回答 |
| 21.6–30.6 s | 检索证据：**1,721,367** 条本地库、命中「唐朝 / 刘猛（唐朝）」、结论「长安」 | `ragdb` 实测 |
| 30.0–40.2 s | 全中文设置界面 + 「一条命令启动」 | `assets/ui_settings.png`（真机截图） |
| 39.6–47.6 s | 四轮长上下文训练：8K → 16K → 32K → RAG；进度条冲到 **50%** 时有一次「冲破」特写（刻度亮起、白色圆环、卡片 punch-in），数据同步到 63,446 步 / loss 1.675 / acc 66.8% | 真实训练日志 |
| 47.0–52.2 s | 数字：GSM8K 48%、PPL 2.46、解码 +13%、14 个 CPU 变体 | `bench/REPORT_*.md` |
| 51.9–56 s | 字标「LUMINA ENGINE」遮罩从左擦出，随后一道**斜向扫光**掠过字面 + 链接与 Build 36 | 品牌 |

连续性来自三样**全片不切**的东西：背景辉光/网格的缓慢漂移、一条斜向扫光、左侧进度脊线；
段落之间用穿屏（缩放）、横向遮罩、交叠淡出过渡，没有整页平移。

## 文件

| 文件 | 说明 |
| --- | --- |
| `index.html` | 唯一的合成文件（单 composition，`data-duration="56"`） |
| `make_bgm.py` | 配乐生成器（56 s / 96 BPM / Dm→F；felt piano + pad + sub bass + soft pulse + riser/impact + 卷积混响），输出 `assets/bgm.wav` |
| `assets/bgm.wav` | 配乐（48 kHz / 24 bit，−1 dBFS 峰值） |
| `assets/ui_home.png` / `ui_focus.png` / `ui_settings.png` / `ui_settings_focus.png` | 真机 WebUI 截图及其放大裁切 |
| `assets/fonts/*.woff2` | 从系统字体子集化的 Lumina Sans / Lumina Mono（覆盖片中用到的全部字符，云端渲染也不依赖本机字体） |
| `tools/ffmpeg.exe` / `ffprobe.exe` | 本机没有 FFmpeg，这里放一份供渲染使用 |

## 重新生成

```bat
REM 1) 配乐（约 1 分钟）
python make_bgm.py

REM 2) 截图（需要先起 WebUI：Lumina-Engine-server.exe ... --host 127.0.0.1 --port 8099）
REM    用无头 Edge + CDP 抓 ui_home / ui_settings，见 git 历史里的 _shots 脚本

REM 3) 检查（0 error 才能渲染）
set HYPERFRAMES_BROWSER_PATH=C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe
set HYPERFRAMES_FFMPEG_PATH=D:/Lumina-Engine/video/tools/ffmpeg.exe
set HYPERFRAMES_FFPROBE_PATH=D:/Lumina-Engine/video/tools/ffprobe.exe
npx hyperframes check --json

REM 4) 渲染（本机 4 分 15 秒，1680 帧）
npx hyperframes render --quality looks -o out/lumina-engine-promo.mp4

REM 5) 响度（可选，把床推到 −16 LUFS 附近）
ffmpeg -i out/lumina-engine-promo.mp4 -af loudnorm=I=-16:TP=-1.5:LRA=11 -c:v copy -c:a aac -b:a 192k out/_t.mp4
```

配乐无旁白（按需求），只有音乐床与转场 impact/riser；成片响度 mean −16.8 dB、峰值 −1.3 dB。
