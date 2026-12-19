# Fancam Solo · 单人直拍提取

在一段多人直拍里点选一位舞者，选择要保留的身体部位和要排除的旁人。Fancam Solo 用 [SAM 2.1 Small](https://github.com/facebookresearch/sam2) 向前、向后跟踪这位舞者，把人物轮廓以外的画面替换为纯色或渐变背景。

适合整理舞蹈练习片段、做动作参考，或为《燕云十六声》戏乐等动作识别工具准备单人素材。标注和视频处理都在本机完成。无需账号或在线推理服务。

**想保留舞步节拍，先看原节拍版。** 如果主角被完全挡住，任何单机位抠像都无法还原那几帧里没拍到的动作。可以手动选定遮挡区间，另存一份用邻近画面衔接的修补版。

| 输出 | 处理方式 | 使用建议 |
| --- | --- | --- |
| 原节拍版 `solo.mp4` | 逐帧抠出主角可见的部分，保持原时序 | 练舞对拍、动作识别、检查跟踪效果 |
| 修补版 `repaired.mp4` | 在指定区间放慢相邻画面并短暂交叉淡化，原声不变 | 短暂遮挡时改善观看连贯性，局部动作会偏离原节奏 |
| 复查记录 `review.json` | 列出人物面积异常偏小、修补版改动节奏的时间段 | 快速定位可能跟丢或需要重新标注的地方 |

## 第一次使用

建议先截取 5 到 10 秒试跑，确认跟踪对象、脚部和背景，再处理整段视频。下面的命令都在项目根目录执行。

### 1. 准备环境

推荐 Python 3.12、Git 和 NVIDIA 显卡。默认优先用 CUDA，找不到时改用 CPU。长视频在 CPU 上可能很慢。需要能下载 Python 依赖、SAM 2 源码和模型权重。音视频处理使用 PyAV 和 imageio-ffmpeg。

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
$env:SAM2_BUILD_CUDA = "0"
python -m pip install --no-build-isolation -r requirements.txt
New-Item -ItemType Directory -Force -Path weights
curl.exe -fL https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt -o weights/sam2.1_hiera_small.pt
```

若 PowerShell 不允许激活虚拟环境，可以跳过激活，把后续命令中的 `python` 换成 `.\.venv\Scripts\python.exe`。

**Linux / WSL2**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
SAM2_BUILD_CUDA=0 python -m pip install --no-build-isolation -r requirements.txt
mkdir -p weights
curl -fL https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt -o weights/sam2.1_hiera_small.pt
```

上面的 PyTorch 命令适用于匹配 CUDA 12.8 的环境。使用其他驱动环境或仅用 CPU 时，请按 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) 选择匹配的 torch 和 torchvision。关闭 `SAM2_BUILD_CUDA` 只跳过上游可选的自定义扩展，仍可使用 GPU 推理。遇到原生 Windows 构建问题可参考 [SAM 2 安装说明](https://github.com/facebookresearch/sam2/blob/main/INSTALL.md) 使用 WSL2。

```bash
python -c "import torch, sam2, cv2, av, imageio_ffmpeg; print('CUDA', torch.cuda.is_available())"
python -m fancam_solo --help
```

默认权重文件是 `weights/sam2.1_hiera_small.pt`。本项目调用 SAM 2 的内部推理接口，在 [requirements.txt](requirements.txt) 中固定了上游提交。换用不同模型规格或更新 SAM 2 前，请同时检查配置、权重和接口。

### 2. 在视频上选人

1. 在本地用 Chrome 或 Edge 打开 [annotate.html](annotate.html)。选择“打开本地视频”，载入原片。直接双击下载后的 HTML 文件即可，无需启动服务器。
2. 暂停在主角清晰的画面。用绿色保留点标记头部、躯干和腿部，尽量点在衣服或身体内部。右键点击旁人，或切换到红色排除点。
3. 在换位、转身或遮挡结束后，再选几帧标记**同一位主角**。标记帧不必从第 0 秒开始。可点击已有标记返回对应时间，撤销点或删除整组。
4. 需要修补时，用“标起点”选择遮挡前最后一帧清晰画面，用“标终点”选择主角恢复清晰的第一帧。不需要修补时直接跳过。
5. 下载 `points.json`，把它和要处理的 `input.mp4` 放到项目根目录，或在命令中填写实际路径。关闭网页前先保存标注。

### 3. 导出单人视频

保留原节拍并生成复查记录。

```bash
python -m fancam_solo input.mp4 --points points.json -o output/solo.mp4 --report output/review.json
```

如果标注时已经选好修补区间，以下命令一次跟踪即可导出两个版本。两条示例命令可任选其一。

```bash
python -m fancam_solo input.mp4 --points points.json -o output/solo-stage.mp4 --background stage --repaired output/repaired.mp4 --report output/review-stage.json
```

首帧主角居中、全身入镜时，可以先试用 [中心点示例](examples/center.json)。示例只在两个固定位置点选，不会自动判断谁是领舞。

```bash
python -m fancam_solo input.mp4 --points examples/center.json -o output/quick.mp4
```

程序自动创建输出目录，遇到同名文件会停止。路径含空格时请加双引号。一次运行处理一个视频、一位主角。提取同场其他舞者时，请换用对应的标注文件和输出名。

## 常用选项

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--points` | 必填 | 标注 JSON |
| `-o` 或 `--output` | 必填 | 原节拍版 MP4 |
| `--background` | `gray` | `gray` 灰、`green` 绿、`black` 黑、`stage` 舞台渐变 |
| `--repaired` | 关闭 | 另存修补版 MP4，需要配置 `bridges` |
| `--report` | 关闭 | 输出复查记录 JSON |
| `--device` | `auto` | `auto`、`cuda`、`cpu` |
| `--size` | `640` | 模型输入边长，可选 512、640、768、1024，不改变成片分辨率 |
| `--checkpoint` | `weights/sam2.1_hiera_small.pt` | 本地 SAM 2.1 Small 权重路径 |
| `--temp-dir` | 系统临时目录 | 已存在的临时目录，用于存放缩小后的 JPEG 帧 |

## 标注文件

以下 [换位示例](examples/crossing.json) 适用于演示格式。请按自己的画面调整时间和坐标。

```json
{
  "anchors": [
    {"time": 0, "keep": [[0.50, 0.23], [0.50, 0.42]], "drop": [[0.79, 0.4]]},
    {"time": 4.2, "keep": [[0.38, 0.22], [0.40, 0.43]], "drop": [[0.65, 0.38]]}
  ],
  "bridges": [[3.20, 3.75]]
}
```

- `time` 以秒为单位，从第一帧开始。落在同一帧的点应合并为一组。
- `keep` 每帧至少一个正点，`drop` 为可选负点。坐标依次为水平和垂直比例，左上角为 `[0, 0]`，右下角为 `[1, 1]`。
- `bridges` 是按时间升序排列的清晰画面端点对，每对之间至少隔一帧，区间不能重叠。只有指定 `--repaired` 才会生成修补版。
- `small_mask_seconds` 标出主体面积小于全片中位面积 40% 或画面面积 1% 的区间。远景也可能触发提示，跟错相似体型的人则可能漏报。
- `retimed_seconds` 包含修补区间和两侧的过渡帧。报告时间采用左闭右开区间，单位为秒。

## 工作原理

1. **解码与检查**　[video.py](fancam_solo/video.py) 检查分辨率和帧时间戳，缓存缩略帧用于双向跟踪。合成时重新解码原视频。
2. **人物跟踪**　[tracker.py](fancam_solo/tracker.py) 从手动标记帧出发，向前和向后跟踪到相邻标记的中点。保留近邻标记和有限的历史特征，避免整段原始视频常驻显存。
3. **边缘处理**　[matte.py](fancam_solo/matte.py) 结合前后帧修正孤立闪烁，清除小碎片，用画面亮度细化轮廓。舞台模式从两侧采样颜色生成渐变背景。
4. **遮挡修补**　[plan.py](fancam_solo/plan.py) 只在指定区间生成慢放和淡化计划。不生成新动作，不改变视频总帧数。
5. **编码**　输出 H.264 MP4。保留第一条音轨，AAC 直接复制，其他音频转为 AAC。无音轨输入保持静音。

## 已知限制与排查

| 现象 | 建议 |
| --- | --- |
| 换位后跟到了旁人 | 在换位前后各加一组标记，给旁人的上身加排除点 |
| 头发、袖口、鞋子消失 | 在清晰帧补点，尝试 `--size 768`。完全被挡住时只能换片段或做时间衔接 |
| 修补段出现重影或动作变慢 | 选姿态相近的两个端点，缩短区间。动作识别优先检查原节拍版 |
| 背景偏色或闪动 | 改用 `--background gray`。舞台模式会受到边缘灯光与旁人衣服颜色影响 |
| 视频有旋转标记或可变帧率 | 先把旋转写入画面并转换为固定帧率、偶数宽高的 MP4，再对转换后的文件标注 |
| 显存、内存或临时空间不足 | 降低 `--size`，用 `--temp-dir` 指定其他磁盘，或按镜头分段处理 |
| Windows 构建 SAM 2 时提示找不到临时目录下的 `.whl` 文件 | 尝试缩短项目路径和 pip 临时路径。下面的命令只影响当前 PowerShell 会话 |

```powershell
$env:TEMP = (New-Item -ItemType Directory -Path "$HOME\pip-tmp" -Force).FullName
$env:TMP = $env:TEMP
$env:SAM2_BUILD_CUDA = "0"
python -m pip install --no-build-isolation -r requirements.txt
```

背景替换会一起隐藏舞台细节、角标和字幕。遮挡、快速运动和同色服装可能导致轮廓缺口、短暂消失或旁人残留。请人工复查成片。项目未接入游戏客户端，也不保证第三方动作识别结果。

## 验证与开发

```bash
python -m unittest discover -s tests -v
```

测试覆盖坐标与区间校验、双向跟踪范围、遮挡衔接、蒙版清理、静音双版本导出和文件覆盖保护。导出测试用合成画面和模拟蒙版，不需要下载模型权重。实际跟踪效果需用有权处理的视频单独验证。

在 Windows、Python 3.12、PyTorch 2.8.0 + CUDA 12.8、RTX 3060 上，用一段 540 × 960、144 帧的直拍验证过双版本导出。两个文件都能完整解码，帧数、帧率及 AAC 音频包与样片一致。这是一次短片验证，长视频的质量仍取决于标注和遮挡情况。

## 致谢与素材

人物分割使用 [Meta SAM 2](https://github.com/facebookresearch/sam2)，视频处理使用 [PyAV](https://github.com/PyAV-Org/PyAV)、[OpenCV](https://github.com/opencv/opencv) 和 [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg)。模型、第三方依赖和视频素材均未随仓库分发。请只处理和发布有权使用的内容。
