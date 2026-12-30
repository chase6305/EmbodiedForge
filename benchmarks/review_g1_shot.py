"""Build a file:// review of a recorded G1 lift, trajectory fit and ONNX validation."""

import argparse
import json
from pathlib import Path

from embodiedforge.runtime.hashing import file_sha256

CLIPS = {
    "clean": (
        "投篮成片",
        "原速与慢放",
        "先看一次完整投篮，再看 16 个投篮点的叠加。每个球来自独立仿真，手部慢放每帧前进一个物理步。",
    ),
    "near/entry/clean": (
        "左右手同步慢放",
        "弧线校准后的完整投篮",
        "7.60 秒起，左右两个机位对准同一球的扶球手和投篮手。每帧前进 2 毫秒。全景中的 16 个站位来自独立仿真。",
    ),
    "near/entry/guide_training": (
        "左手为什么回碰",
        "两次出手的撤手训练",
        "先看小指在无名指离开后如何回碰，再看调整中途出现的新问题。固定两球各自的时刻，可比较每一次训练更新。下方剖面同时标出手模和碰撞体。",
    ),
    "near/entry/hand_camera": (
        "四机位看指尖",
        "接球、举球、撤手与出手",
        "同一次出手，从全景切到右手、左手和右手指尖。可切换到相同时刻的另一个机位，核对指尖法向力、手模与碰撞体的间隙。",
    ),
    "near/entry/fingertips": (
        "右手贴球特写",
        "逐步检查食指接力",
        "从左到右是右手食指、中指、无名指和小指。每步 2 毫秒。右侧展示前三根指尖的受力和距离。指尖看似贴球时，先读受力再判断是否承力。",
    ),
    "near/entry/hand_motion": (
        "手部连续慢镜头",
        "四机位无标注回放",
        "用同一次出手的仿真姿态连续播放。此版本没有定格。可在下方查看双手受力，也可跳到另一机位的同一时刻。",
    ),
    "near/entry/shapes": (
        "手模和碰撞体",
        "同机位看手指怎样贴球",
        "左侧是原厂手模，右侧是同一时刻的碰撞体。圆点标出超过 0.1 牛的接触部位。画面中的间隙按整只手计算。下方可逐指核对载荷、间隙和接近速度。",
    ),
    "near/entry/forces": (
        "篮球由谁托住",
        "左右手竖直分力与离手",
        "在右肘区完整投篮上对照两只手给球的竖直作用力。正值向上，负值向下。扣除重力后的合力可与篮球速度的变化核对。",
    ),
    "near/entry/challenge": (
        "偏重球碰圈复查",
        "前圈间隙和指尖慢放",
        "近距离看调整前余量最小的一球，较远距离看调整后余量最小的一球。片尾分组统计碰圈和得分。",
    ),
    "near/entry/comparison": (
        "弧线与指尖推力",
        "同球对照和逐轮训练",
        "第一球对比出手与过圈，随后回放每轮训练更新。第二球检查弧线调整是否触发。两侧投篮都来自完整球场中的部署模型，片尾数据按离手状态预测。",
    ),
    "guarded_handoff/film": (
        "食指怎样接上中指的推力",
        "约束瞄准和电机出力后再训练",
        "左右两栏使用相同的初始瞄准。逐帧比较右食指接触球面和实际承力的时刻，再看推球时的滑速、滑程和指力变化。",
    ),
    "index_handoff/film": (
        "右食指接力",
        "推球前 22 毫秒的指力和滑速",
        "同一球、相同起手和瞄准。观察右食指离球、贴面和实际承力的时间差。第一球的截面之后逐轮回放同一时刻，最后一球保留退步样本。",
    ),
    "rise_spread/training": (
        "让三根指尖一起承力",
        "14 轮接球训练与腕板复测",
        "从腕板截面开始，再逐轮看最弱的手指和腕部请求。原动作、优化初值与训练结果分开展示。",
    ),
    "rise_spread/slide": (
        "分担载荷后还会滑多少",
        "同一时段复查六根指尖",
        "固定每球的 150 毫秒，检查逐轮调整后指尖贴着球面移动的距离。比较变化最大和最不理想的样本。",
    ),
    "rise_spread/clock_film": (
        "承力时段会不会提前结束",
        "分担载荷前后的三种积分步长",
        "在同一个起手时刻复查短暂的卸力。电机频率保持 500 赫兹，接触计算分别采用 2、1 和 0.5 毫秒。",
    ),
    "rise_spread/sharing": (
        "三指怎样分担球的载荷",
        "固定同一球逐指复测",
        "比较调整前后的三指法向力和接触剖面。按同一时刻的最强指力占比定位，一起检查腕板是否承力、六指支撑是否中断。",
    ),
    "rise_share_trial/sharing": (
        "三指都贴球，为什么仍像虚抓",
        "分担指力的小样与失败原因",
        "右栏是未通过复测的小样。中指的负担有所减轻，部分起手却重新出现腕板承力或六指支撑中断。片尾列出全部复测结果。",
    ),
    "rise_mesh/clock_film": (
        "贴着球却几乎没出力",
        "用三种物理步长复查同一球",
        "左右两栏在相同的 150 毫秒里检查六根手指。画面每步前进 0.5 毫秒。下方可按原时刻查看剖面，核对不同仿真步长下的低载时间。",
    ),
    "rise_mesh/fixed": (
        "这些手指真的出力了吗",
        "固定原来的 150 毫秒复测",
        "逐球复查减滑后受力不足的手指。左栏是减滑训练末轮，右栏同时约束原有支撑和腕壳外形。前两球可切换到同一时刻的截面，片尾另计训练后新增的问题。",
    ),
    "rise_mesh/guard": (
        "按真实腕壳外形避碰",
        "用同一只手对照两种减滑训练",
        "复查原减滑训练中腕壳擦球的样本。右栏把可见腕壳的三角网格纳入训练。白线表示外形，蓝线表示保护胶囊。看碰撞体是否承力时请同时检查法向力。",
    ),
    "rise_mesh/slide": (
        "保护腕壳后还会滑多少",
        "同一段持球中的指垫速度和滑程",
        "先在原来最滑的一球上对照各轮，再看滑程变化最不理想的样本。每个样本始终采用相同的 150 毫秒。",
    ),
    "rise_mesh/training": (
        "控制腕壳间隙和指力",
        "接球到举球的训练回放",
        "复查腕板间隙、电机请求和六指连续承力。真实腕壳外形的最近点和保护胶囊的最近点可能出现在不同位置。",
    ),
    "rise_guarded/friction_film": (
        "手指为什么还在滑",
        "两段举球中的摩擦与滑程",
        "同一标称起手，左右两栏分别是换指训练前后。先看右无名指和左食指，再看右食指提前接力后增加的滑程。色带表示指力超过门槛时接近摩擦上限的时段。",
    ),
    "rise_guarded/window": (
        "保留双手支撑后的换指",
        "沿右手三根手指逐步测量",
        "在换指的前后复查指尖的法向力、可见表面和碰撞体间隙。末段逐轮比较相同物理时刻的训练状态。",
    ),
    "rise_guarded/tail_training": (
        "换指时还剩多少推力",
        "举球后段逐轮训练",
        "复查困难来球中的承力变化。手指单独接触的时长和整只手施加的法向力分别统计。",
    ),
    "rise_retained/fixed": (
        "补回原时段的六指支撑",
        "对照受力最弱时刻与指尖截面",
        "左栏是减滑训练末轮，右栏加入原支撑时段约束。648 球复测中补回了 12 球的六指支撑，但另测 1,089 球时有 2 球靠腕板承力。本片只作训练对照。",
    ),
    "rise_guarded_lift/fixed": (
        "腕板避碰与原时段承力",
        "六指承力的同刻对照",
        "左栏是减滑训练末轮，右栏增加支撑与腕板保护约束。时间条定位到实际仿真采样。",
    ),
    "rise_guarded_lift/guard": (
        "腕壳避碰前后",
        "同一球复查举球开始后的 50 毫秒",
        "左栏是原减滑训练末轮，右栏把下一次控制后的腕壳间隙也纳入优化。白线是外壳三角网格，蓝线是腕板保护胶囊。两栏在相同物理时刻比较。",
    ),
    "rise_retained/guard": (
        "保持指力后再查腕壳",
        "对照同一次起手的腕板与篮球",
        "比较原减滑训练末轮与保持原支撑时段后的结果。两幅画面在相同时刻测量同一只手。逐轮训练定格在右栏胶囊离球最近的一刻。",
    ),
    "rise_slide/guard": (
        "腕壳为什么擦球",
        "举球开始后的 50 毫秒",
        "原减滑训练的困难样本。先看腕板受力峰值和最小间隙，再看同一球逐轮变化。白线是腕壳三角网格，蓝线是保护胶囊。右栏第 2 轮已有外形重叠，第 3 轮开始承力。",
    ),
    "rise_slide/slide": (
        "接球减滑训练",
        "先看食指，再看无名指",
        "第一球复查训练初值滑程最长的指尖。逐轮回放后，检查其余球中滑程增加最多的样本。两个例子都在固定的 150 毫秒内统计接触力和滑程。",
    ),
    "rise_slide/training": (
        "减滑后还稳不稳",
        "腕壳余量与六指支撑",
        "复查减滑训练时离球最近的腕壳、原先请求最高的电机和最弱的指尖。片尾另列前一阶段的起手条件，核对举球时六指能否连续支撑。",
    ),
    "rise_transfer/training": (
        "腕壳避碰和六指承力",
        "改善最弱的手指支撑",
        "先看右腕壳的碰撞体和球面剖面，再对照每轮更新。后半段在同一球上比较六指连续支撑的时间和最小指力。",
    ),
    "rise_transfer/slide": (
        "指垫与球皮的滑动",
        "接球时的带载滑程",
        "同一根指垫、同一来球、同一段 150 毫秒。比较腕壳避碰训练前后，逐帧核对接触力、滑速和累计滑程。末段回到滑程最不理想的样本。",
    ),
    "rise_transfer/window": (
        "右手换指的三道剖面",
        "同一球逐步对照手模、碰撞体和指力",
        "定格在 380、388、426 和 434 毫秒，比较右手三根指尖。片尾保持同一物理时刻，逐轮重放训练更新。时间条按五指及掌面承力统计。",
    ),
    "rise_transfer/tail_training": (
        "两次换指之间的支撑",
        "右手承力与指垫滑动",
        "对照相同来球的训练初值和末轮，检查无名指松开后食指能否及时接上，以及食指何时再次卸力。",
    ),
    "rise_reserve/catch": (
        "球何时碰到手指",
        "侧面慢放和受力剖面",
        "从最细的积分步长中，分别选首次受力最早和最晚的一球。先看侧面的真实间隙，再看第一根承力手指的剖面。两组都是校正指令到达手臂之前的物理轨迹。",
    ),
    "rise_prepared/window": (
        "三指接力剖面",
        "举球末段和推球前的接触",
        "检查右无名指卸力后，食指和中指怎样分担负荷。左边保留训练初值，右边逐轮更新。剖面分别沿每根手指的接触法线展开。",
    ),
    "rise_prepared/slide": (
        "六指托球时的指垫滑动",
        "逐轮复核指尖接触",
        "比较同一时段的指尖负载、瞬时滑速和滑程。画面只累计承力超过 0.1 牛的接触样本。",
    ),
    "rise_prepared/catch": (
        "接球前的空隙",
        "自由下落与双手承力",
        "慢放第一根手指受力前后的实际物理步，逐帧对照可见手模和碰撞体。片尾统计本轮全部起手。",
    ),
    "rise_reserve/tail_training": (
        "举球后段的换指与滑动",
        "双臂力矩与逐指承力",
        "在起手动作不变的条件下训练后段，逐帧对照接触、滑速与推球前的球速变化。出手另行校准。",
    ),
    "rise_reserve/training": (
        "给手腕留出力矩余量",
        "接近上限的起手复训",
        "在原有接触、六指承力和电机限幅目标之外，加入接近上限的左右腕样本。片尾统计训练回放。",
    ),
    "rise_ready/tail_training": (
        "举球时换指承力",
        "左手换指与右手单指峰值",
        "同一时刻看肩腕与指尖受力。剖面显示换指和仍由单指托球的瞬间。片尾对照滑程、滑速和推球前的球速变化。",
    ),
    "rise_ready/training": (
        "起手困难样本复训",
        "三种步长下的双手托球",
        "筛查腕壳接触、弱支撑和电机请求，再把各个失败初态分别按三个物理步长放回训练。",
    ),
    "rise_joint/tail_training": (
        "举球后段的关节峰值",
        "关节中心和指尖受力",
        "按相同姿态时刻比较手腕与肩部。下图统计训练样本，画面时间包含延迟。只展示推球前的动作。",
    ),
    "rise_prepared/tail_training": (
        "后段动作训练",
        "肩腕电机与手指",
        "比较同一球的腕部和肩部力矩请求，逐轮查看峰值、单指支撑、带载滑程和球心变化。",
    ),
    "rise_joint/training": (
        "混合步长起手训练",
        "腕板、六指支撑与电机请求",
        "合并多组起手和三个积分步长的困难样本。每次更新都从复位回放，片尾再次检查原举球条件。仅覆盖推球前的动作。",
    ),
    "rise_load/training": (
        "腕部力矩与指尖支撑",
        "腕部负荷和六指受力时序",
        "对比初值中电机请求最高、支撑最弱的起手。白框标出每次最佳的 150 毫秒，片尾按两组开发样本复测。",
    ),
    "rise_prepared/training": (
        "起手与腕板避碰",
        "前 140 步的 APG 调整",
        "比较同一次起手的腕板受力和六指支撑。剖面按实际球半径绘制，逐轮重放时重新测量编码器。",
    ),
    "rise_early/training": (
        "腕板与六指支撑",
        "起手训练与剖面",
        "观看腕板间隙、训练中的六指支撑和最后一轮受力最弱的指尖。曲线统计训练样本，不代表独立测试。",
    ),
    "rise_clock/training": (
        "不同步长下举球",
        "APG 与电机限幅",
        "混合三个物理步长训练，电机仍按 500 Hz 控制。看优化初值和每轮调整的腕壳间隙、指尖受力与电机需求。该片只覆盖出手前的举球阶段。",
    ),
    "rise_wrist/training": (
        "腕部训练逐轮回放",
        "APG 每轮更新",
        "先看原动作和优化初值，再逐轮观察腕板剖面与换指姿态。上方来自两次起手，曲线统计全部训练样本，红线标记零间隙和电机上限。只展示举球阶段。",
    ),
    "rise_shared/training": (
        "双指分担逐轮回放",
        "换指训练",
        "对照两次训练起手。先看原动作，再检查优化初值与每次更新的承力、单指时间和滑速。红线标记零间隙和电机上限。",
    ),
    "rise_wrist/wrist": (
        "举球时的腕壳间隙",
        "左腕、右腕和剖面",
        "两个训练样本的腕壳都在动作开始后 302 毫秒碰球。对照可见手模、碰撞体与腕板剖面。红圈表示腕板承力，右上角的数值是两手六根指尖中最小的法向力。",
    ),
    "rise_wrist/comparison": (
        "手腕调整后看换指",
        "APG 训练慢放",
        "同一对训练前后策略，换到手指一侧看两个开发样本。2.90 秒对照中指剖面，9.16 秒看有 20 毫秒延迟的动作。录像止于出手前。",
    ),
    "rise/comparison": (
        "早期换指实验",
        "APG 训练慢放",
        "两个开发样本从同一起手举球，比较右手无名指与中指的受力。剖面同时显示手模和碰撞体。录像止于出手前，右侧的局部训练结果尚未用于本页投篮。",
    ),
    "near/comparison": (
        "近投校准",
        "同球推力与过圈距离",
        "在同一个开发样本上对照两个 ONNX 策略。看右手双指何时承重，再看球距篮圈最近的一刻。片尾表格是训练与留出轨迹的自由飞行预测。",
    ),
    "integration/training": (
        "出手 APG 与双脚支撑",
        "500 Hz 控制与接触细分",
        "先在同一训练初态看每次右臂更新，再以同一组开发条件从复位投到过圈。定格对照限幅前的力矩请求、双指受力和脚底承重。片尾汇总三种物理步长。",
    ),
    "pad_paths": (
        "推球时指尖滑了多远",
        "手臂训练与重校瞄准",
        "128 次配对复测沿用相同的接球动作。左侧为减滑前，右侧依次显示手臂更新后和完整 ONNX。看左手小指卸力，再看右手食指和中指的累计滑程。最不利的变化也单独列出。",
    ),
    "handoff": (
        "左手卸力与右手接力",
        "减压训练与瞄准重校",
        "在标准球留出组里，用完全相同的起手比较训练前、减压后和重校瞄准后。看左手小指单独承力的时段和右手双指重叠。时间已计入驱动延迟。录像采用材料反馈训练前的标定策略。",
    ),
    "finger_roll": (
        "中指滚动接触",
        "四指受力与原始网格",
        "右手四指下方逐帧显示指尖法向力和各自到球面的最短间隙。白线是手模纵剖面，蓝线是参与仿真的短胶囊。紫色虚线按相同姿态画出原球形轮廓，仅用于几何比较。负间隙表示软接触重叠。",
    ),
    "inside": (
        "球心看十指",
        "逐指间隙和承力",
        "左右画面从球心看向原始橡胶网格，提亮手模并隐藏其余物体。颜色按真实三角面与球面的距离标记。绿色圈和下方受力来自碰撞求解。相机随球和手一起转动，五指形状固定。",
    ),
    "forces": (
        "篮球受力",
        "接球与离手",
        "左右手按机器人的方向标记。画面中的竖直力向上为正，向下为负。把两手的法向分量、摩擦分量和重力相加，与相邻两步的球速变化核对。",
    ),
    "response": (
        "训练过程",
        "落点和出手",
        "每段让当时保存的策略重投同一批球。画面选取第一轮偏差最大的样本，散点和曲线统计整组。最后一段用导出的 ONNX 策略。",
    ),
    "aim_pairs": (
        "瞄准前后对照",
        "同球改善与退步",
        "左侧第 1 轮，右侧部署 ONNX。两边使用相同球、噪声、机位与电机延迟。按实测过圈偏差选出变化两端的样本，离手时刻单独测量。曲线按指令时刻同步。",
    ),
    "support": (
        "六指托球训练",
        "训练阶段与同球对照",
        "先在同一球上逐阶段看左右手，再换成相同机位对比前后版本。时间条标出两手各三指同时超过 0.1 牛的区间，负间隙表示软接触重叠。",
    ),
    "sliding": (
        "指尖减滑训练",
        "球皮和指尖的相对运动",
        "同一动作时刻对照起手校正权重，单独回放第一段控制。箭头是球皮相对指尖的切向速度投影。曲线显示三维滑速，累计值只计算大于 0.1 牛时的滑程。最后给出另一组指垫和噪声下的失败样本复测。",
    ),
    "restarts": (
        "接球时的短暂断力",
        "边界组 · 逐指对照",
        "两版在同一球上各投一次，按电机延迟对齐。剖面定格在六指共同承力被打断的时刻，只要一指降到 0.1 牛或以下就会中断。其他手指可能仍在托球。",
    ),
    "firmness": (
        "0.5 N 承力复测",
        "六个指尖同时承力",
        "只计双手食指、中指和无名指的指尖碰撞体。每根指尖都超过 0.5 牛时才计时。剖面下方分别显示累计时长和最长连续时长，灰色区段表示未超过门槛，可能仍贴着球。",
    ),
    "continuity": (
        "六指断力复测",
        "指尖剖面与承力时间",
        "同一球逐步回放两版 ONNX。先看第一版托球的两次断力，再看新版连续时间最短或下降最多的球。剖面图把接触几何和实际受力分开显示。",
    ),
    "traction": (
        "出手减滑训练",
        "右手双指与球面",
        "同一批预留的标准球投篮，左侧用起始权重，右侧回放每次更新和重校瞄准。只统计推球窗口内超过 0.1 牛的指尖滑程。最后也展示减滑效果最差的球。此段在指垫反馈训练前录制。",
    ),
    "margin": (
        "推球与过圈",
        "对照两球的训练变化",
        "左侧固定在初始双指承力偏弱的时刻，右侧是另一球离篮圈最近的时刻。优先回放曾失去空心的球。两侧各有自己的时间，定格对齐不同事件。",
    ),
    "push_grid": (
        "16 球训练回放",
        "按相同推球时刻对照",
        "画面固定为初始推球时间最短、双指最低力最小的 16 球。右侧统计全部 128 球。可在下方选择样本、训练阶段和推球时刻，查看每指承力和手模间隙。",
    ),
    "pressure": (
        "双指受力训练",
        "逐次更新与部署",
        "逐次回放同一球，先只调整推球动作，再重新瞄准。指尖曲线和方格来自固定的复测组，白框是当前球。顶部损失来自单独的训练组。",
    ),
    "recovery": (
        "离手后承重",
        "双脚受力与球路",
        "挑出校正前脚底受力最低的一球，每次更新都重投相同初态。两侧曲线显示双脚受力，定格对齐原动作最低点。末段用两版 ONNX 回放至过篮，逐步核对离手前的动作、手部受力和篮球轨迹。",
    ),
    "rim": (
        "篮圈擦碰对照",
        "重新瞄准前后",
        "把曾经碰圈的 12 个开发样本放回完整球场。两次定格分别选出原瞄准和重新瞄准时离篮圈最近的一球。间隙按实际球半径计算，负值表示接触重叠。",
    ),
    "withdrawal": (
        "左手回碰对照",
        "548 毫秒 · 小指",
        "固定球半径、指垫参数和 20 毫秒延迟，放大左手撤离后的接触剖面，再看这两个策略各自的过圈轨迹。仅复现一组已知问题。",
    ),
    "guide": (
        "左手撤离",
        "小指二次接触",
        "两球都曾在卸力后又碰到左手小指。同步慢放和相邻三个物理步的剖面展示了修正前后的差异。两球用于排查问题，不能代表整体命中率。",
    ),
    "push": (
        "推球剖面",
        "同一球的两次回放",
        "对照组在左，当前版本在右。白线表示手模表面，蓝线表示碰撞体。正间隙表示分离，负值是软接触重叠。选片也包含峰值上升的样本。",
    ),
    "feedback": (
        "托球反馈",
        "六阶段训练",
        "从采集关节角开始，用各阶段权重回放同一个初态。球心和速度偏差以相同条件下的标准球为参考。最后一段专门看改善最少的球。",
    ),
    "training": (
        "训练过程",
        "同场对照",
        "每段用保存的训练权重重放相同的 16 球。起点已经学会投篮，后续调整指尖受力，再校准落点。",
    ),
    "pickup": (
        "举球训练",
        "分阶段回放",
        "从原动作、三指承力到接球缓冲，左右两幅来自同一时刻的两只手。片末复测偏心起手，比较不同缓冲动作的左手整手峰值。",
    ),
    "cradle": (
        "三指托球",
        "左右手对照",
        "每个定格用圆环标出三根指尖。实心点表示法向力超过 0.1 牛。比较的是同一时刻、同一机位的手部姿势和受力。",
    ),
    "shapes": (
        "手部碰撞体",
        "外观与几何",
        "左右画面使用同一个物理状态。观察球落入双手、辅助手撤开和右手拨球时，哪些部位真正承担了压力。",
    ),
    "section": (
        "指尖截面",
        "局部放大",
        "沿指尖碰撞体朝向篮球球心的法线测量外观表面间隙。正值表示分离，负值表示软接触重叠。受力还取决于相对速度。",
    ),
    "lift": (
        "手腕姿势",
        "举球前后",
        "从起手到上举，同一时刻对比前臂与手的夹角。白线沿前臂，彩线沿手掌，角度由三维姿态计算。",
    ),
}


def read(p):
    return json.loads(p.read_bytes())


def check(path, expected):
    if not path.is_file() or file_sha256(path) != expected:
        raise ValueError(f"Unexpected recording or measurement at {path}")


def stage(s):
    return {
        "initial": "训练起点",
        "drive-feedback": "瞄准校准",
        "finger-ease": "分摊受力",
        "finger-taper": "离手过渡",
        "drive-residual": "落点微调",
    }.get(s, s)


PREPARED_FILMS = (
    "rise_prepared/training",
    "rise_early/training",
    "rise_load/training",
    "rise_joint/training",
    "rise_ready/training",
    "rise_reserve/training",
    "rise_transfer/training",
    "rise_slide/training",
    "rise_mesh/training",
    "rise_spread/training",
)
CAMERA_FILMS = {
    "near/entry/hand_camera": (False, False),
    "near/entry/fingertips": (True, False),
    "near/entry/hand_motion": (False, True),
}
INDEX_FILMS = ("index_handoff/film", "guarded_handoff/film")
CLOCK_FILMS = {
    "rise_mesh/clock_film": ("rise_guarded", ("换指训练", "腕壳与支撑训练")),
    "rise_spread/clock_film": ("rise_mesh", ("腕壳与支撑训练", "分担载荷后")),
}
SHARING_FILMS = tuple(k for k in CLIPS if k.endswith("/sharing"))
FRICTION_FILMS = tuple(k for k in CLIPS if k.endswith("/friction_film"))
FIXED_FILMS = tuple(k for k in CLIPS if k.endswith("/fixed"))
SLIP_FILMS = tuple(k for k in CLIPS if k.endswith("/slide"))
GUARD_FILMS = tuple(k for k in CLIPS if k.endswith("/guard"))
CATCH_FILMS = tuple(k for k in CLIPS if k.endswith("/catch"))
TAIL_FILMS = tuple(k for k in CLIPS if k.endswith("/tail_training"))
WINDOW_FILMS = tuple(k for k in CLIPS if k.endswith("/window"))
RISE_FILMS = ("rise_wrist/training", "rise_shared/training", "rise_clock/training")


def chapters(run, mode):
    if mode == "near/entry/guide_training":
        labels = {}
        for i, comparison in enumerate(run["focus"]):
            for tick, what in (
                (comparison["leave"], "卸力"),
                (comparison["peak"], "小指回碰"),
            ):
                labels[i, tick] = f"第{i + 1}球 · {what}"
        marks = []
        for c in run["chapters"]:
            if c["kind"] == "motion":
                label = labels.get((c["sample"], c["tick"]))
            elif c["kind"] == "update":
                label = {
                    0: "逐轮训练",
                    run["focus"][1]["stage"]: "中途回碰",
                    run["chapters"][-2]["step"]: "最终策略",
                }.get(c["step"])
            else:
                label = "训练与留出结果"
            if label:
                marks.append([c["frame"] / run["fps"], label])
        return marks
    if mode == "near/entry/shapes":
        return [
            [
                (c["start_frame"] + c["end"] - c["start"] + 1) / run["fps"],
                f"{c['label']} · {round(1000 * run['dt'] * c['end'])} ms",
            ]
            for c in run["chapters"]
            if c["hold"]
        ]
    if mode in CATCH_FILMS:
        labels = {
            row["sample"]: f"{i} · " for i, row in enumerate(run["shots"], start=1)
        }
        return [
            [
                item["frame"] / run["fps"],
                labels.get(item.get("sample"), "") + item["title"],
            ]
            for item in run["chapters"]
        ]
    if mode in (
        *RISE_FILMS,
        *PREPARED_FILMS,
        *TAIL_FILMS,
        *SLIP_FILMS,
        *WINDOW_FILMS,
        *GUARD_FILMS,
        *FIXED_FILMS,
        *SHARING_FILMS,
        *INDEX_FILMS,
        *CLOCK_FILMS,
        *FRICTION_FILMS,
        *CAMERA_FILMS,
    ):
        return [[item["frame"] / run["fps"], item["title"]] for item in run["chapters"]]
    if mode == "rise_wrist/wrist":
        result = []
        for item in run["chapters"]:
            hand = "左腕" if item["side"] == "left" else "右腕"
            label = ("手模", "碰撞体", "剖面")[item["mode"]]
            result.append([item["focus_frame"] / run["fps"], hand + label])
        return result
    if mode in ("rise/comparison", "rise_wrist/comparison"):
        labels = {"section": "指尖剖面"}
        result = []
        for item in run["chapters"]:
            if item["kind"] == "hands" and item["hold"] != 76:
                continue
            title = labels.get(item["kind"], "换指受力")
            result.append(
                [item["frame"] / run["fps"], f"#{item['pad_index']:05d} {title}"]
            )
        return result
    if mode in ("near/entry/comparison", "near/entry/challenge"):
        challenge = mode.endswith("/challenge")
        key = "trial_index" if challenge else "pad_index"
        result = []
        for item in run["chapters"]:
            tag = item["kind"]
            if tag == "summary":
                title = "分组实测" if challenge else "训练与留出"
            elif tag == "update":
                if item["step"] not in (0, 1, 3, len(run["history"]) - 1):
                    continue
                title = "更新前" if not item["step"] else f"第 {item['step']} 轮"
            else:
                if tag != "wide" and item["hold"] == 1:
                    continue
                if tag == "net" and item["hold"] == 48:
                    continue
                title = {"wide": "出手", "hand": "指尖", "net": "过圈"}[tag]
                if tag == "net":
                    row = next(e for e in run["comparisons"] if e[key] == item[key])
                    a, b = (r["closest_tick"] for r in row["outcomes"])
                    if abs(a - b) >= 8:
                        title = "调整前最近" if item["tick"] == a else "调整后最近"
                title = f"#{item[key]:05d} {title}"
            result.append([item["frame"] / run["fps"], title])
        return result
    if mode == "near/comparison":
        labels = [
            "近投全景",
            "指尖慢放",
            "双指受力",
            "接近篮圈",
            "最近距离",
            "投篮结果",
            "校准数据",
        ]
        return [
            [item["frame"] / run["fps"], title]
            for item, title in zip(run["chapters"], labels, strict=True)
        ]
    if mode == "integration/training":
        titles = {
            "effort": "力矩峰值",
            "aim": "预测落点",
            "swish": "恢复空心",
            "stance": "脚底卸载",
            "limit": "复查边界",
        }
        result = []
        for entry in run["chapters"]:
            k = entry["kind"]
            title = f"APG {entry['variant']}" if k == "apg" else titles[k]
            result.append([entry["focus_frame"] / run["fps"], title])
        result.append([run["scoreboard_frame"] / run["fps"], "三种步长"])
        return result
    out = []
    for c in run["chapters"]:
        if mode == "aim_pairs":
            number = f"#{c['index']:03d}"
            for segment in c["segments"]:
                if segment["focus_frame"] is None:
                    continue
                label = "推球" if segment["mode"] == "hand" else "过圈"
                out.append([segment["focus_frame"] / run["fps"], f"{number} {label}"])
            continue
        if mode == "pad_paths":
            suffix = "手臂" if c["stage"] == 1 else "ONNX"
            out.append([c["focus_frame"] / run["fps"], f"{c['title']} · {suffix}"])
            continue
        if mode == "push_grid":
            if c["mode"] == "wide":
                label = "训练前整球" if c["step"] == 0 else "ONNX 整球"
                out.append([c["start_frame"] / run["fps"], label])
            else:
                label = (
                    "ONNX"
                    if c["step"] is None
                    else f"更新 {c['step']}"
                    if c["step"]
                    else "训练前"
                )
                out.append([c["focus_frame"] / run["fps"], label])
            continue
        if mode == "recovery":
            label = "部署复测" if c["step"] is None else f"更新 {c['step']}"
            out.append([c["focus_frame"] / run["fps"], label])
            continue
        if mode in (
            "forces",
            "near/entry/forces",
            "inside",
            "margin",
            "finger_roll",
            "handoff",
        ):
            out.append([c["focus_frame"] / run["fps"], c["title"]])
            continue
        if mode == "traction":
            name = (
                f"更新 {c['update']}"
                if c["update"] is not None and c["case"] == "initial_index"
                else "重校瞄准"
                if c["case"] == "initial_index"
                else c["title"]
            )
            out.append([c["focus_frame"] / run["fps"], name])
            continue
        if mode == "sliding":
            name = {
                "typical": f"第 {c['readings'][1]['stage'] - run['start_stage']} 轮",
                "fastest": "最高滑速",
                "shortest": "最短承力",
                "stress": "断力复测",
            }[c["case"]]
            out.append([c["focus_frame"] / run["fps"], name])
            continue
        if mode in ("continuity", "firmness", "restarts"):
            label = {
                "restart": f"最长中断 {c['index']}",
                "held": "托住后中断",
                "restored": "已恢复连续",
                "single": "单段托球",
                "gain": "改善最多",
                "stress": "末段复测",
                "regression": "原退步球",
                "minimum": "原最短球",
                "shortest": "新最短球",
                "loss": "退步最多",
            }[c["case"]]
            out.append([c["focus_frame"] / run["fps"], label])
            out.append([c["section_frame"] / run["fps"], f"剖面 {c['index']}"])
            continue
        if mode == "support":
            if c["step"] is not None:
                name = f"阶段 {c['step']}" if c["step"] else "训练前"
            else:
                a, b = c["readings"]
                name = {
                    "recovered": "改善最多",
                    "minimum": "连续最短",
                    "regression": "退步最多"
                    if b["longest_ms"] < a["longest_ms"]
                    else "改善最少",
                }[c["case"]]
            out.append([c["focus_frame"] / run["fps"], name])
            continue
        if mode == "pressure":
            out.append([c["focus_frame"] / run["fps"], c["title"]])
            if "basket_frame" in c:
                label = (
                    "部署后过圈"
                    if c["step"] is None
                    else ("调力后过圈" if c["step"] else "调整前过圈")
                )
                out.append([c["basket_frame"] / run["fps"], label])
            continue
        if mode == "rim":
            for field, caption in (("net_frame", "过圈"), ("focus_frame", "最近点")):
                out.append(
                    [c[field] / run["fps"], f"第 {c['index'] + 1} 球 · {caption}"]
                )
            continue
        if mode in ("guide", "withdrawal"):
            labels = (
                ("focus_frame", "小指"),
                ("section_frame", "剖面"),
                ("net_frame", "篮筐"),
            )
            for field, caption in labels:
                out.append(
                    [c[field] / run["fps"], f"第 {c['index'] + 1} 球 · {caption}"]
                )
            if "summary_frame" in c:
                out.append(
                    [
                        c["summary_frame"] / run["fps"],
                        f"第 {c['index'] + 1} 球 · "
                        + (
                            "卸力对照"
                            if c.get("recontact_tick", 0) is None
                            else "回碰复查"
                        ),
                    ]
                )
            continue
        if mode == "feedback":
            name = {
                "smaller": f"阶段 {c['stage']}",
                "larger": "较大球",
                "largest_change_against": "改善最少",
            }[c["name"]]
            out.append([c["first_frame"] / run["fps"], name])
            continue
        if mode == "lift":
            out.append(
                [
                    c["seconds"],
                    ("右" if c["hand"] == "right" else "左") + f"手 {c['tick'] * 2} ms",
                ]
            )
            continue
        frame = c.get("focus_frame", c["start_frame"])
        if mode in ("clean", "near/entry/clean"):
            caption = {
                "hands": "左右同步",
                "opening": "单球",
                "formation": "多点叠加",
                "guide": "左手扶球",
                "release": "右手出手",
                "net": "入网",
                "normal": "原速",
            }.get(c["name"])
        elif mode == "response":
            if c["epoch"] is not None:
                caption = f"第 {c['epoch']} 轮" if c["view"] == "wide" else "初次过圈"
            else:
                caption = {"wide": "ONNX", "net": "入网", "hand": "指尖慢放"}[c["view"]]
        elif mode == "training":
            caption = stage(c["stage"]) + f"  {c['index']:02d}"
        elif mode == "shapes":
            caption = c["label"]
            if caption not in (
                "左手先承力",
                "双手接球",
                "双手抬球",
                "辅助手撤开",
                "右手推球",
                "指尖拨球",
                "球离手",
            ):
                continue
        elif mode == "cradle":
            caption = (
                "右" if c["hand"] == "right" else "左"
            ) + f"手 {c['focus'] * 2} ms"
        else:
            caption = c["title"]
        if caption:
            out.append([frame / run["fps"], caption])
        if mode == "push":
            out.append([c["section_frame"] / run["fps"], f"球 {c['index']} 剖面"])
        if mode == "section" and c["title"] == "双指推球":
            out.append([(c["last_frame"] - 2) / run["fps"], "指尖离球"])
    return out


def aim_chart(root, run, manifest):
    """Verify both policies, extrema selection, paired forces and video clock."""
    import numpy as np
    from g1_aim_changes import FIRST, FPS, STOP, changes, chapter, flight, pressure

    from embodiedforge.basketball.scene import DT

    path = root / "progress/run.json"
    trace = root / "aim_pairs/loads.npz"
    check(path, run["history_sha256"])
    check(trace, run["measurements_sha256"])
    report = read(path)
    check(root / "train/run.json", report["training_sha256"])
    trials = report["trials"]
    n = len(trials)
    with np.load(trace, allow_pickle=False) as raw:
        loads, crosses = raw["loads"], raw["crossing"]
        release = raw["release"]
    if (
        run["kind"] != "g1-aim-changes"
        or run["policy_sha256"] != report["policy_sha256"]
        or report["policy_sha256"] != manifest["policy_sha256"]
        or report["court_sha256"] != manifest["court_sha256"]
        or run["fps"] != FPS
        or run["dt"] != DT
        or loads.shape != (n, 2, STOP - FIRST, 3)
        or crosses.shape != (n, 2)
        or crosses.dtype.kind != "i"
    ):
        raise ValueError("Inconsistent paired aim measurements")
    stats = changes(report)
    result, cursor = [], 0
    for case, ch in zip(stats.pop("cases"), run["chapters"], strict=True):
        i = case["index"]
        if ch != chapter(report, case, crosses[i].tolist(), cursor):
            raise ValueError("Mismatched aim selection or command clock")
        result.append(
            dict(
                index=i,
                label="、".join(case["reasons"]),
                start=cursor,
                hand=ch["segments"][1],
                net=ch["segments"][3]["focus_frame"],
            )
        )
        cursor = ch["end_frame"]
    if cursor != run["frames"]:
        raise ValueError("Truncated aim film")
    shots = [report["history"][j]["shots"] for j in (0, -1)]
    return dict(
        **stats,
        **pressure(loads),
        **flight(release, report),
        clips=result,
        epochs=[row["epoch"] for row in report["history"]],
        first=FIRST,
        probes=loads.round(4).tolist(),
        stations=[
            [x["spot"]["distance"], x["radius"] * 1000, 2 * x["delay"]] for x in trials
        ],
        valid=[[s["swish"] and s["valid"] for s in row] for row in shots],
        release=[
            [
                round(s["release_s"] / DT) - t["delay"]
                for s, t in zip(row, trials, strict=True)
            ]
            for row in shots
        ],
    )


def pressure_records(root, run, group):
    """Match physical replay results to the exact APG trials and inverse."""
    from embodiedforge.basketball.scene import DT

    check(root / "pressure_progress/run.json", run["history_sha256"])
    progress = read(root / "pressure_progress/run.json")
    inverse = read(root / "train/run.json")
    with (root / "tight/pairs.jsonl").open() as stream:
        trials = [json.loads(line) for line in stream]
    snapshots = progress["history"]
    if (
        run["dt"] != DT
        or run["report"] != "tight"
        or group["trials"] != len(trials)
        or progress["trials"] != [row["trial"] for row in trials]
        or any(
            inverse[k] != progress[k]
            for k in ("court_sha256", "pulses_sha256", "pressure_sha256")
        )
        or [r["step"] for r in snapshots] != list(range(len(snapshots)))
    ):
        raise ValueError("Mismatched push grid and pressure training records")
    current = [
        entry["digits"]["current"]
        | dict(valid=entry["current"]["motion_valid"], swish=entry["current"]["swish"])
        for entry in trials
    ]
    final = dict(
        step=None,
        shots=current,
        summary=dict(
            full=group["current"]["push"]["full_push_shots"],
            worst_ms=group["current"]["digits"]["push_pair_ms"]["min"],
            min_n=group["current"]["digits"]["min_weaker_finger_n"]["min"],
            peak_n=group["current"]["digits"]["right_peak_digit_n"]["max"],
            valid_swishes=group["current"]["valid_swishes"],
        ),
    )
    return progress, final


def verify_pressure_margin(root, run, group):
    import numpy as np
    from g1_pressure_margin import FIRST, LAST, milestones, schedule, select

    from embodiedforge.basketball.finger_loads import PUSH

    progress, final = pressure_records(root, run, group)
    snapshots = progress["history"]
    hand = progress["selected"]
    rim = select(snapshots, hand)
    trials = [progress["trials"][i] for i in (hand, rim)]
    steps = milestones(snapshots, rim)
    if (
        run["kind"] != "g1-pressure-margin"
        or (run["hand"], run["rim"]) != (hand, rim)
        or run["trials"] != trials
        or [c["step"] for c in run["chapters"]] != steps
    ):
        raise ValueError("Mismatched pressure and rim examples")
    tick = run["chapters"][0]["hand_tick"]
    if not PUSH[0] <= tick - trials[0]["delay"] < PUSH[1]:
        raise ValueError("Selected hand moment outside the calibrated push")
    cursor = 0
    n = LAST - FIRST + 1
    for step, c in zip(steps, run["chapters"], strict=True):
        row = snapshots[step] if step is not None else final
        clock = dict(schedule(step))
        force, surface, gap = (
            np.asarray(c[k]) for k in ("loads_n", "visible_mm", "rim_mm")
        )
        mark = c["rim"]
        if (
            c["summary"] != row["summary"]
            or c["hand_tick"] != tick
            or c["start_frame"] != cursor
            or c["focus_frame"] != cursor - FIRST
            or c["hold"] != clock[0]
            or c["end_frame"] != cursor + sum(clock.values())
            or force.shape != (n, 2)
            or surface.shape != force.shape
            or gap.shape != (n,)
            or not all(np.isfinite(x).all() for x in (force, surface, gap))
            or (force < 0).any()
            or (surface[force > 1e-6] > 1e-4).any()
            or force[-FIRST].min() + 1e-6 < row["shots"][hand]["min_weaker_finger_n"]
            or mark["swish"] != row["shots"][rim]["swish"]
            or gap.min() != mark["min_sampled_mm"]
            or gap[-FIRST] != gap.min()
            or mark["clearance_lower_mm"] > gap.min() + 1e-8
        ):
            raise ValueError("Inconsistent pressure or rim measurements")
        cursor = c["end_frame"]
    if cursor != run["frames"]:
        raise ValueError("Wrong pressure and rim duration")


def push_grid_chart(root, run, group):
    """Rebuild the shot order, time alignment and 29-sample force check."""
    import numpy as np
    from g1_push_grid import FIRST, check_grid, focus, schedule, steps

    base = root / "push_grid"
    check(base / "traces.npz", run["traces_sha256"])
    progress, final = pressure_records(root, run, group)
    snapshots = progress["history"]
    order = steps(len(snapshots) - 1)
    if run["kind"] != "g1-push-grid" or run["steps"] != order:
        raise ValueError("Mismatched push grid and pressure training records")
    rows = [snapshots[step] if step is not None else final for step in order]
    selected = run["selected"]
    with np.load(base / "traces.npz", allow_pickle=False) as traces:
        force, gap = traces["force_n"], traces["visible_mm"]
    check_grid(rows, selected, force, gap)
    mark = focus(force[0])
    cursor, track = 0, []
    for ch, (j, mode, ticks, tick, hold) in zip(
        run["chapters"], schedule(rows, mark), strict=True
    ):
        start = cursor
        cursor += len(ticks) + hold
        if (
            ch["step"] != order[j]
            or ch["mode"] != mode
            or ch["start_frame"] != start
            or ch["stop_frame"] != cursor
            or ch["tick"] != tick
            or ch["hold"] != hold
            or ch["focus_frame"] != start + ticks.index(tick)
            or ch["group"] != rows[j]["summary"]
        ):
            raise ValueError("Push grid chapter timing or measurements differ")
        if mode == "hand":
            track.append(
                dict(first=start + FIRST - ticks.start, hold=hold, step=order[j])
            )
    if run["focus"] != mark or run["frames"] != cursor:
        raise ValueError("Incorrect focus tick or push grid length")
    return dict(
        selected=selected,
        phases=track,
        focus=mark - FIRST,
        first=FIRST,
        probes=np.concatenate([force, gap], axis=-1).tolist(),
        durations=[
            [entry["shots"][i]["push_pair_ms"] for i in selected] for entry in rows
        ],
    )


def pressure_chart(progress, run, group):
    """Link each accepted APG step to its shot, its replay grid and its frame."""
    steps, markers = progress["history"], run["chapters"]
    count = len(progress["trials"])
    if (
        group["trials"] != count
        or not count
        or count != group["current"]["shots"]
        or len(markers) != len(steps) + 1
        or run["selected"] != progress["selected"]
        or markers[-1]["step"] is not None
        or markers[-1]["group"]["valid_swishes"] != group["current"]["valid_swishes"]
        or markers[-1]["group"]["min_n"]
        != group["current"]["digits"]["min_weaker_finger_n"]["min"]
        or markers[-1]["group"]["peak_n"]
        != group["current"]["digits"]["right_peak_digit_n"]["max"]
        or (
            group["current"].get("push") is not None
            and markers[-1]["group"]["full"]
            != group["current"]["push"]["full_push_shots"]
        )
    ):
        raise ValueError("Inconsistent deployed push measurements")
    for i, (step, marker) in enumerate(zip(steps, markers[:-1], strict=True)):
        if (
            step["step"] != i
            or marker["step"] != i
            or marker["focus_tick"] != markers[0]["focus_tick"]
            or len(step["shots"]) != count
            or marker["group"] != step["summary"]
            or not 0 <= step["loss"] < (steps[i - 1]["loss"] if i else float("inf"))
        ):
            raise ValueError("Inconsistent pressure training measurements")
    return dict(
        count=count,
        batch=progress["training_shots"],
        instant_ms=round(markers[0]["focus_tick"] * run["dt"] * 1000),
        steps=[
            dict(
                step=ch["step"],
                t=ch["focus_frame"] / run["fps"],
                force=ch["index_middle_force_n"],
                gap=ch["visible_gap_mm"],
                loss=steps[i]["loss"] if i < len(steps) else None,
                **ch["group"],
            )
            for i, ch in enumerate(markers)
        ],
    )


def hold_counts(spans):
    """How many trials sustain a shared hold of at least each 2 ms duration?"""
    import numpy as np

    data = np.asarray(spans)
    if (
        data.ndim != 1
        or not data.size
        or not np.isfinite(data).all()
        or data.min() < 0
        or data.max() > 270
        or (data % 2 != 0).any()
    ):
        raise ValueError("Expected one interval per shot on the 2 ms support grid")
    bins = np.bincount(data.astype(int) // 2, minlength=136)
    return bins[::-1].cumsum()[::-1].tolist()


def tip_counts(groups):
    """Separate the three force thresholds without combining disjoint intervals."""
    result = []
    for rows in groups:
        counts = [
            hold_counts([x[key] for x in rows])
            for key in ("longest_ms", "longest_over_half_n_ms", "longest_over_one_n_ms")
        ]
        for x in rows:
            if not (
                x["longest_over_one_n_ms"]
                <= x["longest_over_half_n_ms"]
                <= x["longest_ms"]
                <= x["six_ms"]
                <= 270
            ):
                raise ValueError("Inconsistent fingertip force thresholds")
            for value, limit in zip(
                (
                    x["longest_ms"],
                    x["longest_over_half_n_ms"],
                    x["longest_over_one_n_ms"],
                ),
                (0.1, 0.5, 1.0),
                strict=True,
            ):
                if (value >= 150) != (x["best_150ms_floor_n"] > limit):
                    raise ValueError(
                        "Fingertip interval disagrees with the 150 ms force"
                    )
        result.append(counts)
    return result


def support_transfer(root, manifest, actual):
    """Compare contact times after ONNX export, on the same resets and noise."""
    from g1_support_cases import COUNT, SEED, trial

    folder = root / "support_grid"
    if not (folder / "summary.json").exists():
        return None
    info = read(folder / "summary.json")
    path = folder / "pairs.jsonl"
    check(path, info["pairs_sha256"])
    if (
        info["seed"] != SEED
        or info["trials"] != len(actual)
        or len(actual) != COUNT
        or info["response"] != "support-grid"
        or info["court"] != "arena"
        or any(
            info["current"][k] != manifest[k] for k in ("policy_sha256", "court_sha256")
        )
    ):
        raise ValueError("Expected the full support grid on the deployed court")
    drift, previous = [], []
    tips = [[], []] if "tips" in info["current"]["lift"] else None
    with path.open(encoding="utf-8") as stream:
        for i, (line, expected) in enumerate(zip(stream, actual, strict=True)):
            row = json.loads(line)
            if row["trial"] != trial(i):
                raise ValueError(f"Changed support reset at {i}")
            previous.append(row["lift"]["previous"]["both"]["longest_ms"])
            values = row["lift"]["current"]["both"]
            if tips is not None:
                for entries, label in zip(tips, ("previous", "current"), strict=True):
                    entries.append(row["lift"][label]["tips"])
            drift.append(
                max(
                    abs(float(x) - values[key])
                    for x, key in zip(expected, ("six_ms", "longest_ms"), strict=True)
                )
            )
    return dict(
        previous=hold_counts(previous),
        tips=tip_counts(tips) if tips is not None else None,
        reference=info["previous"]["policy_sha256"],
        unchanged=sum(v == 0 for v in drift),
        max_ms=float(max(drift)),
        swishes=info["current"]["valid_swishes"],
    )


def support_chart(root, run, manifest):
    """Bind a contact video to the observed grid and the exported pickup."""
    import numpy as np

    from embodiedforge.basketball.grip_history import SUPPORT, support_from_contract

    support = support_from_contract(manifest.get("support_feedback"))
    path = root / "support_trials"
    check(path / "run.json", run["audit_sha256"])
    audit = read(path / "run.json")
    check(path / "trials.npy", audit["trials_sha256"])
    data = np.load(path / "trials.npy", allow_pickle=False)
    from g1_support_cases import COUNT, settings, versions

    order = list(versions(len(audit["versions"]) - 3))
    n = len(order) - 2
    columns = audit["metrics"]
    if (
        run["kind"] != "g1-support-film"
        or audit["kind"] != "g1-support-training-grid"
        or audit["source"] != "development"
        or audit["count"] != COUNT
        or audit["versions"] != order
        or data.shape != (audit["count"], len(order), len(columns))
        or not np.isfinite(data).all()
        or np.any(data[:, :, columns.index("loaded_outside_tips")])
        or audit["threshold_n"] != 0.1
        or audit["lift_ticks"] != [30, 165]
        or run["dt"] != audit["dt"]
        or run["dt"] != 0.002
        or audit.get("support_timing", SUPPORT.contract()) != support.contract()
        or manifest["court_sha256"] != run["court_sha256"]
        or read(root / "train/run.json")["lift_sha256"] != run["lift_sha256"]
        or any(
            run[k] != audit[k]
            for k in ("lift_sha256", "support_sha256", "court_sha256")
        )
    ):
        raise ValueError("Incompatible early support grid or deployment")
    total = data[:, :, columns.index("both_ms")]
    span = data[:, :, columns.index("both_longest_ms")]
    change = span[:, -1] - span[:, -2]
    cases = dict(
        recovered=int(change.argmax()),
        minimum=int(span[:, -1].argmin()),
        regression=int(change.argmin()),
    )
    chapters = run["chapters"]
    if (
        audit["selected"] != cases
        or [c["case"] for c in chapters] != ["recovered"] * n + list(cases)
        or [c["step"] for c in chapters] != list(range(n)) + [None] * 3
        or len({c["focus_tick"] for c in chapters[:n]}) != 1
    ):
        raise ValueError("Support film skipped a checkpoint or changed the selection")
    steps = []
    for ch in chapters:
        idx = cases[ch["case"]]
        stage = ch["step"]
        members = [-2, -1] if stage is None else [stage]
        tick = ch["focus_tick"]
        if (
            idx != ch["index"]
            or ch["trial"] != settings(idx)
            or len(ch["readings"]) != len(members)
            or not 30 <= tick < 165
        ):
            raise ValueError("Invalid support comparison")
        stats = []
        for i, shot in zip(members, ch["readings"], strict=True):
            first, last = shot["hold_ticks"]
            if (
                shot["stage"] != order[i]
                or shot["both_ms"] != total[idx, i]
                or shot["longest_ms"] != span[idx, i]
                or 2 * (last - first) != span[idx, i]
            ):
                raise ValueError("Support film has different contact times")
            stats.append([int(total[idx, i]), int(span[idx, i])])
        steps.append(dict(t=ch["focus_frame"] / run["fps"], ms=tick * 2, stats=stats))
    return dict(
        count=len(data),
        read_ms=round(1000 * run["dt"] * support.readout),
        start_ms=round(1000 * run["dt"] * support.feedback_start),
        queued_ms=round(1000 * run["dt"] * support.preset),
        steps=steps,
        total=total.mean(0).tolist(),
        span=span.mean(0).tolist(),
        reaches=[hold_counts(col) for col in span[:, -2:].T],
        improved=int((change > 0).sum()),
        worse=int((change < 0).sum()),
        deployment=support_transfer(
            root, manifest, np.column_stack((total[:, -1], span[:, -1]))
        ),
    )


def verify_sliding_film(root, run, manifest):
    import g1_slide_progress as slide
    from g1_support_cases import settings

    from embodiedforge.basketball.finger_loads import LIFT, THRESHOLD_N
    from embodiedforge.basketball.scene import DT

    folder = root / "support_trials"
    audit = read(folder / "run.json")
    check(folder / "run.json", run["audit_sha256"])
    if (
        run["kind"] != "g1-sliding-film"
        or run["threshold_n"] != THRESHOLD_N
        or run["dt"] != DT
        or run["start_stage"] != slide.START
        or run["court_sha256"] != manifest["court_sha256"]
        or run["lift_sha256"] != audit["lift_sha256"]
        or run["lift_sha256"] != read(root / "train/run.json")["lift_sha256"]
    ):
        raise ValueError("Sliding film differs from the measured pickup")
    scores = slide.verify(folder, audit)
    start = run["start_stage"]
    last = len(audit["versions"]) - 3
    expected = [("typical", i) for i in range(start + 1, last + 1)] + [
        (key, last) for key in ("fastest", "shortest", "stress")
    ]
    if [(c["case"], c["readings"][1]["stage"]) for c in run["chapters"]] != expected:
        raise ValueError("Missing sliding checkpoint")
    for c in run["chapters"]:
        a, b = c["readings"]
        stress = c["case"] == "stress"
        i = c["index"]
        if (
            stress != c["stress"]
            or c["trial"] != settings(i, stress=stress)
            or not start <= a["stage"] < b["stage"]
            or not LIFT.start <= c["focus_tick"] < LIFT.stop
            or c["focus_frame"] - c["start_frame"] != c["focus_tick"] - LIFT.start
        ):
            raise ValueError("Changed sliding reset or timing")
        if not stress and (
            a["stage"] != start or i != audit["sliding"]["selected"][c["case"]]
        ):
            raise ValueError("Changed checkpoint comparison")
        for item in (a, b):
            if not stress:
                row = scores[i, item["stage"]]
                if (
                    item["longest_ms"] != row[slide.FIELDS.index("longest_ms")]
                    or abs(
                        item["final_path_mm"][1][0]
                        - row[slide.FIELDS.index("right_index_path_mm")]
                    )
                    > 1e-8
                ):
                    raise ValueError("Sliding comparison differs from the solver grid")
    # Save only the aggregates needed by the offline viewer. Each card
    # compares the same 6,144 shots before the second correction.
    history = []
    for step in range(start, last + 1):
        info = audit["sliding"]["summary"][audit["versions"][step]]
        floors = scores[:, step, slide.FIELDS.index("best_150ms_floor_n")]
        history.append(
            dict(
                ordinary=info["sliding_mean_mm_s"]["mean"],
                weighted=info["sliding_weighted_mm_s"]["mean"],
                path=info["right_index_path_mm"]["mean"],
                span=info["longest_ms"]["mean"],
                minimum=info["longest_ms"]["min"],
                passes=[int((floors > f).sum()) for f in (0.1, 0.5, 1.0)],
            )
        )
    return dict(
        history=history,
        count=len(scores),
        slower=audit["sliding"]["slower"],
        sustained=audit["sliding"]["slower_and_at_least_as_long"],
        typical=audit["sliding"]["selected"]["typical"],
    )


def verify_force_film(root, run):
    import numpy as np
    from audit_g1_ball_balance import HORIZON, marks

    from embodiedforge.basketball.scene import DT

    check(root / "arena/run.json", run["recording_sha256"])
    check(root / "balance/run.json", run["audit_sha256"])
    audit = read(root / "balance/run.json")
    check(root / "balance/samples.npz", audit["samples_sha256"])
    check(root / "deploy/manifest.json", audit["manifest_sha256"])
    recorded = read(root / "arena/run.json")
    if (
        run["policy_sha256"] != recorded["policy_sha256"]
        or audit["recording_sha256"] != run["recording_sha256"]
        or audit["kind"] != "g1-ball-momentum"
        or audit["steps"] != HORIZON
        or audit["dt"] != DT
    ):
        raise ValueError("Different free-ball recording or contact audit")
    names = [row["name"] for row in audit["shots"]]
    i = names.index("R-Elbow")
    selected = marks(audit["shots"][i])
    if (
        run["kind"] != "g1-ball-force-film"
        or run["dt"] != DT
        or run["shot"] != names[i]
        or run["frames"] != HORIZON + 63 * len(selected)
        or len(run["chapters"]) != len(selected)
    ):
        raise ValueError("Unexpected timing or shot in ball force film")
    with np.load(root / "balance/samples.npz", allow_pickle=False) as a:
        hands = a["normal_n"][i, :, :, 2] + a["friction_n"][i, :, :, 2]
        weight = audit["mass_kg"] * audit["gravity_m_s2"][2]
        net = hands.sum(1) + weight
        inferred = a["inferred_n"][i, :, 2] + weight
    for j, (tick, title) in enumerate(selected.items()):
        event = run["chapters"][j]
        if (
            event["focus_tick"] != tick
            or event["focus_frame"] != tick + 63 * j
            or event["title"] != title
            or event["force_n"] != [*hands[tick], net[tick]]
            or event["inferred_n"] != inferred[tick]
        ):
            raise ValueError("Ball force film differs from the contact audit")


def verify_firmness(root, run, *, restarts=False):
    """Recount sustained tip intervals without joining short interruptions."""
    import numpy as np

    from embodiedforge.basketball.finger_loads import LIFT, SUPPORT, sustained
    from embodiedforge.basketball.scene import DT, SIDES

    threshold = 0.1 if restarts else 0.5
    metric = "longest_ms" if restarts else "longest_over_half_n_ms"
    chapters = {c["index"]: c for c in run["chapters"]}
    if not chapters or len(chapters) != len(run["chapters"]) or run["dt"] != DT:
        raise ValueError("Expected distinct contact samples on the solver clock")
    with (root / run["report"] / "pairs.jsonl").open(encoding="utf8") as f:
        for i, line in enumerate(f):
            if i not in chapters:
                continue
            row = json.loads(line)
            ch = chapters.pop(i)
            k = ch["focus_tick"]
            if (
                row["trial"] != ch["trial"]
                or ch["threshold_n"] != threshold
                or not LIFT.start <= k < LIFT.stop
                or ch["physics_tick"] != k + row["trial"]["delay"]
            ):
                raise ValueError("Incorrect alignment of fingertip comparison")
            side, digit = SIDES.index(ch["hand"]), SUPPORT.index(ch["digit"])
            for name in ("previous", "current"):
                item = ch[name]
                n = np.asarray(item["loads_n"])
                if n.shape != (LIFT.stop - LIFT.start, 2, len(SUPPORT)) or not (
                    np.isfinite(n).all() and (n >= 0).all()
                ):
                    raise ValueError("Expected all six tip forces at every step")
                weak = n.min((1, 2))
                stats = sustained(weak)
                active = weak > threshold
                if restarts:
                    changes = np.flatnonzero(np.diff(np.r_[False, active, False]))
                    spans = (changes.reshape(-1, 2) + LIFT.start).tolist()
                    if spans != row["tip_intervals"][name]:
                        raise ValueError("Incorrect fingertip restart times")
                start, stop = item["hold_ticks"]
                start, stop = start - LIFT.start, stop - LIFT.start
                if (
                    item["threshold_n"] != threshold
                    or item["tips"] != row["lift"][name]["tips"]
                    or any(item["tips"][key] != v for key, v in stats.items())
                    or item["tip_n"] != n[k - LIFT.start, side, digit]
                    or item["force_n"] != n[k - LIFT.start].tolist()
                    or item["both"]["six_ms"] != 1000 * DT * active.sum()
                    or item["both"]["longest_ms"] != stats[metric]
                    or item["both"]["longest_ms"] != 1000 * DT * (stop - start)
                    or (
                        stop > start
                        and not (
                            0 <= start < stop <= len(n) and active[start:stop].all()
                        )
                    )
                ):
                    raise ValueError(
                        "Fingertip intervals disagree with paired evaluation"
                    )
            if restarts:
                from render_g1_continuity import select_tick

                readings = np.zeros((2, LIFT.stop, 2, len(SUPPORT)))
                readings[:, LIFT] = [
                    ch[key]["loads_n"] for key in ("previous", "current")
                ]
                tick, hand, part, _, gap = select_tick(readings, ch["case"])
                if (tick, hand, part) != (k, side, digit) or list(gap) != ch[
                    "break_ticks"
                ]:
                    raise ValueError("Incorrect fingertip interruption in close-up")
    if chapters:
        raise ValueError("Missing paired interval")


def release_lineage(root, run, manifest, mode, kind):
    """Tie pre-feedback replays to the exact nominal shot used by the inverse."""
    from embodiedforge.basketball.scene import DT

    folder = root / mode
    for stage, key in (
        ("fit", "traction"),
        ("validation", "validation"),
        ("retuned", "retuned"),
    ):
        if not run.get(f"{key}_sha256"):
            raise ValueError("Use the traction film with the recalibrated aim")
        check(folder / f"{stage}.json", run[f"{key}_sha256"])
    fit = read(folder / "fit.json")
    validation = read(folder / "validation.json")
    retuned = read(folder / "retuned.json")
    inverse = read(root / "train/run.json")
    if (
        run["kind"] != kind
        or run["dt"] != DT
        or fit["kind"] != "g1-release-traction"
        or validation["kind"] != "g1-traction-validation"
        or retuned["kind"] != "g1-nominal-inverse"
        or retuned["initial_sha256"] != fit["checkpoint_sha256"]
        or retuned["checkpoint_sha256"] != inverse["initial_sha256"]
        or run["calibrated_sha256"] != inverse["initial_sha256"]
        or validation["calibrated_sha256"] != inverse["initial_sha256"]
        or run["initial_sha256"] != fit["initial_sha256"]
        or validation["initial_sha256"] != fit["initial_sha256"]
        or validation["traction_sha256"] != run["traction_sha256"]
        or retuned["traction_sha256"] != run["traction_sha256"]
        or validation["paired_sha256"] != fit["pairs_sha256"]
        or manifest["court_sha256"] != fit["court_sha256"]
        or manifest["checkpoint_sha256"] != inverse["checkpoint_sha256"]
        or any(
            fit[key] != obj[key]
            for obj in (inverse, retuned)
            for key in ("court_sha256", "lift_sha256", "pairs_sha256")
        )
    ):
        raise ValueError("Inconsistent release, lift, aim or deployment")
    steps = []
    index = 0
    for stage in fit["stages"]:
        index += len(stage["history"])
        steps.append(index)
    labels = ["initial", *(f"step_{i}" for i in steps), "recalibrated"]
    if (
        not steps
        or not steps[0]
        or len(fit["pulse_sha256"]) != index + 1
        or validation["order"] != labels
    ):
        raise ValueError("Missing end of a traction training pass")
    return validation, steps, labels


def check_handoff(root, run, manifest):
    from render_g1_soft_release import schedule

    from embodiedforge.basketball.scene import DT

    validation, steps, labels = release_lineage(
        root, run, manifest, "handoff", "g1-soft-release-film"
    )
    examples = validation.get("release_examples")
    stats = validation.get("release_summary")
    if len(steps) != 1 or not examples or not stats or set(labels) != set(stats):
        raise ValueError("Missing capsule training and paired release data")
    for label in labels:
        if any(
            validation["stats"][label][k] != stats[label][k]
            for k in ("launches", "weak_count", "under_half_n")
        ):
            raise ValueError("Mismatched capsule and push summaries")
    cursor = 0
    for expected, chapter in zip(
        schedule(examples, validation["examples"]["final_pressure"]),
        run["chapters"],
        strict=True,
    ):
        offset = chapter["focus_frame"] - chapter["start_frame"]
        if (
            any(chapter[k] != v for k, v in expected.items())
            or chapter["start_frame"] != cursor
            or chapter["focus_tick"] - chapter["first_tick"] != offset
            or offset < 0
            or not chapter["focus_frame"] < chapter["end_frame"]
            or chapter["profile"] < validation["first_profile"]
            or chapter["lag_ms"] not in range(0, 21, round(DT * 1000))
        ):
            raise ValueError("Mismatched capsule example or timing")
        for stage, name in ((0, "before"), (chapter["stage"], "after")):
            fields = chapter[name]["fields"]
            if set(fields) != set(validation["release_fields"]):
                raise ValueError("Missing recorded guide forces")
            for key, v in fields.items():
                limits = stats[labels[stage]]["values"][key]
                if not limits["min"] - 1e-6 <= v <= limits["max"] + 1e-6:
                    raise ValueError("Recorded guide loads disagree with validation")
        cursor = chapter["end_frame"]
    if cursor != run["frames"]:
        raise ValueError("Truncated guide release training film")


def traction_chart(root, run, manifest):
    validation, steps, labels = release_lineage(
        root, run, manifest, "traction", "g1-traction-film"
    )
    index = steps[-1]
    schedule = [("initial_index", i) for i in range(1, index + 1)]
    schedule += [("before_aim", index), ("before_aim", None)]
    schedule += [
        (k, None)
        for k in (
            "initial_index",
            "initial_middle",
            "median_path",
            "increased_sliding",
            "final_pressure",
        )
    ]
    if [(c["case"], c["update"]) for c in run["chapters"]] != schedule:
        raise ValueError("Missing matched release comparison")
    cursor = 0
    for c in run["chapters"]:
        key = c["case"]
        example = (
            run["before_aim"] if key == "before_aim" else validation["examples"][key]
        )
        if (
            c["start_frame"] != cursor
            or c["profile"] < validation["first_profile"]
            or example != dict(profile=c["profile"], slot=c["slot"])
            or not cursor <= c["focus_frame"] < c["end_frame"]
        ):
            raise ValueError("Unexpected held-out release or frame")
        cursor = c["end_frame"]
        for snapshot in (c["before"], c["after"]):
            ms = snapshot["dual_ms"]
            if (
                not 0 <= ms <= 58
                or ms % 2
                or (ms == 58) != (snapshot["min_n"] > 0.1)
                or not 0 <= snapshot["push_mm"] < 1000
            ):
                raise ValueError("Invalid release load or fingertip travel")
    if cursor != run["frames"]:
        raise ValueError("Truncated traction film")
    stats = validation["stats"]
    total = stats["initial"]["launches"]
    result = []
    for key, step in zip(labels, [0, *steps, None], strict=True):
        data = stats[key]
        if (
            data["launches"] != total
            or not 0 <= data["weak_count"] <= data["under_half_n"] <= total
        ):
            raise ValueError("Invalid traction validation counts")
        metrics = data["values"]
        result.append(
            dict(
                step=step,
                mark=index + 2 if step is None else max(step - 1, 0),
                weak=data["weak_count"],
                light=data["under_half_n"],
                push=metrics["push_mm"]["mean"],
                error=metrics["error_mm"]["mean"],
                peak=metrics["peak_n"]["max"],
                speed=metrics["entry_mm_s"]["mean"],
            )
        )
    report = dict(history=result, count=total)
    if "changes" in validation:
        group = validation["changes"]["recalibrated"]
        report["pairs"] = traction_pairs(group, result[0], result[-1], total)
    return report


def traction_pairs(group, initial, final, total):
    """Check that the delay bins account for the overall contact changes."""
    bins, overall = group["by_delay_ms"], group["overall"]
    if (
        not bins
        or not set(bins) <= {str(k) for k in range(0, 21, 2)}
        or sum(row["launches"] for row in bins.values()) != total
        or overall["launches"] != total
    ):
        raise ValueError("Invalid delay counts for traction")
    out = {}
    for name, field in (("weak", "weak"), ("light", "half")):
        data = overall[field]
        if (
            data["persistent"] + data["resolved"] != initial[name]
            or data["persistent"] + data["introduced"] != final[name]
            or any(
                sum(row[field][k] for row in bins.values()) != data[k]
                for k in ("resolved", "introduced", "persistent", "index", "middle")
            )
        ):
            raise ValueError("Inconsistent matched traction results")
    for key, row in [("all", overall), *sorted(bins.items(), key=lambda p: int(p[0]))]:
        n = row["launches"]
        if type(n) is not int or n <= 0:
            raise ValueError("Invalid number of matched launches")
        item = dict(count=n)
        for name, field in (("weak", "weak"), ("light", "half")):
            values = row[field]
            counts = [values[k] for k in ("resolved", "introduced", "persistent")]
            fingers = [values["index"], values["middle"]]
            if (
                any(type(x) is not int or x < 0 for x in counts + fingers)
                or sum(counts) > n
                or not max(fingers) <= counts[1] + counts[2] <= sum(fingers)
            ):
                raise ValueError("Invalid paired fingertip counts")
            item[name] = values
        out[key] = item
    return out


def inside_chart(root, run, manifest):
    """Align each visual probe with the measured force and displayed clock."""
    import csv

    import numpy as np
    from g1_finger_loads import THRESHOLD_N, tip_events

    from embodiedforge.basketball.motion import SPOTS
    from embodiedforge.basketball.scene import (
        DISTAL_COURTS,
        DT,
        FITTED_COURTS,
        MIDDLE_CAPSULE_SHA256,
        SIDES,
    )

    path = root / "inside/tips.npz"
    check(path, run["data_sha256"])
    check(root / "arena/replays.npz", run["recording_sha256"])
    check(root / "points/points.csv", run["points_sha256"])
    info = read(root / "arena/run.json")
    stop = run["stop"]
    parts = ["index", "middle", "ring", "little", "thumb"]
    if (
        run["kind"] != "g1-ball-centre-film"
        or run["threshold_n"] != THRESHOLD_N
        or run["dt"] != DT
        or run["parts"] != parts
        or not 0 <= run["spot"] < len(SPOTS)
        or run["name"] != SPOTS[run["spot"]].name
        or not 0 < stop < 350
        or info["policy_sha256"] != manifest["policy_sha256"]
        or info["recordings"]["policy"]["sha256"] != run["recording_sha256"]
    ):
        raise ValueError("Mismatched fingertip view or simulation")
    with np.load(path, allow_pickle=False) as f:
        force, mesh, gap = (f[k] for k in ("force_n", "visible_mm", "collision_mm"))
    expected = np.zeros((stop, 2, len(parts)))
    with (root / "points/points.csv").open() as f:
        for row in csv.DictReader(f):
            if row["shot"] != run["name"] or row["part"] not in parts:
                continue
            k = int(row["time_ms"]) // 2
            if not 0 <= k < stop or int(row["time_ms"]) != round(k * DT * 1000):
                raise ValueError("Misaligned fingertip measurement")
            expected[k, SIDES.index(row["side"]), parts.index(row["part"])] += float(
                row["force_n"]
            )
    if (
        not np.array_equal(force, expected)
        or mesh.shape != force.shape
        or gap.shape != force.shape
        or not np.isfinite(force).all()
        or np.any(force < 0)
        or not np.isfinite(gap).all()
        or not np.isfinite(mesh[force > 1e-6]).all()
        or np.isinf(mesh).any()
        or np.any(gap[force > 1e-6] > 1e-5)
    ):
        raise ValueError("Incorrect fingertip forces or surface measurements")
    moments, end = tip_events(force)
    h = run["hold"]
    markers = [
        dict(tick=k, focus_frame=k + i * h, title=title)
        for i, (k, title) in enumerate(moments.items())
    ]
    if (
        type(h) is not int
        or h < 0
        or run["chapters"] != markers
        or stop != end
        or stop + h * len(markers) != run["frames"]
    ):
        raise ValueError("Incorrect fingertip hold timing")
    placement_info = {}
    if manifest.get("court_sha256") in FITTED_COURTS:
        from audit_g1_grip_limits import placement

        if info.get("court_sha256") != manifest["court_sha256"]:
            raise ValueError("Fingertip view uses a different court")
        if manifest["court_sha256"] in DISTAL_COURTS:
            # The old three-sphere placement bounds have different centres.
            # Validate measured ranges on this exact model instead.
            from audit_g1_grip_limits import check_fitted_ranges

            check_fitted_ranges(root, manifest, run["spot"], gap)
        else:
            placement_info["rigid"] = placement(
                gap,
                force,
                THRESHOLD_N,
                middle_capsule=manifest["court_sha256"] == MIDDLE_CAPSULE_SHA256,
            )
    values = np.stack([force, mesh, gap], axis=3)
    return dict(
        **placement_info,
        name=run["name"],
        end=end - 1,
        hold=h,
        ticks=list(moments),
        data=[
            [None if np.isnan(x) else float(x) for x in row.ravel()] for row in values
        ],
    )


def verify_recovery(root, run, manifest):
    """Bind every lift-off close-up to the unmodified paired ONNX run."""
    fit = root / "train"
    name = run.get("report", "stance")
    if name not in ("stance", "stance_extreme"):
        raise ValueError("Unrecognized post-release comparison")
    group = root / name
    check(fit / "run.json", run["training_sha256"])
    check(group / "summary.json", run["summary_sha256"])
    check(group / "pairs.jsonl", run["pairs_sha256"])
    training = read(fit / "run.json")
    data = training["foot_load"]
    check(fit / "foot-load.npz", data["measurements_sha256"])
    check(fit / "before-stance.json", data["initial_sha256"])
    report = read(group / "summary.json")
    with (group / "pairs.jsonl").open(encoding="utf-8") as log:
        pairs = [json.loads(line) for line in log]
    if (
        run["kind"] != "g1-foot-load-film"
        or run["dt"] != 0.002
        or training["checkpoint_sha256"] != manifest["checkpoint_sha256"]
        or report["current"]["policy_sha256"] != manifest["policy_sha256"]
        or report["previous"]["policy_sha256"] != run["previous_sha256"]
        or report["pairs_sha256"] != run["pairs_sha256"]
        or report["stance"]["verified"] != len(pairs)
        or report["trials"] != len(pairs)
        or not pairs
    ):
        raise ValueError("Mismatched foot recovery recording")
    selected = min(range(len(pairs)), key=lambda i: pairs[i]["previous"]["foot_min_n"])
    row = pairs[selected]
    clips = run["chapters"]
    history = [r["step"] for r in data["history"]]
    if (
        len(history) < 2
        or history != list(range(len(history)))
        or run["trial"] != row["trial"]
        or [c["step"] for c in clips] != history[1:] + [None]
        or clips[-1]["audit"] != row["stance"]
        or clips[-1]["min_n"] != row["current"]["foot_min_n"]
    ):
        raise ValueError("Changed recovery shot or missing pitch update")
    # Training runs use PyTorch and the very last pair uses ONNX.
    # Apply the same per-foot tolerance as the full replay check.
    for field, reference in (("before_n", clips[0]), ("after_n", clips[-2])):
        a, b = clips[-1][field], reference[field]
        if (
            len(a) != 2
            or len(b) != 2
            or not all(abs(x - y) <= 0.05 for x, y in zip(a, b, strict=True))
        ):
            raise ValueError("Incorrect deployed foot forces")
    event = clips[-1]["event"]
    delay = row["trial"]["delay"]
    cursor = 0
    for c in clips:
        # One step per frame on the close-ups. The last ONNX chapter
        # starts with a wider take rendered at five steps per frame.
        start = 237 + delay
        expected = cursor + (
            (start + 4) // 5 + event - start
            if c["step"] is None
            else min(36, event - start)
        )
        if (
            c["index"] != selected
            or c["event"] != event
            or not start <= event <= 353 + delay
            or (c["step"] is not None and c["before_n"] != clips[0]["before_n"])
            or len(c["after_n"]) != 2
            or len(c["before_n"]) != 2
            or not 0 <= c["min_n"] <= min(c["after_n"])
            or c["audit"]["release_margin_ms"] <= 0
            or c["start_frame"] != cursor
            or c["focus_frame"] != expected
            or expected >= c["end_frame"]
        ):
            raise ValueError("Incorrect recovery event or chapter alignment")
        cursor = c["end_frame"]
    if cursor != run["frames"]:
        raise ValueError("Truncated recovery film")
    grid = None
    if (root / "foot_grid/summary.json").is_file():
        grid = read(root / "foot_grid/summary.json")
        check(root / "foot_grid/loads.npz", grid["data_sha256"])
        losses = {
            (x["profile"], x["radius_offset_mm"], x["slot"]) for x in grid["failures"]
        }
        if (
            grid["kind"] != "g1-foot-load-grid"
            or grid["checkpoint_sha256"] != manifest["checkpoint_sha256"]
            or grid["court_sha256"] != manifest["court_sha256"]
            or grid["onset"] != data["start_tick"]
            or len(losses) != grid["unloaded"]
            or not 0
            <= grid["before_adjustment"]
            <= grid["unloaded"]
            <= grid["launches"]
        ):
            raise ValueError("Mismatched recovery grid")
        grid = {
            k: grid[k]
            for k in ("launches", "unloaded", "before_adjustment", "early_unloaded")
        }
    return dict(
        group=name,
        count=data["before"]["launches"],
        old=data["before"]["unloaded"],
        new=data["after"]["unloaded"],
        ms=round(event * run["dt"] * 1000),
        index=selected,
        before=clips[-1]["before_n"],
        after=clips[-1]["after_n"],
        grid=grid,
    )


def verify_finger_roll(root, run, manifest):
    """Tie all three contact stills to the deployed hand, poses and patch log."""
    import numpy as np
    from render_g1_finger_roll import HOLD, MID, events
    from render_g1_finger_roll import read as load_roll

    check(root / "distal/run.json", run["distal_sha256"])
    _, report, arrays = load_roll(root)
    if (
        run["kind"] != "g1-finger-roll"
        or run["hold"] != HOLD
        or run["data_sha256"] != report["data_sha256"]
        or run["court_sha256"] != report["court_sha256"]
        or run["court_sha256"] != manifest["court_sha256"]
        or run["policy_sha256"] != report["policy_sha256"]
    ):
        raise ValueError("Finger roll differs from the deployed surface audit")
    cursor = 0
    for chapter, event in zip(run["chapters"], events(arrays), strict=True):
        title, i, first, k, last = event[:5]
        row = chapter["focus"]
        if (
            chapter["title"] != title
            or chapter["index"] != i
            or chapter["first"] != first
            or chapter["last"] != last
            or chapter["start_frame"] != cursor
            or row["tick"] != k
            or row["index"] != i
            or chapter["focus_frame"] != cursor + k - first
        ):
            raise ValueError("Finger roll focus differs from the audited time")
        for key in ("force_n", "mesh_gap_mm"):
            if not np.array_equal(row[key], arrays[key][i, k]):
                raise ValueError("Finger roll differs from a fingertip reading")
        for key in ("sphere_gap_mm", "capsule_gap_mm", "axis_fraction"):
            if abs(row[key] - arrays[key][i, k, MID]) > 1e-9 or not np.isfinite(
                row[key]
            ):
                raise ValueError("Finger roll differs from the measured primitive")
        cursor += last - first + HOLD
        if chapter["end_frame"] != cursor:
            raise ValueError("Unexpected finger roll duration")
    if cursor != run["frames"]:
        raise ValueError("Missing finger roll frames")


def verify_pad_paths(root, run, manifest):
    import g1_pad_motion as motion

    path = root / "pressure_progress/run.json"
    check(path, run["progress_sha256"])
    progress = read(path)
    inverse = read(root / "train/run.json")
    summary = read(root / "tight/summary.json")
    trace = root / "tight/pairs.jsonl"
    check(trace, summary["pairs_sha256"])
    if (
        run["kind"] != "g1-pad-traction-film"
        or summary["pairs_sha256"] != run["pairs_sha256"]
        or summary["current"]["policy_sha256"] != manifest["policy_sha256"]
        or summary["trials"] != 128
        or summary["court"] != "arena"
        or len(progress["trials"]) != summary["trials"]
        or any(
            progress[key] != inverse[key]
            for key in ("pressure_sha256", "pulses_sha256", "court_sha256")
        )
    ):
        raise ValueError("Pressure-motion film does not match the deployed arm")
    with trace.open() as stream:
        pairs = [json.loads(row) for row in stream]
    data = motion.validate(progress, pairs, manifest, run["pairs_sha256"])
    plan = motion.chapters(data["selection"])
    for chapter, expected in zip(run["chapters"], plan, strict=True):
        i = expected["trial_id"]
        trial = pairs[i]["trial"]
        if (
            any(chapter[k] != v for k, v in expected.items())
            or chapter["lag_ms"] != trial["delay"] * motion.FRAME_MS
            or chapter["diameter_mm"] != 2000 * trial["radius"]
        ):
            raise ValueError("Wrong pad path trial or release window")
        for name, index in (
            ("before", 0),
            ("after", -2 if expected["stage"] == 1 else -1),
        ):
            record = data["table"][index][i]
            if any(chapter[name][k] != record[k] for k in ("handoff", "path_mm")):
                raise ValueError("Displayed pad path differs from the measured trial")


def check_rise_progress(root, film, manifest, folder):
    """Independently recover both training examples and the displayed results."""
    import render_g1_rise_progress as movie

    update, progress = root / folder / "updates", root / folder / "progress"
    report, clips = movie.load(root, update, progress)
    expected = movie.movie_info(update, progress, report, clips)
    if film["teacher_policy_sha256"] != manifest["policy_sha256"] or any(
        film.get(k) != value for k, value in expected.items()
    ):
        raise ValueError("Different rise training records or chapter times")


def check_rise_wrist(root, film, manifest):
    """Rebuild both noisy wrist cases from their reset and compare every tick."""
    import numpy as np
    from audit_g1_wrist_clearance import RISE_LABELS, RISE_TRIALS, replay_rise
    from g1_rise import load_update
    from render_g1_wrist_clearance import DT, schedule

    directory = root / "rise_wrist/updates"
    source = root / "deploy/court.xml"
    check(directory / "run.json", film["rise_run_sha256"])
    train = read(root / "train/run.json")
    weights, fit = load_update(directory, source, train["lift_sha256"])
    if (
        film["kind"] != "g1-rise-wrist-film"
        or film.get("development") is not True
        or fit["teacher_policy_sha256"] != manifest["policy_sha256"]
        or film["court_sha256"] != manifest["court_sha256"]
        or film["pairs_sha256"] != fit["pairs_sha256"]
        or film["pairs_sha256"] != train["pairs_sha256"]
        or film["policies"] != [fit["before_sha256"], fit["lift_sha256"]]
        or film["labels"] != list(RISE_LABELS)
        or film["dt"] != DT
    ):
        raise ValueError("Inconsistent wrist training film")
    traces = []
    for case, item in zip(RISE_TRIALS, film["examples"], strict=True):
        trace, replayed = replay_rise(source, None, weights, *case)
        traces.append(trace)
        if item.keys() != replayed.keys():
            raise ValueError("Missing wrist observations")
        for key, value in replayed.items():
            if isinstance(value, list):
                if np.shape(item[key]) != np.shape(value) or not np.allclose(
                    item[key], value, atol=1e-7, rtol=1e-8
                ):
                    raise ValueError("Mismatched wrist pose or pressure")
            elif value != item[key]:
                raise ValueError("Mismatched wrist case")
    steps = list(schedule(traces))
    if film["chapters"] != steps or film["frames"] != steps[-1]["end_frame"]:
        raise ValueError("Inconsistent wrist timeline")


def check_rise_film(root, film, manifest, folder="rise"):
    """Repeat every incoming pose before accepting the recorded forces and gaps."""
    import numpy as np
    import render_g1_rise as movie
    from g1_rise import load_update

    source = root / "deploy/court.xml"
    weights, fit = load_update(
        root / folder / "updates", source, read(root / "train/run.json")["lift_sha256"]
    )
    indices = [clip["pad_index"] for clip in film["clips"]]
    if (
        film.get("kind") != "g1-rise-film"
        or film.get("development") is not True
        or not indices
        or len(set(indices)) != len(indices)
        or fit["teacher_policy_sha256"] != manifest["policy_sha256"]
        or fit["court_sha256"] != manifest["court_sha256"]
        or film["court_sha256"] != fit["court_sha256"]
        or film["policies"] != [fit["before_sha256"], fit["lift_sha256"]]
        or film["seed"] != movie.SEED
        or film["labels"] != list(movie.LABELS)
        or film["digits"] != list(movie.SUPPORT)
        or film["dt"] != movie.DT
        or film["threshold_n"] != movie.THRESHOLD_N
    ):
        raise ValueError("Inconsistent rise film or teacher")
    frame, timeline = 0, []
    for clip in film["clips"]:
        index = clip["pad_index"]
        model, trial = movie.example(source, index)
        start = movie.RISE.start + trial["delay"]
        if clip["trial"] != trial or clip["first_tick"] != start:
            raise ValueError("Different rise reset or sensor batch")
        stages = movie.replay(model, trial, weights)
        for observed, trace in zip(clip["stages"], stages, strict=True):
            force = trace.tips[:, 1]
            mesh = np.asarray(observed["right_mesh_mm"])
            arrays = (
                (observed["right_tip_n"], force),
                (observed["right_collider_mm"], trace.gaps[:, 1]),
                (observed["right_tip_mm_s"], trace.speeds[:, 1]),
            )
            if (
                mesh.shape != force.shape
                or not np.isfinite(mesh).all()
                or (mesh[force > 1e-6] > 1e-4).any()
                or any(
                    np.shape(x) != y.shape
                    or not np.allclose(x, y, rtol=1e-8, atol=1e-7)
                    for x, y in arrays
                )
                or observed["metrics"].keys() != trace.metrics.keys()
                or any(
                    not np.isclose(observed["metrics"][k], v, atol=1e-7, rtol=1e-8)
                    for k, v in trace.metrics.items()
                )
            ):
                raise ValueError("Inconsistent rise contact or motion")
        focus = movie.focus_tick(index, stages)
        for kind, k, hold in movie.schedule(focus, sections=index == indices[0]):
            if hold > 1:
                timeline.append(
                    dict(
                        frame=frame,
                        pad_index=index,
                        kind=kind,
                        tick=start + k,
                        hold=hold,
                    )
                )
            frame += hold
    if film["chapters"] != timeline or film["frames"] != frame:
        raise ValueError("Inconsistent rise timeline")


def check_near_film(root, film, manifest):
    """Verify the court, actors, calibration, shared trial and native clocks."""
    from g1_pad_edges import edge_case

    near = root / "near"
    check(near / "train/run.json", film["fit_sha256"])
    info = read(near / "train/run.json")
    if info.get("wrist_reserve") != film.get("wrist_reserve"):
        raise ValueError("Different wrist calibration in the near film")
    if "wrist_reserve" in info:
        from render_g1_near_reach import verify

        verify(near / "train")
    check(near / "train/releases.npy", info["releases_sha256"])
    check(near / "train/checkpoint.json", info["checkpoint_sha256"])
    current = read(near / "deploy/manifest.json")
    check(near / "deploy/policy.onnx", current["policy_sha256"])
    check(near / "deploy/court.xml", current["court_sha256"])
    rows = film["outcomes"]
    if (
        film["kind"] != "g1-near-reach-film"
        or info["kind"] != "g1-near-reach"
        or info["teacher_sha256"] != manifest["checkpoint_sha256"]
        or info["checkpoint_sha256"] != current["checkpoint_sha256"]
        or info["court_sha256"] != current["court_sha256"]
        or info["court_sha256"] != manifest["court_sha256"]
        or info["court_sha256"] != film["court_sha256"]
        or [r["sha256"] for r in rows]
        != [manifest["policy_sha256"], current["policy_sha256"]]
        or info["candidates"] != film["forecasts"]
        or info["selected"] != film["selected"]
        or rows[0]["proposal_m"] != rows[1]["proposal_m"]
        or film["trial"]
        != edge_case(film["pad_index"], film["seed"], 1, 1, 120, 1.5, 0.04)
    ):
        raise ValueError("Inconsistent near-shot comparison")
    if "edge_selection" in film:
        from g1_entry_challenge import near_challenge

        audit, pair, policies = near_challenge(near, film["seed"])
        if (
            audit != film["edge_selection"]
            or pair["trial"] != film["trial"]
            or [p["policy_sha256"] for p in policies] != [r["sha256"] for r in rows]
            or any(p["court_sha256"] != film["court_sha256"] for p in policies)
            or any(
                pair[label][k] != outcome[k]
                for label, outcome in zip(("previous", "current"), rows, strict=True)
                for k in ("free_radial_cm", "clearance_lower_mm", "rim_contact")
            )
        ):
            raise ValueError("Different near edge selection")
    items = film["chapters"]
    delay = film["trial"]["delay"]
    if (
        [c["kind"] for c in items]
        != ["wide", "hand", "hand", "net", "net", "net", "calibration"]
        or items[2]["tick"] != 236 + delay
        or items[4]["tick"] != rows[0]["closest_tick"]
        or film["frames"] != items[-1]["frame"] + 5 * film["fps"]
        or any(
            a["frame"] + a["hold"] > b["frame"]
            for a, b in zip(items[:-1], items[1:], strict=True)
        )
    ):
        raise ValueError("Inconsistent near-shot timeline")
    check_push_rows(rows, delay)


def check_push_rows(rows, delay):
    import numpy as np

    for row in rows:
        force = np.asarray(row["tip_n"])
        gap = np.asarray(row["tip_gap_mm"])
        if (
            row["tip_first_tick"] != 175 + delay
            or not 0 <= row["stream_max_error"] <= 1e-9
            or force.shape != (109, 2)
            or gap.shape != force.shape
            or not np.isfinite(force).all()
            or not np.isfinite(gap).all()
            or (force < 0).any()
            or (gap[force > 1e-6] > 1e-4).any()
            or 2 * (force[56:85].min(1) >= 0.1).sum() != row["fingers"]["push_pair_ms"]
            or abs(force[56:85].min() - row["fingers"]["min_weaker_finger_n"]) > 1e-6
        ):
            raise ValueError("Inconsistent near-shot fingertip data")


def hand_clock(region, first_frame):
    """Use the incoming frame and both hands' forces at that same native step."""
    import numpy as np

    from embodiedforge.basketball.finger_loads import (
        PUSH,
        RISE,
        THRESHOLD_N,
        support_order,
    )
    from embodiedforge.basketball.hand_geometry import REGIONS
    from embodiedforge.basketball.scene import DT

    if (
        region.ndim != 3
        or region.shape[1:] != (2, len(REGIONS))
        or len(region) <= PUSH[1]
        or not np.isfinite(region).all()
        or (region < 0).any()
    ):
        raise ValueError("Expected both complete nonnegative hand traces")
    ids = [
        REGIONS.index(k) for k in ("index", "middle", "ring", "little", "thumb", "palm")
    ]
    parts = region[..., ids]
    hand = region.sum(-1)
    active = hand > THRESHOLD_N
    strength, single = support_order(region)
    ticks = np.arange(len(region))
    events = []

    def first(mask, label):
        if mask.any():
            events.append([int(mask.argmax()), label])

    first(active.all(axis=1), "双手接球")
    first((parts[:, :, :3] > THRESHOLD_N).all(axis=(1, 2)), "六指托球")
    if single[RISE, 1].any():
        force = np.where(single[RISE, 1], strength[RISE, 1, -1], 0.0)
        events.append([int(RISE.start + force.argmax()), "右手单指峰值"])
    first(
        (ticks >= RISE.stop) & single[:, 0] & (parts[:, 0, 3] > THRESHOLD_N),
        "仅左小指扶球",
    )
    first(
        (ticks >= PUSH[0])
        & (ticks < PUSH[1])
        & (parts[:, 1, :2] > THRESHOLD_N).all(axis=1),
        "双指推球",
    )
    for side, label in enumerate(("左手卸力", "右手卸力")):
        loaded = np.flatnonzero(active[:, side])
        if not len(loaded) or loaded[-1] == len(region) - 1:
            raise ValueError("Missing last handoff frame")
        events.append([int(loaded[-1] + 1), label])
    return dict(
        start=first_frame,
        dt_ms=1000 * DT,
        threshold=THRESHOLD_N,
        events=sorted(events),
        loads=parts.round(6).tolist(),
        total=hand.round(6).tolist(),
        active=(parts > THRESHOLD_N).tolist(),
    )


def link_hand_contact(entry, view, film, manifest):
    """Link a contact probe only on the actual paired recording and clock."""
    from embodiedforge.basketball.scene import G1_SHA256

    probe = entry / "contact"
    if not (probe / "run.json").is_file():
        return
    meta = read(probe / "run.json")
    check(probe / "contact.csv", meta["csv_sha256"])
    page = probe / "index.html"
    check(page, meta["html_sha256"])
    expected = dict(
        video_sha256=film["video_sha256"],
        evaluation_sha256=film["evaluation_sha256"],
        policy_sha256=manifest["policy_sha256"],
        court_sha256=manifest["court_sha256"],
        g1_sha256=G1_SHA256,
    )
    if (
        meta["kind"] != "g1-hand-contact"
        or meta["frames"] != len(view["loads"])
        or any(meta[k] != v for k, v in expected.items())
    ):
        raise ValueError("The hand probe and paired recording differ")
    prefix = "\nconst d="
    content = page.read_text(encoding="utf-8")
    if content.count(prefix) != 1:
        raise ValueError("Missing embedded hand measurements")
    values = json.loads(content.split(prefix, 1)[1].splitlines()[0])
    fingers = ["index", "middle", "ring", "little", "thumb", "palm"]
    if (
        any(values[key] != value for key, value in expected.items())
        or values["parts"] != fingers
        or values["fps"] != film["fps"]
        or values["frames"] != film["frames"]
        or values["start_frame"] != view["start"]
        or values["threshold_n"] != view["threshold"]
        or any(
            values[k] != view[k]
            for k in ("loads", "events", "dt_ms", "active", "total")
        )
    ):
        raise ValueError("Mismatched hand probe time or forces")
    view["contact"] = fingers


def entry_manifest(root, manifest):
    """Verify both calibration steps before displaying the final release."""
    from render_g1_training import clean_fit

    parent = manifest
    for path, kind in (
        (root / "near", "g1-near-reach"),
        (root / "near/entry", "g1-shallow-entry"),
    ):
        fit = clean_fit(path / "train")
        current = read(path / "deploy/manifest.json")
        check(path / "deploy/policy.onnx", current["policy_sha256"])
        check(path / "deploy/court.xml", current["court_sha256"])
        if (
            fit["kind"] != kind
            or fit["teacher_sha256"] != parent["checkpoint_sha256"]
            or fit.get("teacher_policy_sha256", parent["policy_sha256"])
            != parent["policy_sha256"]
            or fit["checkpoint_sha256"] != current["checkpoint_sha256"]
            or fit["court_sha256"] != current["court_sha256"]
            or current["court_sha256"] != manifest["court_sha256"]
        ):
            raise ValueError("Different entry calibration for the paired hand views")
        parent = current
    return parent


def check_entry_clean(root, film, manifest):
    """Bind both close-ups to the post-calibration ONNX and its recorded clock."""
    from dataclasses import asdict

    from render_g1_training import FOCUS, FPS, SPOTS, sequence

    from embodiedforge.basketball.recording import load_recording
    from embodiedforge.basketball.scene import DT

    parent = entry_manifest(root, manifest)
    target = root / "near/entry"
    check(target / "train/run.json", film["progress_sha256"])
    check(target / "arena/run.json", film["evaluation_sha256"])
    recording = load_recording(target / "arena")
    if (
        film["kind"] != "g1-training-film"
        or not film["clean"]
        or film["dt"] != DT
        or film["fps"] != FPS
        or recording.run["court"] != "arena"
        or recording.run["court_sha256"] != parent["court_sha256"]
        or recording.run["policy_sha256"] != parent["policy_sha256"]
        or film["policy_sha256"] != parent["policy_sha256"]
        or recording.hand_region_loads_n is None
    ):
        raise ValueError("Expected the paired entry replay on its original arena")
    timeline, cursor = [], 0
    for clip in sequence(True, paired_hands=True):
        chapter = dict(asdict(clip), start_frame=cursor)
        if clip.name == "hands":
            chapter["spot"] = SPOTS[FOCUS].name
            view = hand_clock(recording.hand_region_loads_n[FOCUS, clip.ticks], cursor)
        timeline.append(chapter)
        cursor += len(clip.ticks) + clip.hold
    if timeline != film["chapters"] or cursor != film["frames"]:
        raise ValueError("Mismatched left and right camera timing")
    link_hand_contact(target, view, film, parent)
    return view


def check_entry_shapes(root, film, manifest):
    """Match both panels, held frames and optional probes to the same native steps."""
    from audit_g1_contact_mesh import measurements
    from render_g1_contact_shapes import (
        ACTIVE,
        FPS,
        SPOTS,
        contact_sequence,
        contact_timeline,
    )
    from render_g1_training import FOCUS

    from embodiedforge.basketball.recording import load_recording
    from embodiedforge.basketball.scene import DT

    target = root / "near/entry"
    parent = entry_manifest(root, manifest)
    recording = load_recording(target / "arena")
    run = recording.run
    if (
        film["kind"] != "g1-contact-shapes"
        or film.get("transfer") is not True
        or film["spot"] != SPOTS[FOCUS].name
        or film["dt"] != DT
        or film["fps"] != FPS
        or film["min_force_n"] != ACTIVE
        or run["court"] != "arena"
        or run["court_sha256"] != parent["court_sha256"]
        or run["policy_sha256"] != parent["policy_sha256"]
        or film["policy_sha256"] != parent["policy_sha256"]
        or film["recording_sha256"] != run["recordings"]["policy"]["sha256"]
    ):
        raise ValueError("Expected the calibrated contact shapes and arena")
    check(target / "arena/replays.npz", film["recording_sha256"])
    check(target / "points/points.csv", film["points_sha256"])
    measurements(target, recording, FOCUS)
    measured = film.get("load_captions", False)
    if type(measured) is not bool or (
        measured and film.get("court_sha256") != run["court_sha256"]
    ):
        raise ValueError("Different court for the contact overlay")
    segments = contact_sequence(recording, FOCUS, transfer=True, measured=measured)
    timeline, frames, count = contact_timeline(segments)
    if timeline != film["chapters"] or count != film["frames"]:
        raise ValueError("Mismatched contact shapes timing")
    view = hand_clock(recording.hand_region_loads_n[FOCUS, : len(frames)], 0)
    view["frames"] = frames
    if (target / "distal/run.json").is_file():
        from g1_distal_motion import audit, readings

        view["tips"] = readings(audit(target, recording, [FOCUS]), view)
    if (target / "contact/run.json").is_file():
        # The probe belongs to the two-camera film, which ends slightly earlier.
        clean = read(target / "clean/run.json")
        check(target / "clean/replay.mp4", clean["video_sha256"])
        paired = check_entry_clean(root, clean, manifest)
        common = min(len(frames), len(paired["loads"]))
        if any(
            paired[key][:common] != view[key][:common]
            for key in ("loads", "active", "total")
        ):
            raise ValueError("Contact films disagree on the same physical step")
        view["contact"] = paired["contact"]
        view["contactSteps"] = common
    return view


def camera_clock(film, *, detail_only, clean):
    """Map each rendered image, including holds, to one incoming native pose."""
    import render_g1_hand_camera as movie

    rows = list(movie.schedule(detail_only=detail_only, clean=clean))
    views = {}
    marks = []
    for row in rows:
        view = row["view"]
        if row["held"] or view not in views:
            marks.append(dict(frame=row["frame"], title=movie.title(row)))
        views.setdefault(view, len(views))
    recorded = film["timeline"]
    if (
        film["kind"] != "g1-hand-camera-film"
        or film["detail_only"] is not detail_only
        or film["clean"] is not clean
        or film["fps"] != movie.FPS
        or film["dt"] != movie.DT
        or film["frames"] != rows[-1]["frame"] + rows[-1]["count"]
        or film["chapters"] != marks
        or len(recorded) != len(rows)
        or any(
            any(got.get(k) != v for k, v in wanted.items())
            or len(got["image_sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in got["image_sha256"])
            for got, wanted in zip(recorded, rows, strict=True)
        )
    ):
        raise ValueError("Changed hand camera sequence")
    return dict(
        frames=[r["frame"] for r in rows],
        events=[
            [
                next(i for i, r in enumerate(rows) if r["frame"] == ch["frame"]),
                ch["title"],
            ]
            for ch in marks
        ],
        camera=dict(
            names=[movie.TITLES[key] for key in views],
            views=[views[r["view"]] for r in rows],
            ticks=[r["tick"] for r in rows],
            left=views.get("left"),
        ),
    )


def check_entry_camera(root, film, manifest, mode):
    """Verify the filmed pads against the recorded forces and distal mesh audit."""
    import numpy as np
    import render_g1_hand_camera as movie
    from g1_distal_motion import audit, readings
    from render_g1_training import FOCUS, SPOTS

    from embodiedforge.basketball.recording import load_recording
    from embodiedforge.basketball.scene import BALL_RADIUS, DT, G1_SHA256

    parent = entry_manifest(root, manifest)
    target = root / "near/entry"
    record = load_recording(target / "arena")
    check(root / mode / "poster.jpg", film["poster_sha256"])
    reading = {
        k: np.asarray(film["readings"][k], dtype=float)
        for k in ("force_n", "mesh_mm", "collider_mm", "hand_n")
    }
    meta = film["capture"]
    movie.validate(meta, film["render"], *reading.values())
    release = round(record.shots[FOCUS]["release_s"] / DT)
    if (
        record.run["court"] != "arena"
        or not record.middle_capsule
        or meta["spot"] != FOCUS
        or meta["name"] != SPOTS[FOCUS].name
        or meta["radius"] != BALL_RADIUS
        or meta["g1_sha256"] != G1_SHA256
        or meta["recording_sha256"] != record.run["recordings"]["policy"]["sha256"]
        or any(
            meta[k] != record.run[k] or meta[k] != parent[k]
            for k in ("court_sha256", "policy_sha256")
        )
        or meta["release"] != release
        or meta["count"] != release + 50
    ):
        raise ValueError("Hand camera belongs to a different shot")
    region = record.hand_region_loads_n[FOCUS, : meta["count"]]
    view = hand_clock(region, 0)
    view["tips"] = readings(audit(target, record, [FOCUS]), view)
    np.testing.assert_allclose(reading["hand_n"], region.sum(-1), atol=1e-6, rtol=0)
    for field, key in (
        ("force_n", "force_n"),
        ("mesh_mm", "mesh_gap_mm"),
        ("collider_mm", "collider_mm"),
    ):
        witness = np.asarray(view["tips"][key])
        np.testing.assert_allclose(
            reading[field][: len(witness)],
            witness[..., : len(meta["tips"])],
            atol=1e-5,
            rtol=0,
        )
    if len(witness) <= release or (reading["force_n"][len(witness) :] > 1e-6).any():
        raise ValueError("Incomplete fingertip audit for filmed touch")
    if (target / "contact/run.json").is_file():
        paired = check_entry_clean(root, read(target / "clean/run.json"), manifest)
        view["contact"] = paired["contact"]
        view["contactSteps"] = min(len(paired["loads"]), len(view["loads"]))
    detail, clean = CAMERA_FILMS[mode]
    view.update(camera_clock(film, detail_only=detail, clean=clean))
    return view


def check_entry_film(root, film, manifest, *, challenge=False):
    """Repeat the paired arena shots and all checkpoint updates before publication."""
    import numpy as np
    import render_g1_entry as movie
    from render_g1_push import TIPS

    from embodiedforge.basketball.hand_geometry import REGIONS

    tip_ids = [REGIONS.index(name) for name in TIPS]
    near = root / "near"
    info = read(near / "train/run.json")
    if (
        info.get("teacher_sha256") != manifest["checkpoint_sha256"]
        or info["court_sha256"] != manifest["court_sha256"]
        or len(film["comparisons"]) != 2
    ):
        raise ValueError("Mismatched reference for the entry film")
    if challenge:
        key = "trial_index"
        shots, expected = movie.collect(near, near / "entry", challenge=True)
    else:
        key = "pad_index"
        shots, expected = movie.collect(
            near, near / "entry", *(r[key] for r in film["comparisons"])
        )
    for name, value in expected.items():
        if name != "comparisons" and value != film[name]:
            raise ValueError(f"Different entry training data in {name}")
    chapters = []
    frame = 0
    for j, (record, (replays, item)) in enumerate(
        zip(film["comparisons"], shots, strict=True)
    ):
        if any(record[k] != v for k, v in item.items() if k != "outcomes"):
            raise ValueError("Different entry calibration or reset")
        delay = item["trial"]["delay"]
        check_push_rows(record["outcomes"], delay)

        for row, outcome, shot in zip(
            record["outcomes"], item["outcomes"], replays, strict=True
        ):
            if any(row[k] != v for k, v in outcome.items()):
                raise ValueError("Different entry arena replay")
            np.testing.assert_allclose(
                row["tip_n"],
                shot.hand_region_loads_n[175 + delay : 284 + delay, 1][:, tip_ids],
                atol=1e-6,
                rtol=1e-6,
            )
        for kind, tick, _, hold in movie.actions(item):
            if not chapters or chapters[-1]["kind"] != kind or hold > 1:
                chapters.append(
                    dict(
                        kind=kind,
                        tick=tick,
                        frame=frame,
                        hold=hold,
                        **{key: item[key]},
                    )
                )
            frame += hold
        if not j:
            count = len(expected["progress"])
            for step in range(count):
                hold = movie.STEP_FRAMES if step < count - 1 else 2 * movie.FPS
                chapters.append(dict(kind="update", step=step, frame=frame, hold=hold))
                frame += hold
    chapters.append(dict(kind="summary", frame=frame, hold=movie.CARD_FRAMES))
    if film["chapters"] != chapters or film["frames"] != frame + movie.CARD_FRAMES:
        raise ValueError("Different entry film timeline")


def check_substep_film(root, film, manifest):
    """Bind the clips to both intermediate checkpoints and all three audits."""
    from compare_g1_substeps import paired
    from compare_g1_substeps import read as read_series

    from embodiedforge.basketball.deploy import Deployment

    if (
        film["kind"] != "g1-substep-training-film"
        or film["sample"] != "boundary"
        or film["frames"] != film["scoreboard_frame"] + 5 * film["fps"]
        or len(film["cases"]) != 5
    ):
        raise ValueError("Incomplete substep film")
    folder = root / "integration"
    pilot = folder / "pilot"
    if (pilot / "release/run.json").is_file():
        refined = pilot / "refined"
        release = pilot / "release"
        arm = pilot / "aim"
        mid = arm / "train"
        audits = [p / "integration/boundary" for p in (root, arm, refined)]
    else:
        refined = root.with_name(root.name + "_rates")
        release = refined / "release"
        arm = refined / "integration/development"
        mid = refined / "aim"
        audits = [arm / stage for stage in ("teacher", "arm", "policy")]
    check(refined / "train/run.json", film["stance_sha256"])
    check(release / "run.json", film["release_sha256"])
    meta = read(refined / "train/run.json")
    check(mid / "run.json", meta["stance"]["initial_sha256"])
    training = read(release / "run.json")
    arm_meta = read(mid / "run.json")
    if (
        meta["release_sha256"] != film["release_sha256"]
        or arm_meta["release_sha256"] != film["release_sha256"]
        or training["teacher"]["policy_sha256"] != manifest["policy_sha256"]
        or training["teacher"] != film["cases"][0]["teacher"]
        or training["history"] != [s["training"] for s in film["cases"][0]["metrics"]]
    ):
        raise ValueError("Inconsistent release film checkpoints")
    rows = []
    checkpoints = (manifest, arm_meta, meta)
    for root_path, audit, report, checkpoint in zip(
        (root, arm, refined), audits, film["integration"], checkpoints, strict=True
    ):
        actor = Deployment(root_path / "deploy")
        records, actual = read_series(audit, actor, "boundary")
        if (
            actual != report
            or actor.manifest["court_sha256"] != manifest["court_sha256"]
            or actor.manifest["checkpoint_sha256"] != checkpoint["checkpoint_sha256"]
        ):
            raise ValueError("Mismatched integration movie or ONNX policy")
        rows.append(records)
    for variant in rows[1:]:
        paired(rows[0], variant)
    for case in film["cases"][1:]:
        j = case["index"]
        ref = 1 if case["kind"] == "stance" else 0
        if case["trial"] != rows[ref][j]["trial"] or case["metrics"] != [
            rows[k][j]["factors"]["4"] for k in (ref, 2)
        ]:
            raise ValueError("Movie sample is not in the recorded development set")
    cursor = 0
    for c in film["chapters"]:
        if (
            c["first"] != cursor
            or not cursor <= c["focus_frame"] < c["end"]
            or c["kind"] != film["cases"][c["case"]]["kind"]
        ):
            raise ValueError("Inconsistent substep chapter")
        cursor = c["end"]
    if cursor != film["scoreboard_frame"]:
        raise ValueError("Unexpected integration scoreboard time")


def link_pickup_viewer(study, movie, clips, groups):
    """Link only the verified pre-contact timeline of this same catch."""
    folder = study / "catch_inspect"
    if not (folder / "run.json").is_file():
        return
    from review_g1_catch_onset import describe

    from embodiedforge.basketball.finger_loads import THRESHOLD_N
    from embodiedforge.basketball.scene import DT

    viewer = read(folder / "run.json")
    fields = ("audit_sha256", "support_run_sha256", "court_sha256")
    cases = describe(clips)
    if (
        viewer["kind"] != "g1-catch-onset-viewer"
        or viewer["dt"] != DT
        or viewer["threshold_n"] != THRESHOLD_N
        or viewer["cases"] != cases
        or any(viewer[k] != movie[k] for k in fields)
        or len(groups) != len(cases)
    ):
        raise ValueError("Different 3D catch replay or training record")
    check(folder / "index.html", viewer["viewer_sha256"])
    for (key, case), group in zip(cases.items(), groups, strict=True):
        if (
            key != f"shot-{group['sample']}"
            or len(group["frames"]) != case["frames"]
            or group["side"] != case["side"]
            or group["touch"] != case["focus"]
            or group["pair"] != case["pair"]
            or group["ms"] != 1000 * DT / case["factor"]
        ):
            raise ValueError("Film and native catch replay have different times")
        group["viewer"] = key


def link_transfer_viewer(study, movie, clips, groups):
    """Only link the 3D replay built from this exact fit, clip and native clock."""
    folder = study / "tail_inspect"
    if not (folder / "run.json").is_file():
        return
    from review_g1_rise_tail import describe

    from embodiedforge.basketball.finger_loads import THRESHOLD_N
    from embodiedforge.basketball.scene import DT

    viewer = read(folder / "run.json")
    fields = ("teacher_policy_sha256", "update_sha256", "progress_sha256")
    cases = describe(clips)
    if (
        viewer["kind"] != "g1-rise-tail-viewer"
        or viewer["dt"] != DT
        or viewer["threshold_n"] != THRESHOLD_N
        or viewer["cases"] != cases
        or any(viewer[k] != movie[k] for k in fields)
        or len(groups) != len(cases)
    ):
        raise ValueError("Different 3D transfer replay or training record")
    check(folder / "index.html", viewer["viewer_sha256"])
    for (name, case), group in zip(cases.items(), groups, strict=True):
        if (
            group["side"] != case["side"]
            or group["rows"][group["focus"]]["step"] != case["focus"]
            or any(
                not 0 <= r["step"] < case["frames"]
                or r["ms"] != (r["step"] + case["start"]) * 1000 * DT / case["factor"]
                for r in group["rows"]
            )
        ):
            raise ValueError("Film and native transfer replay have different times")
        group["sample"] = name


def film(root, mode, manifest, training):
    folder = root / mode
    run = read(folder / "run.json")
    check(folder / "replay.mp4", run["video_sha256"])
    if run["fps"] != 50 or not (folder / "poster.jpg").is_file():
        raise ValueError("Expected a 50 fps film and poster")
    if (
        mode
        in (
            "clean",
            "forces",
            "inside",
            "finger_roll",
            "shapes",
            "section",
            "push",
            "guide",
            "withdrawal",
            "continuity",
            "firmness",
            "restarts",
            "push_grid",
            "margin",
            "response",
            "aim_pairs",
            "pressure",
            "pad_paths",
            "recovery",
            "rim",
        )
        and run["policy_sha256"] != manifest["policy_sha256"]
    ):
        raise ValueError("Film policy differs from deployment")
    if mode == "forces":
        verify_force_film(root, run)
    if mode == "near/entry/forces":
        calibrated = entry_manifest(root, manifest)
        if run["policy_sha256"] != calibrated["policy_sha256"]:
            raise ValueError("Force film does not use the calibrated policy")
        verify_force_film(root / "near/entry", run)
    if mode == "finger_roll":
        verify_finger_roll(root, run, manifest)
    if mode in CATCH_FILMS:
        import render_g1_catch_onset as catch_movie

        study = root / mode.split("/")[0]
        report, clips = catch_movie.load(root, study)
        expected = catch_movie.movie_info(study, report, clips)
        if any(run.get(k) != v for k, v in expected.items()):
            raise ValueError("Different first contact, hand geometry or timeline")
        pickup = catch_movie.catch_review(clips, expected["shots"])
        link_pickup_viewer(study, run, clips, pickup)
    if mode in FRICTION_FILMS:
        import render_g1_rise_friction as friction_movie

        study = root / mode.split("/")[0]
        audit, segments, clips = friction_movie.load(root, study)
        expected = friction_movie.movie_info(study, audit, segments, clips)
        if run["teacher_policy_sha256"] != manifest["policy_sha256"] or any(
            run.get(k) != v for k, v in expected.items()
        ):
            raise ValueError("Different friction, slip or shot timeline")
        friction_rows = dict(
            probes=run["probes"],
            summary=run["chapters"][-1]["frame"],
            near_limit=run["near_limit"],
            threshold=run["threshold_n"],
        )
    if mode in INDEX_FILMS:
        import render_g1_index_handoff as handoff

        study = folder.parent
        teacher = root.with_name(root.name.removesuffix("_stance") + "_fixed")
        pulses, measured = study / "arm", study / "measured"
        fit = read(pulses / "run.json")
        parent = read(root / "pressure_progress/run.json")
        if (
            fit.get("traction_from", {}).get("run_sha256")
            != parent["pressure_run_sha256"]
            or fit["teacher_sha256"] != parent["teacher_sha256"]
            or fit["court_sha256"] != manifest["court_sha256"]
            or not fit.get("index_handoff")
            or fit.get("handoff_revision", 1)
            != (1 if mode == "index_handoff/film" else 3)
            or run.get("deployed_policy_sha256") is not None
        ):
            raise ValueError("Different initial arm or pickup for the index handoff")
        audit, clips = handoff.load(teacher, pulses, measured)
        expected = handoff.movie_info(measured, audit, clips)
        if any(run.get(k) != v for k, v in expected.items()):
            raise ValueError("Different shooting finger, contact force or movie timing")
        index_rows = dict(
            samples=expected["samples"],
            summary=expected["chapters"][-1]["frame"],
            labels=expected["labels"],
            threshold=expected["threshold_n"],
        )
    if mode in SHARING_FILMS:
        import render_g1_tip_sharing as sharing

        study = root / mode.split("/")[0]
        measured = study / "load_share"
        audit, clips = sharing.load(
            root,
            root / "rise_transfer",
            root / "rise_mesh/updates",
            study / "updates",
            measured,
        )
        expected = sharing.movie_info(measured, audit, clips)
        if run["teacher_policy_sha256"] != manifest["policy_sha256"] or any(
            run.get(k) != v for k, v in expected.items()
        ):
            raise ValueError("Different load sharing, pickup timeline or mesh gaps")
        share_rows = dict(
            samples=expected["samples"],
            summary=expected["chapters"][-1]["frame"],
            threshold=expected["threshold_n"],
            dominant=expected["dominant_fraction"],
            table=expected["table"],
        )
    if mode in CLOCK_FILMS:
        import render_g1_grip_clock as clock

        start, labels = CLOCK_FILMS[mode]
        audit, clips = clock.load(
            root,
            root / "rise_guarded/risk-1",
            root / start,
            folder.parent,
            root / "rise_mesh/challenge",
        )
        expected = clock.movie_info(audit, clips, labels)
        if run["teacher_policy_sha256"] != manifest["policy_sha256"] or any(
            run.get(k) != v for k, v in expected.items()
        ):
            raise ValueError("Different physics rate, finger contact or fixed interval")
        fixed_rows = clock.review(expected, clips)
    if mode in FIXED_FILMS:
        import render_g1_fixed_grip as fixed

        study = root / mode.split("/")[0]
        measured = study / "fixed_grip"
        audit, clips = fixed.load(
            root,
            root / "rise_transfer",
            root / "rise_slide/updates",
            study / "updates",
            measured,
        )
        expected = fixed.movie_info(measured, audit, clips)
        if run["teacher_policy_sha256"] != manifest["policy_sha256"] or any(
            run.get(k) != v for k, v in expected.items()
        ):
            raise ValueError("Different fixed grip interval, fingertip or force")
        fixed_rows = dict(
            samples=expected["samples"],
            summary=expected["chapters"][-1]["frame"],
            sections={
                str(item["shot"]): item["frame"]
                for item in expected["chapters"]
                if item["kind"] == "section"
            },
            threshold=expected["threshold_n"],
        )
    if mode in GUARD_FILMS:
        import render_g1_guard_window as guard_movie

        study = root / mode.split("/")[0]
        reference = None if mode == "rise_slide/guard" else root / "rise_slide"
        expected, wrist = guard_movie.load(root, study, reference)
        if run["teacher_policy_sha256"] != manifest["policy_sha256"] or any(
            run.get(k) != v for k, v in expected.items()
        ):
            raise ValueError("Different plate comparison, mesh or solver clock")
        guard_rows = guard_movie.review(expected, wrist)
    if mode in SLIP_FILMS:
        import render_g1_pickup_slip as sliding_movie

        study = root / mode.split("/")[0]
        measured = study / "slide_progress"
        if not measured.is_dir():
            measured = study / "progress"
        report, clips = sliding_movie.load(root, study, measured)
        expected = sliding_movie.movie_info(study, measured, report, clips)
        if run["teacher_policy_sha256"] != manifest["policy_sha256"] or any(
            run.get(k) != v for k, v in expected.items()
        ):
            raise ValueError("Different pickup slip, pressure or solver clock")
        pad_motion = sliding_movie.sliding_review(clips)
    if mode in PREPARED_FILMS:
        import render_g1_prepared as prepared_movie

        study = root / mode.split("/")[0]
        report, clips = prepared_movie.load(root, study)
        expected = prepared_movie.movie_info(study, report, clips)
        if run["teacher_policy_sha256"] != manifest["policy_sha256"] or any(
            run.get(k) != value for k, value in expected.items()
        ):
            raise ValueError("Different early support film or timing")
    if mode in WINDOW_FILMS:
        import render_g1_transfer_window as window

        study = root / mode.split("/")[0]
        tail = study / "tail"
        digest = file_sha256(tail / "run.json")
        check(
            study / "updates/run.json",
            read(tail / "run.json")["tail"]["parent_run_sha256"],
        )
        clip = window.pickup(root, tail)
        expected = window.movie_info(digest, clip, window.sections(clip, None))
        if clip.policy != manifest["policy_sha256"] or any(
            run.get(k) != value for k, value in expected.items()
        ):
            raise ValueError("Different three-tip contact sections or clock")
    transfer = []
    if mode in TAIL_FILMS:
        import render_g1_rise_tail as tail_movie

        study = root / mode.split("/")[0]
        tail, measured = study / "tail", study / "tail_progress"
        config = read(tail / "run.json")
        check(study / "updates/run.json", config["tail"]["parent_run_sha256"])
        report, clips = tail_movie.load(root, tail, measured)
        expected = tail_movie.movie_info(tail, measured, report, clips)
        if run["teacher_policy_sha256"] != manifest["policy_sha256"] or any(
            run.get(k) != value for k, value in expected.items()
        ):
            raise ValueError("Different late arm film or measurements")
        transfer = tail_movie.transfer_review(report, clips)
        if transfer:
            link_transfer_viewer(study, run, clips, transfer)
    if mode in RISE_FILMS:
        check_rise_progress(root, run, manifest, mode.split("/")[0])
    if mode == "rise_wrist/wrist":
        check_rise_wrist(root, run, manifest)
    if mode in ("rise/comparison", "rise_wrist/comparison"):
        check_rise_film(root, run, manifest, folder=mode.split("/")[0])
    if mode in CAMERA_FILMS:
        hands = check_entry_camera(root, run, manifest, mode)
    if mode == "near/entry/guide_training":
        from render_g1_entry_guide import verify_film

        entry = entry_manifest(root, manifest)
        if entry["policy_sha256"] != run["policy_sha256"]:
            raise ValueError("Training guide policy differs from the entry deployment")
        verify_film(root / "near/entry", run)
    if mode == "near/entry/clean":
        hands = check_entry_clean(root, run, manifest)
    if mode == "near/entry/shapes":
        hands = check_entry_shapes(root, run, manifest)
    if mode == "near/comparison":
        check_near_film(root, run, manifest)
    if mode in ("near/entry/comparison", "near/entry/challenge"):
        check_entry_film(root, run, manifest, challenge=mode.endswith("/challenge"))
    if mode == "integration/training":
        check_substep_film(root, run, manifest)
    if mode == "handoff":
        check_handoff(root, run, manifest)
    if mode == "pad_paths":
        verify_pad_paths(root, run, manifest)
    if mode == "inside":
        fingers = inside_chart(root, run, manifest)
    if mode == "recovery":
        recovery = verify_recovery(root, run, manifest)
    if mode in ("shapes", "section"):
        check(root / "arena/replays.npz", run["recording_sha256"])
        check(root / "points/points.csv", run["points_sha256"])
    if mode == "cradle" and run["after"]["policy_sha256"] != manifest["policy_sha256"]:
        raise ValueError("Cradle policy differs from deployment")
    if mode == "pickup":
        actual = manifest["contract"]["relaxed_lift"].get("cradle_sha256")
        if run["motion_sha256"] != actual:
            raise ValueError("Pickup training motion differs from deployment")
    if mode == "cradle":
        check(root / "arena/replays.npz", run["after"]["recording_sha256"])
    if mode == "response":
        check(root / "progress/run.json", run["history_sha256"])
        if run.get("foot_load", False) != (
            "foot_load" in read(root / "train/run.json")
        ):
            raise ValueError("Missing or unexpected leg correction in training film")
        by_epoch = {row["epoch"]: i for i, row in enumerate(training)}
        markers = [by_epoch[ch["epoch"]] for ch in run["chapters"]]
        if list(dict.fromkeys(markers)) != list(range(len(training))):
            raise ValueError("Missing response snapshot")
    if mode == "pressure":
        check(root / "pressure_progress/run.json", run["history_sha256"])
        progress = read(root / "pressure_progress/run.json")
        inverse = read(root / "train/run.json")
        if (
            any(
                progress[k] != inverse[k]
                for k in ("pressure_sha256", "pulses_sha256", "court_sha256")
            )
            or progress["trials"][progress["selected"]] != run["trial"]
            or [c["step"] for c in run["chapters"]]
            != [s["step"] for s in progress["history"]] + [None]
        ):
            raise ValueError(
                "Pressure film differs from deployed arm or training history"
            )
    if mode == "rim":
        check(root / "train/run.json", run["training_sha256"])
        progress = read(root / "pressure_progress/run.json")
        rows = run["rows"]
        selected = []
        for key in ("original", "updated"):
            if len(rows) < 2:
                raise ValueError("Missing rim comparison")
            selected.append(
                min(
                    (i for i in range(len(rows)) if i not in selected),
                    key=lambda i: rows[i][key]["clearance_lower_mm"],
                )
            )
        if (
            run["court_sha256"] != manifest["court_sha256"]
            or run["pressure_run_sha256"] != progress["pressure_run_sha256"]
            or len(rows) != 12
            or not all(row["original"]["rim_contact"] for row in rows)
            or [c["index"] for c in run["chapters"]] != selected
        ):
            raise ValueError(
                "Rim comparison differs from the pressure fit or selected cases"
            )
    if mode == "sliding":
        motion = verify_sliding_film(root, run, manifest)
    if mode in ("continuity", "firmness", "restarts"):
        allowed = {
            "continuity": ("support_grid",),
            "firmness": ("support_grid", "support_stress"),
            "restarts": ("support_boundary",),
        }[mode]
        if (
            run["kind"] != "g1-continuity-film"
            or run["report"] not in allowed
            or run["threshold_n"] != (0.5 if mode == "firmness" else 0.1)
        ):
            raise ValueError("Invalid six-finger comparison")
        check(root / run["report"] / "summary.json", run["summary_sha256"])
        if mode in ("firmness", "restarts"):
            verify_firmness(root, run, restarts=mode == "restarts")
    if mode in (
        "push",
        "guide",
        "withdrawal",
        "pressure",
        "continuity",
        "firmness",
        "restarts",
        "push_grid",
        "margin",
    ):
        if run["report"] not in GROUPS:
            raise ValueError("Unknown finger comparison")
        report = root / run["report"]
        check(report / "pairs.jsonl", run["pairs_sha256"])
        group = read(report / "summary.json")
        if (
            group["previous"]["policy_sha256"] != run["previous_sha256"]
            or group["current"]["policy_sha256"] != manifest["policy_sha256"]
            or group["pairs_sha256"] != run["pairs_sha256"]
        ):
            raise ValueError("Finger comparison differs from paired trial")
        if mode == "margin":
            verify_pressure_margin(root, run, group)
    if mode == "feedback":
        if read(root / "train/run.json")["lift_sha256"] != run["lift_sha256"]:
            raise ValueError("Inconsistent early grip film")
    if mode in ("clean", "training"):
        progress = (
            "train/run.json" if "epoch" in training[0] else "training/progress.json"
        )
        check(root / progress, run["progress_sha256"])
        if mode == "clean":
            check(root / "arena/run.json", run["evaluation_sha256"])
        else:
            for ch in run["chapters"]:
                snap = training[ch["index"]]
                if (
                    snap["index"] != ch["index"]
                    or snap["checkpoint_sha256"] != ch["sha256"]
                ):
                    raise ValueError("Training film has incompatible checkpoints")
    marks = chapters(run, mode)
    if mode == "lift":
        last = run["chapters"][-1]
        length = last["seconds"] + last["hold_frames"] / run["fps"]
    else:
        length = run["frames"] / run["fps"]
    if not all(0 <= s < length for s, _ in marks):
        raise ValueError(f"Chapter beyond {mode} clip")
    return dict(
        key=mode,
        info=CLIPS[mode],
        **(
            {"push": pressure_chart(progress, run, group)} if mode == "pressure" else {}
        ),
        **(
            {"support": support_chart(root, run, manifest)} if mode == "support" else {}
        ),
        **({"sliding": motion} if mode == "sliding" else {}),
        **({"recovery": recovery} if mode == "recovery" else {}),
        **({"inside": fingers} if mode == "inside" else {}),
        **({"transfer": transfer} if transfer else {}),
        **({"pickup": pickup} if mode in CATCH_FILMS else {}),
        **({"pad_motion": pad_motion} if mode in SLIP_FILMS else {}),
        **({"guard_rows": guard_rows} if mode in GUARD_FILMS else {}),
        **({"fixed_rows": fixed_rows} if mode in (*FIXED_FILMS, *CLOCK_FILMS) else {}),
        **({"share_rows": share_rows} if mode in SHARING_FILMS else {}),
        **({"index_rows": index_rows} if mode in INDEX_FILMS else {}),
        **({"friction_rows": friction_rows} if mode in FRICTION_FILMS else {}),
        **({"window_rows": run["timeline"]} if mode in WINDOW_FILMS else {}),
        **(
            {"hands": hands}
            if mode in ("near/entry/clean", "near/entry/shapes", *CAMERA_FILMS)
            else {}
        ),
        **({"grid": push_grid_chart(root, run, group)} if mode == "push_grid" else {}),
        **({"aim": aim_chart(root, run, manifest)} if mode == "aim_pairs" else {}),
        **(
            {"traction": traction_chart(root, run, manifest)}
            if mode == "traction"
            else {}
        ),
        time=length,
        marks=marks,
        checkpoints=[ch["index"] for ch in run["chapters"]]
        if mode == "training"
        else markers
        if mode == "response"
        else [],
    )


def tip_continuity(rows, count, *, intervals=False):
    """Separate interrupted holds from trials that never reach six tips.

    The first generation of logs has totals but no timestamps. Two or more
    disjoint runs necessarily have longer cumulative than longest time.
    Extract an exact gap duration only when the intervals are available.
    """
    if count <= 0:
        raise ValueError("Expected at least one measured lift")

    def entry():
        data = dict(absent=0, interrupted=0, continuous150=0)
        if intervals:
            data.update(maxGap=0, after20=0, active=[0] * 135)
        return data

    results = [entry(), entry()]
    recovered = regressed = seen = 0
    for row in rows:
        seen += 1
        clean, split = [], []
        for label, rec in zip(("previous", "current"), results, strict=True):
            tips = row["lift"][label]["tips"]
            total, longest = tips["six_ms"], tips["longest_ms"]
            if (
                not 0 <= longest <= total <= 270
                or total % 2
                or longest % 2
                or (longest == 0) != (total == 0)
                or (total > longest and total == 270)
            ):
                raise ValueError("Invalid simultaneous tip support duration")
            rec["absent"] += int(total == 0)
            split.append(total > longest)
            clean.append(total == longest and total >= 150)
            rec["interrupted"] += int(split[-1])
            rec["continuous150"] += int(clean[-1])
            if not intervals:
                continue
            lengths = []
            last = None
            for start, end in row["tip_intervals"][label]:
                if (
                    type(start) is not int
                    or type(end) is not int
                    or not 30 <= start < end <= 165
                    or (last is not None and start <= last)
                ):
                    raise ValueError("Invalid six-tip support interval")
                if last is not None:
                    rec["maxGap"] = max(rec["maxGap"], (start - last) * 2)
                last = end
                lengths.append((end - start) * 2)
                for tick in range(start, end):
                    rec["active"][tick - 30] += 1
            rec["after20"] += int(any(ms >= 20 for ms in lengths[:-1]))
            if sum(lengths) != total or max(lengths, default=0) != longest:
                raise ValueError("Six-tip timeline and measured durations disagree")
        recovered += int(split[0] and clean[1])
        regressed += int(clean[0] and split[1])
    if seen != count:
        raise ValueError("Incomplete six-tip timing log")
    return dict(
        old=results[0], new=results[1], recovered=recovered, regressed=regressed
    )


def handoff_bins(rows, group):
    """Recount left-hand recontacts and changes on the same motor delay."""
    import numpy as np
    from g1_finger_loads import HANDOFF_FIELDS, summary

    from embodiedforge.basketball.scene import DT

    if not rows or len(rows) != group["trials"]:
        raise ValueError("Missing handoff trials")
    delays = np.asarray([r[0] for r in rows])
    if not np.isin(delays, np.arange(11)).all():
        raise ValueError("Unexpected motor delay in guide trials")
    names = ("previous", "current")
    for name in names:
        records = [r[1][name] for r in rows]
        if (
            any(set(x) != set(HANDOFF_FIELDS) for x in records)
            or summary(records) != group[name]["handoff"]
        ):
            raise ValueError("Guide force or count differs from summary")

    def column(field):
        return np.array([[pair[k][field] for k in names] for _, pair in rows])

    solo = column("guide_little_only_ms")
    impulse = column("guide_little_impulse_mns")
    peak = column("peak_guide_little_n")
    returns = column("guide_recontacts")
    if (
        not np.isfinite((solo, impulse, peak, returns)).all()
        or np.min([solo, impulse, peak, returns]) < 0
        or np.any(solo > 168)
        or np.any(returns != np.floor(returns))
    ):
        raise ValueError("Invalid guide measurements")

    def aggregate(mask, ms=None):
        a, b = solo[mask].T
        indices = np.flatnonzero(mask)
        return dict(
            delay=ms,
            count=len(indices),
            solo=solo[mask].mean(0).tolist(),
            impulse=impulse[mask].mean(0).tolist(),
            peak=peak[mask].max(0).tolist(),
            returns=(returns[mask] > 0).sum(0).tolist(),
            shorter=int((b < a).sum()),
            longer=int((b > a).sum()),
            largest=int(indices[b.argmax()]),
            duration=float(b.max()),
        )

    return [
        aggregate(delays >= 0),
        *(aggregate(delays == v, round(1000 * DT * int(v))) for v in np.unique(delays)),
    ]


def stats(root, manifest, name):
    group = read(root / name / "summary.json")
    check(root / name / "pairs.jsonl", group["pairs_sha256"])
    item = group["current"]
    if (item["policy_sha256"], item["court_sha256"]) != (
        manifest["policy_sha256"],
        manifest["court_sha256"],
    ):
        raise ValueError("Unexpected policy or court in paired replay")
    if item["shots"] != group["trials"]:
        raise ValueError("Unexpected trial count")

    def table(s):
        return [
            s["shots"],
            s["valid_swishes"],
            None if s["mean_radial_cm"] is None else 10 * s["mean_radial_cm"],
            None if s["max_radial_cm"] is None else 10 * s["max_radial_cm"],
            s["digits"]["right_peak_digit_n"]["max"],
            s["digits"]["last_60_pair_ms"]["min"],
            s["max_tilt_deg"],
            s["shots_with_contact_breaks"],
        ]

    result = dict(
        name=name,
        old=table(group["previous"]),
        new=table(item),
        reference=group["previous"]["policy_sha256"],
        check=[
            dict(
                full=v["push"]["full_push_shots"],
                strict=v["push"]["continuous_full_push_swishes_without_saturation"],
                load=v["digits"]["min_weaker_finger_n"]["min"],
                margin=v["min_clearance_lower_mm"],
                saturation=v["shots_with_saturation"],
            )
            for v in (group["previous"], item)
        ]
        if "push" in item
        else None,
        paired_rows=group.get("paired_rows", []),
        radius=group.get("radius_jitter_mm", 0),
        rubber=group.get("rubber_jitter", 0),
        pressure=[
            group[k]["digits"]["push_pair_ms"]["mean"] for k in ("previous", "current")
        ],
    )
    if name in ("stance", "stance_extreme"):
        audit = group["stance"]
        if (
            audit["verified"] != group["trials"]
            or audit["min_release_margin_ms"] <= 0
            or audit["max_ball_position_difference_m"] > 1e-8
            or audit["max_net_difference_m"] > 1e-6
        ):
            raise ValueError("Unverified post-release changes")
        result["feet"] = dict(
            margin=audit["min_release_margin_ms"],
            losses=[
                group[key]["motion_violations"].get("lost_foot_load", 0)
                for key in ("previous", "current")
            ],
            minimum=item["min_foot_load_n"],
        )
    if "lift" in item:
        if group["lift_window"] != {
            "start_tick": 30,
            "stop_exclusive": 165,
            "threshold_n": 0.1,
        }:
            raise ValueError("Unexpected support thresholds")
        result["lift"] = [
            [
                group[v]["lift"][side][metric]["mean"]
                for v in ("previous", "current")
                for metric in ("three_ms", "three_over_half_n_ms")
            ]
            for side in ("left", "right")
        ]
        if "both" in item["lift"]:
            result["six"] = [group[v]["lift"]["both"] for v in ("previous", "current")]
        if "tips" in item["lift"]:
            result["tips"] = [group[v]["lift"]["tips"] for v in ("previous", "current")]
            releases = []

            def observed(stream):
                for line in stream:
                    row = json.loads(line)
                    if "handoff" in item:
                        releases.append((row["trial"]["delay"], row["handoff"]))
                    yield row

            with (root / name / "pairs.jsonl").open(encoding="utf-8") as stream:
                result["continuity"] = tip_continuity(
                    observed(stream),
                    group["trials"],
                    intervals=group.get("tip_intervals", False),
                )
            if "handoff" in item:
                result["guide"] = handoff_bins(releases, group)
    return result


def response_history(root, manifest):
    """Validate the inverse training series and the terminal ONNX replay."""
    run = read(root / "train/run.json")
    report = read(root / "progress/run.json")
    if (
        run["kind"] != "g1-ball-response-inverse"
        or run["checkpoint_sha256"] != manifest["checkpoint_sha256"]
        or run["court_sha256"] != manifest["court_sha256"]
        or report["kind"] != "g1-encoder-snapshots"
        or report["policy_sha256"] != manifest["policy_sha256"]
        or report["court_sha256"] != manifest["court_sha256"]
    ):
        raise ValueError("Inconsistent response deployment")
    check(root / "train/run.json", report["training_sha256"])
    weights = {entry["epoch"]: entry["inverse_sha256"] for entry in run["history"]}
    snapshots = report["history"]
    epochs = [s["epoch"] for s in snapshots]
    count = len(report["trials"])
    if (
        not count
        or len(epochs) < 2
        or epochs[-2:] != [run["epochs"], None]
        or epochs[:-1] != sorted(set(epochs[:-1]))
    ):
        raise ValueError("Expected training snapshots ending in ONNX replay")
    chart = []
    for i, s in enumerate(snapshots):
        k = s["epoch"]
        if k is not None:
            check(root / f"train/inverse-{k:04d}.npz", weights[k])
        summary = s["summary"]
        if len(s["shots"]) != count or summary["crossings"] != count:
            raise ValueError("Incomplete inverse replay")
        chart.append(
            dict(
                index=i,
                epoch=k,
                stage=f"第 {k} 轮" if k is not None else "ONNX",
                summary={**summary, "mean_radial_cm": summary["mean_mm"] / 10},
            )
        )
    return chart, count


GROUPS = (
    "holdout",
    "recheck",
    "support_grid",
    "support_stress",
    "support_boundary",
    "boundary",
    "reduced",
    "fast",
    "slow",
    "rubber",
    "jitter",
    "extreme",
    "challenge",
    "edges",
    "guide_cases",
    "withdrawal_case",
    "opposite",
    "nominal_pads",
    "tight",
    "random_pads",
    "stance",
    "stance_extreme",
)


def mesh_stats(study, rays, manifest):
    chips = study["current"]["hand_mesh"]
    if (
        rays["pairs_sha256"] != study["pairs_sha256"]
        or any(rays[key] != manifest[key] for key in ("court_sha256", "policy_sha256"))
        or rays["trials"] != study["trials"]
        or rays["seed"] != study["seed"]
        or sum(part["loaded_steps"] for part in rays["phases"].values())
        != sum(v["loaded_steps"] for v in chips.values())
    ):
        raise ValueError("Ray sample is from a different policy or trial")
    patches = [part for hand in rays["patch_rays"].values() for part in hand.values()]
    return dict(
        trials=rays["trials"],
        ticks=sum(x["loaded_steps"] for x in chips.values()),
        air=sum(x["positive_gap_steps"] for x in chips.values()),
        min=-min(x["min_signed_gap_mm"] for x in chips.values()),
        rays=sum(x["samples"] for x in patches),
        rayAir=sum(x["positive"] for x in patches),
    )


def depth_viewer(root, manifest):
    """Only point at cuts replayed on this deployment and trial set."""
    folder = root / "depth"
    if not (folder / "run.json").is_file():
        return False
    info = read(folder / "run.json")
    group = info["group"]
    if (
        info["kind"] != "g1-contact-depth"
        or group not in ("holdout", "extreme")
        or len(info["policies"]) != 2
        or not info["cases"]
    ):
        raise ValueError("Expected a two-policy hand compression report")
    current = info["policies"][1]
    study = read(root / group / "summary.json")
    if any(current[k] != manifest[k] for k in ("court_sha256", "policy_sha256")) or any(
        current[k] != study[k] for k in ("pairs_sha256", "trials", "seed")
    ):
        raise ValueError("Compression replay differs from the trial set")
    phases = "phases.json" if group == "holdout" else "extreme-phases.json"
    check(root / phases, current["phases_sha256"])
    check(folder / "index.html", info["html_sha256"])
    return True


def hand_viewer(root, manifest):
    """Link chart ticks only when the 3D viewer replays these exact takes."""
    path = root / "inspect"
    if not (path / "gaps.json").is_file():
        return None
    info = read(path / "gaps.json")
    current = info.get("current", {})
    rows = current.get("shots", [])
    if not rows or not all("palms" in shot for shot in rows):
        return None
    from embodiedforge.basketball.motion import CUP_END
    from embodiedforge.basketball.scene import DT

    record = read(root / "arena" / "run.json")["recordings"]["policy"]
    check(path / "index.html", info["viewer_sha256"])
    check(root / "arena" / "replays.npz", current["recording_sha256"])
    names = [r["spot"] for r in rows]
    if (
        record["sha256"] != current["recording_sha256"]
        or current["policy_sha256"] != manifest["policy_sha256"]
        or info["last_gap_tick"] != CUP_END
        or info["dt_s"] != DT
        or len(names) != len(set(names))
    ):
        raise ValueError("3D contact viewer and session disagree")
    result = dict(spots=names, end=CUP_END, step=round(DT * 1000))
    # The verified player can predate the cut tool. Read only its header.
    with (path / "index.html").open("rb") as viewer:
        if b'id="sectionView"' in viewer.read(32768):
            result["section"] = True
    return result


def sliding_panel(root):
    """Attach the nominal right-elbow trace. Keep thresholding in full precision."""
    folder = root / "slide"
    if not (folder / "run.json").is_file():
        return None
    import numpy as np

    from embodiedforge.basketball.finger_loads import LIFT, SUPPORT, THRESHOLD_N
    from embodiedforge.basketball.scene import DT, SIDES
    from embodiedforge.basketball.tip_motion import metrics

    info = read(folder / "run.json")
    check(root / "deploy/manifest.json", info["manifest_sha256"])
    check(root / "arena/run.json", info["recording_sha256"])
    check(folder / "samples.npz", info["samples_sha256"])
    if (
        info["kind"] != "g1-contact-slide"
        or info["ticks"]["lift"] != [LIFT.start, LIFT.stop]
        or info["dt"] != DT
        or info["threshold_n"] != THRESHOLD_N
        or info["sides"] != list(SIDES)
        or info["fingers"] != list(SUPPORT)
    ):
        raise ValueError("Unexpected fingertip sliding contract")
    names = [shot["name"] for shot in info["shots"]]
    if names.count("R-Elbow") != 1:
        raise ValueError("Expected one nominal right elbow shot")
    i = names.index("R-Elbow")
    with np.load(folder / "samples.npz", allow_pickle=False) as arrays:
        n = arrays["normal_n"][i, LIFT]
        v = arrays["velocity_m_s"][i, LIFT]
        ratio = arrays["friction_ratio"][i, LIFT]
    if n.shape != (135, 2, 3) or metrics(n, v, ratio) != info["shots"][i]["lift"]:
        raise ValueError("Changed fingertip sliding samples")
    return dict(
        start=round(LIFT.start * DT * 1000),
        step=round(DT * 1000),
        force=n.reshape(len(n), -1).T.tolist(),
        speed=(np.linalg.norm(v, axis=-1) * 1000).reshape(len(v), -1).T.tolist(),
    )


def balance_panel(root):
    """Replay the signed vertical components without adding scalar pad loads."""
    folder = root / "balance"
    if not (folder / "run.json").exists():
        return None
    import numpy as np
    from audit_g1_ball_balance import HORIZON, summarize

    from embodiedforge.basketball.motion import SPOTS
    from embodiedforge.basketball.scene import BALL_MASS, DT, GRAVITY, SIDES

    report = read(folder / "run.json")
    check(root / "arena/run.json", report["recording_sha256"])
    check(root / "deploy/manifest.json", report["manifest_sha256"])
    check(folder / "samples.npz", report["samples_sha256"])
    if (
        report["kind"] != "g1-ball-momentum"
        or report["dt"] != DT
        or report["steps"] != HORIZON
        or report["sides"] != list(SIDES)
        or report["mass_kg"] != BALL_MASS
        or report["gravity_m_s2"] != [0, 0, -GRAVITY]
        or [row["name"] for row in report["shots"]] != [spot.name for spot in SPOTS]
    ):
        raise ValueError("Unexpected ball balance recording")
    rows = []
    with np.load(folder / "samples.npz", allow_pickle=False) as archive:
        samples = dict(archive)
    shapes = dict(
        normal_n=(2, 3),
        friction_n=(2, 3),
        moment_nm=(2, 3),
        inferred_n=(3,),
        inferred_nm=(3,),
        load_n=(2,),
    )
    for key, shape in shapes.items():
        x = samples[key]
        if x.shape != (len(SPOTS), HORIZON, *shape) or not np.isfinite(x).all():
            raise ValueError("Malformed ball balance trace")
    weight = GRAVITY * BALL_MASS
    for i, item in enumerate(report["shots"]):
        trace = {k: samples[k][i] for k in shapes}
        release = item["release_step"]
        stats = summarize(trace, release, BALL_MASS, np.array(report["gravity_m_s2"]))
        if item != dict(name=item["name"], **stats):
            raise ValueError("Ball balance summary disagrees with the measured motion")
        rows.append(
            dict(
                name=item["name"],
                first=item["first_steps"],
                last=item["last_steps"],
                release=release,
                normal=trace["normal_n"][:, :, 2].T.round(5).tolist(),
                shear=trace["friction_n"][:, :, 2].T.round(5).tolist(),
                net=(trace["inferred_n"][:, 2] - weight).round(5).tolist(),
                lift=item["lift"]["hand_z_ns"],
            )
        )
    return dict(
        shots=rows,
        step=round(DT * 1000),
        weight=weight,
        error=max(row["max_force_error_n"] for row in report["shots"]),
    )


def material_panel(root):
    """Check a crossed pickup grid, keeping both the paired and per-pad counts."""
    folder = root / "support_edges"
    if not (folder / "run.json").exists():
        return None

    import numpy as np
    from audit_g1_support_edges import (
        CORNERS,
        COUNT,
        DELAYS,
        LAG,
        NOISE,
        OFFSETS,
        PADS,
        SHAPE,
        SHIFTS,
        summarize,
        trial,
    )

    report = read(folder / "run.json")
    check(root / "deploy/manifest.json", report["manifest_sha256"])
    check(folder / "grid.npz", report["grid_sha256"])
    if (
        report["kind"] != "g1-support-edges"
        or report["profiles"] != len(CORNERS)
        or report["count"] != COUNT
        or report["radius_mm_shift"] != list(SHIFTS)
        or report["rubber_shift"] != [list(x) for x in PADS]
        or report["delay"] != list(DELAYS)
        or report["offset"] != OFFSETS.tolist()
        or report["encoder_sigma"] != NOISE
        or len(LAG) != len(DELAYS) * len(OFFSETS)
    ):
        raise ValueError("Inconsistent support edge conditions")
    with np.load(folder / "grid.npz", allow_pickle=False) as source:
        rows = dict(source)
    if any(v.shape != (COUNT,) or not np.isfinite(v).all() for v in rows.values()):
        raise ValueError("Incomplete support edge grid")
    state = summarize(rows)
    if any(report[k] != v for k, v in state.items()):
        raise ValueError("Inconsistent edge counts")
    if {c["index"] for c in report["checks"]} != set(report["extrema"].values()):
        raise ValueError("Missing support edge replays")
    for shot in report["checks"]:
        i = shot["index"]
        if (
            shot["trial"] != trial(i, report["seed"])
            or shot["tips"]["longest_ms"] != rows["longest_ms"][i]
            or shot["stream_max_state_error"] > 1e-9
        ):
            raise ValueError("Mismatched streaming check in pickup grid")
    data = []
    for key in ("longest_ms", "longest_over_half_n_ms", "longest_over_one_n_ms"):
        a = rows[key].reshape(*SHAPE[:-1], len(DELAYS), len(OFFSETS))
        # Keep all 16 pad settings grouped on the very same reset. A minimum
        # of already-reduced counts would overstate the number that pass.
        splits = []
        for cut in (100, 150, 180, 200):
            ok = a >= cut
            by_pad = ok.sum((0, 4)).transpose(0, 2, 1)
            all_pads = ok.all(axis=2).sum((0, 3))
            splits.append(np.concatenate((by_pad, all_pads[..., None]), -1).tolist())
        data.append(splits)
    return dict(
        count=COUNT,
        per_cell=len(CORNERS) * len(OFFSETS),
        data=data,
        shortest=state["metrics"]["longest_ms"]["min"],
        mean=state["metrics"]["longest_ms"]["mean"],
        guard=state["guard_contacts"],
        other=state["outside_tip_samples"],
        seed=report["seed"],
    )


def lift_training(root, training):
    """Find a teacher's films after the new pickup has been fully recalibrated."""
    for entry in (*RISE_FILMS, *PREPARED_FILMS):
        key = entry.split("/")[0]
        suffix = "_" + key
        if not root.name.endswith(suffix):
            continue
        teacher = root.with_name(root.name.removesuffix(suffix))
        experiment = teacher / key
        if not (experiment / "training/run.json").exists():
            return []
        config = read(experiment / "updates/run.json")
        manifest = read(teacher / "deploy/manifest.json")
        target = read(root / "train/run.json")["lift_sha256"]
        check(experiment / "updates/lift.npz", config["lift_sha256"])
        modes = [key + "/training"]
        if key + "/slide" in SLIP_FILMS and (experiment / "slide/run.json").is_file():
            modes.append(key + "/slide")
        if key + "/guard" in GUARD_FILMS and (experiment / "guard/run.json").is_file():
            modes.append(key + "/guard")
        if key + "/fixed" in FIXED_FILMS and (experiment / "fixed/run.json").is_file():
            modes.append(key + "/fixed")
        if (
            entry in PREPARED_FILMS
            and target != config["lift_sha256"]
            and (experiment / "tail/run.json").is_file()
        ):
            corrected = read(experiment / "tail/run.json")
            check(
                experiment / "updates/run.json", corrected["tail"]["parent_run_sha256"]
            )
            check(experiment / "tail/lift.npz", corrected["lift_sha256"])
            if corrected["teacher_policy_sha256"] != config["teacher_policy_sha256"]:
                raise ValueError("Different teacher for the late arm correction")
            config = corrected
            if (experiment / "tail_training/run.json").is_file():
                modes.append(key + "/tail_training")
            if (
                key + "/window" in WINDOW_FILMS
                and (experiment / "window/run.json").is_file()
            ):
                modes.append(key + "/window")
            if (
                key + "/friction_film" in FRICTION_FILMS
                and (experiment / "friction_film/run.json").is_file()
            ):
                modes.append(key + "/friction_film")
        if (
            config["teacher_policy_sha256"] != manifest["policy_sha256"]
            or config["lift_sha256"] != target
        ):
            raise ValueError("Training movie belongs to a different lift")
        if entry in PREPARED_FILMS:
            path = teacher / "rise_clock/updates/run.json"
            check(path, config["rise_run_sha256"])
            if (teacher / "rise_clock/training/run.json").exists():
                modes.append("rise_clock/training")
        clips = []
        for mode in modes:
            if not (root / mode / "run.json").is_file():
                clips.append(
                    dict(film(teacher, mode, manifest, training), source=teacher.name)
                )
        return clips
    return []


def session(root):
    manifest = read(root / "deploy/manifest.json")
    for key, file in (
        ("policy_sha256", "deploy/policy.onnx"),
        ("court_sha256", "deploy/court.xml"),
        ("checkpoint_sha256", "train/checkpoint.json"),
    ):
        check(root / file, manifest[key])
    paired = (root / "progress/run.json").is_file()
    if paired:
        training, count = response_history(root, manifest)
    else:
        count = 16
        training = read(root / "training/progress.json")["snapshots"]
        if training[-1]["checkpoint_sha256"] != manifest["checkpoint_sha256"]:
            raise ValueError(
                "The final training checkpoint differs from the deployed one"
            )
    clips = [
        film(root, mode, manifest, training)
        for mode in CLIPS
        if (root / mode / "run.json").exists()
    ]
    clips.extend(lift_training(root, training))
    study = read(root / "holdout/summary.json")
    sweep = read(root / "steps/summary.json")
    if sweep["current"]["policy_sha256"] != manifest["policy_sha256"]:
        raise ValueError("Mismatched range-sensitivity study")
    check(root / "steps/sweeps.npz", sweep["data_sha256"])
    mesh = mesh_stats(study, read(root / "phases.json"), manifest)
    extra = root / "extreme-phases.json"
    if extra.is_file():
        mesh["extreme"] = mesh_stats(
            read(root / "extreme/summary.json"), read(extra), manifest
        )
    groups = [
        stats(root, manifest, n) for n in GROUPS if (root / n / "summary.json").exists()
    ]
    return dict(
        base=root.name,
        count=count,
        paired=paired,
        clips=clips,
        pads=material_panel(root),
        viewer=hand_viewer(root, manifest),
        depth=depth_viewer(root, manifest),
        slide=sliding_panel(root),
        balance=balance_panel(root),
        mesh=mesh,
        groups=groups,
        training=[
            [
                s["index"],
                stage(s["stage"]),
                s["summary"]["mean_radial_cm"] * 10,
                s["summary"]["valid_swishes"],
            ]
            for s in training
        ],
        reference=study["previous"]["policy_sha256"],
        steps=[sweep[k]["max_movement_mm"] for k in ("previous", "current")],
        policy=manifest["policy_sha256"],
    )


def build(root, versions):
    data = [session(root / k) for k in versions]
    template = Path(__file__).with_name("g1_shot.html").read_text(encoding="utf-8")
    payload = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    output = root / "index.html"
    if (root / "contact.html").is_file():
        template = template.replace(
            "<!--DISTAL_REVIEW-->",
            '<a href="contact.html" id="contactReview">指尖接触与 APG 训练回放 ↗</a>',
        )
    body = template.replace("__REVIEW_DATA__", payload)
    output.with_suffix(".tmp").write_text(body, encoding="utf-8")
    output.with_suffix(".tmp").replace(output)
    print(output, len(data), len(body))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("versions", nargs="+")
    args = p.parse_args()
    build(args.root, args.versions)
