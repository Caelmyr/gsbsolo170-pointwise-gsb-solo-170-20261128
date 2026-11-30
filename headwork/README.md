# 光电停片机装机单与试车判定（headwork）

给循环放映旧片机加装主线、副线两个光电头，在指定画格亮停片灯的完整计算与存档工具。
全部读数都取自 SilverStrip 记录的探测器原图（含独立支持罩），不臆造任何像素。

## 文件

- `heads.py` — 核心库：原图几何检测、孔位评估、门限推导、双灯码单认判定、
  存档读写、试车走片重建与四态裁决。
- `build_install_sheet.py` — 用整条底片原图 + 机修场景 JSON 生成装机单
  （机器可读 JSON + 机修 Markdown）。
- `trial_run.py` — 试车：读两张真实机头快照和各自片门定位点，输出
  `confirm / continue / watch / mismatch` 裁决。
- `selftest.py` — 几何、装机、门限、裁决、支持罩缺读的自测。
- `install_sheet.json` / `install_sheet.md` — N-6 条片的当班裁定与每格读法。

## 约定（与工单措辞逐条对应）

1. **画格首尾相接、每格一个原图定位点**：定位点取自动检测到的画面窗口中心，
   坐标是原图绝对像素；`frame_boxes` 同时存窗口四边，便于机修核对。
2. **孔位偏移**：每个候选孔给相对定位点的 `(dx, dy)`；两个光电头的装位在
   机身上固定，随同一画格和片门一起窜。
3. **片门窜动**：`gate_shifts` 是机修填的离散纵向位移；每个孔在每格的读数取
   全部允许片门位置的绿通道值。
4. **绿通道门限**：单孔门限从该孔各格全部片门位置的实测绿值里，按“能把画格
   切成亮/灭两组、且组间空挡最大”自动求中值；`margin_green` 是两侧最小绿阶裕量。
   达到门限亮灯（1），否则灭（0）。
5. **支持罩缺读**：该像素在支持罩外时读数为 `None`，该路灯亮灭都可能（通配），
   判定时按 0、1 两种状态都展开。
6. **单认**：某格在**每个**允许片门位置上的双灯码（含缺读通配）都不与任何
   其它格在任何片门位置的双灯码相撞，才算双头能单独认出。
7. **取舍排序**（字典序）：① 双头单认画格数最多；② 新钻孔最少；
   ③ 副线断时主线仍能单认重点格；④ 最差门限裕量最大。
8. **试车走片**：相邻两照之间只允许原地打滑（前进 0 格）或按片序前进 1 格，
   末格后回首格。重建所有与两张实照原码相容的 `(起始格, 前进量, 第二格)`：
   - 所有合理走片都到重点格 → `confirm` 亮灯确认；
   - 全都没到 → `continue` 继续；
   - 有到有没到 → `watch` 待看；
   - 一条合理走片也重建不出 → `mismatch` 试车不符。
   副线漏拍（支持罩缺读）时按主线原码照常裁决。

## 复算

```bash
# 装机单（场景缺省用 build_install_sheet.py 内 N-6 机修参数）
python3 -I headwork/build_install_sheet.py /tmp/analyze/n6_original.npy \
    --out headwork/install_sheet.json --sheet-md headwork/install_sheet.md

# 自测
python3 -I headwork/selftest.py

# 试车（两张实照 + 各自片门定位点；支持罩可选）
python3 -I headwork/trial_run.py headwork/install_sheet.json \
    --snap1 photo1.png --anchor1 230,146 \
    --snap2 photo2.png --anchor2 358,154 --support2 mask2.png
```

## 在 SilverStrip 内存档

`silverstrip/headinstall.py` 给工作簿加了 `head-install` 存档接口，装机单经
校验后写入工作区证据库（内容寻址 blob + `head_install` 索引表），下一班可
`GET /api/head-install/<id>` 选回原单，和普通底片点读、旧测量存单并存。
