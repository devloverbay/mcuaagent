# Pending auto lessons (not promoted yet)

- **[planning]** 打开 WPS 新建成绩单表格模版任务失败，超过最大步数（16/15）被判定 TIMEOUT
  - cause: 规划与校验机制失配：latest_plan 只包含保存对话框的 3 步（点击保存→输入文件名→点击保存），缺少“新建表格/写入成绩单内容”的前置步骤，导致执行器在保存对话框附近反复点击/按键；同时校验规则 state_changed/send_text_visible 多次返回 UNKNOWN 且 noul 低于阈值，触发 10 次 spec_rollback 与 1 次 spec_sync_fallback(target_miss)，步数被回滚重试耗尽，最终 steps_used=16 > max_steps=15。
  - fix: 1) 规划阶段先确认目标应用已打开且处于可编辑文档状态，再生成“新建/打开表格→填写表头与内容→另存为”的完整步骤序列，禁止只规划保存对话框步骤；2) 对保存对话框类操作使用明确的候选定位（文件名输入框、保存按钮）并在校验规则中优先使用 type_text_axvalue 等强规则，避免 state_changed 在对话框场景返回 UNKNOWN；3) 当连续出现 spec_rollback 且 noul 持续低于阈值时，应触发重新规划/重新截图定位，而不是在同一位置重复点击；4) 为保存类任务设置合理的 max_steps 预算或提前终止条件，避免回滚循环耗尽步数。
  - lesson: 规划必须覆盖从打开应用到保存的完整链路；校验规则持续 UNKNOWN 时应重新规划而非原地重试，否则回滚会耗尽步数预算。
  - seen ×1, conf=0.80, signature=`bf97a505e1c5`
